//! Long prompts to models whose residual is several streams run in tiles of
//! many batches, layer by layer: every batch of a tile goes through one
//! routed layer before any goes through the next. Where the device can lend
//! the expert cache's memory to whole layers, each layer's experts are
//! copied over once per tile, the next layer's while this one runs, and all
//! of them run there; otherwise the layer's experts that live off the
//! device are read from the file once per tile and stay in host memory for
//! the tile's other batches. This is the layer-by-layer order of offloaded
//! inference in FlexGen (Sheng et al., 2023) and ZeRO-Inference, here over
//! the batches of one prompt.
//!
//! Each batch runs exactly the kernels on exactly the rows it runs in batch
//! order, and every layer sees its batches in order, so attention finds the
//! earlier batches' keys and recurrent layers carry their state through the
//! batches as before: a tile gives the bits of its batches run one by one.
//! Between layers, each batch's streams wait in host memory.

use std::ops::Range;

use kinetic_cuda::{Flow, PinnedBuffer};

use super::experts::{Next, Offload};
use super::layer::CudaLayer;
use super::scratch::Work;
use super::streams::{read_tables, routed_layers, CudaStreams, Part};
use super::{slices, CudaModel, CudaState, Gpu, Output};
use crate::Model;

/// Most bytes of streams a tile keeps in host memory between layers.
const TILE_BYTES: usize = 256 << 20;

impl CudaStreams {
    /// Queues `batches`, consecutive batches of a prompt from position
    /// `pos`, layer by layer, embedding each with `embed` first. After each
    /// batch's last layer, its head input in the scratch goes to `done`
    /// with the batch's index. With `lent`, whole layers are on the device
    /// in turn (see `experts/lend.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_tile(
        &self,
        gpu: &Gpu,
        model: &Model,
        layers: &[CudaLayer],
        work: &mut Work,
        offload: &mut Offload,
        pos: usize,
        batches: &[&[u32]],
        (lent, rows): (bool, &mut PinnedBuffer<f32>),
        mut embed: impl FnMut(&mut Work, &[u32]) -> kinetic_cuda::Result<()>,
        mut done: impl FnMut(usize, &mut Work) -> kinetic_cuda::Result<()>,
    ) -> kinetic_cuda::Result<()> {
        let width = self.width();
        let routed = routed_layers(layers);
        let ran = (0..=routed.len()).try_for_each(|part| {
            let first = part.checked_sub(1).map_or(0, |p| routed[p] + 1);
            let end = routed.get(part).map_or(first, |&l| l + 1);
            // the experts number the routed layers apart
            let layer = (lent && part < routed.len()).then_some(part);
            if let Some(l) = layer {
                offload.lend_layer(l, gpu)?;
                // after the last, the next tile's or the next call's first
                offload.lend_next((l + 1) % routed.len());
            }
            let mut at = 0;
            for (i, &batch) in batches.iter().enumerate() {
                let n = batch.len();
                let streams = at * width..(at + n) * width;
                work.batch.set(pos + at, batch, &gpu.stream)?;
                offload.next = match i + 1 < batches.len() {
                    true => Next::Batch,
                    false => Next::Other,
                };
                at += n;
                if part == 0 {
                    embed(work, batch)?;
                }
                self.tile_part(
                    gpu,
                    model,
                    layers,
                    work,
                    offload,
                    &routed,
                    part,
                    batch,
                    (&mut *rows, streams),
                    first..end,
                )?;
                if part == routed.len() {
                    done(i, work)?;
                }
            }
            match layer {
                Some(l) => offload.done_with(l, gpu),
                None => Ok(()),
            }
        });
        offload.next = Next::Layer;
        gpu.stream.synchronize()?;
        ran
    }

    /// Runs part `part` of the batch in `work`, `tokens`, whose streams
    /// wait in the range of the rows given unless it is the first part, and
    /// leaves them there unless it is the last; the layers `layers_in`
    /// belong to the part. The streams go to and from the rows on the
    /// stream, so the host does not wait for them.
    #[allow(clippy::too_many_arguments)]
    fn tile_part(
        &self,
        gpu: &Gpu,
        model: &Model,
        layers: &[CudaLayer],
        work: &mut Work,
        offload: &mut Offload,
        routed: &[usize],
        part: usize,
        tokens: &[u32],
        (rows, streams): (&mut PinnedBuffer<f32>, Range<usize>),
        layers_in: Range<usize>,
    ) -> kinetic_cuda::Result<()> {
        let Work {
            batch,
            scratch,
            layers: states,
            experts,
            streams: b,
            ..
        } = work;
        let b = b.as_mut().expect("a state of a model with streams");
        let experts = experts.as_mut().expect("a state of an expert model");
        if part > 0 {
            // SAFETY: the batch's rows are written only by its own copy back
            // at the end of the previous part, queued earlier on the stream,
            // and the tile synchronizes the stream before it returns.
            unsafe { b.load_from(rows, streams.clone(), &gpu.stream)? };
        }
        read_tables(model, layers, states, batch, tokens, layers_in)?;
        let mut run = Part {
            states,
            b,
            experts,
            scratch,
            batch,
        };
        // tiles run only without taps; see `CudaModel::tiles`
        let untapped = vec![Vec::new(); layers.len()];
        let slots = (routed, &untapped[..]);
        self.advance(gpu, layers, slots, part, &mut run, offload, Flow::Commit)?;
        let Some(&l) = routed.get(part) else {
            return Ok(());
        };
        let n = tokens.len();
        let moe = layers[l].experts.as_ref().expect("a layer with experts");
        let s = &mut *run.scratch;
        moe.finish(part, gpu, s.h.values(), &mut s.y, run.experts, offload, n)?;
        self.absorb(gpu, layers, routed, part, &mut run, offload)?;
        // SAFETY: as above; the next part's copy in is queued after this.
        unsafe {
            run.b
                .save_to(rows, streams.start, streams.len(), &gpu.stream)
        }
    }
}

impl CudaModel<'_> {
    /// Whether prompts that commit may run in tiles.
    pub(super) fn runs_tiles(&self) -> bool {
        self.streams.is_some() && self.routes_on_host() && self.shards.is_empty()
    }

    /// How many of the first `batches` of a prompt that commits run in
    /// tiles. A tile's batches overwrite each other's taps, so with taps
    /// only the batches before the last window of positions they are read
    /// for, and none when that window is not known.
    pub(super) fn tiled(&self, batches: &[&[u32]]) -> usize {
        if !self.runs_tiles() {
            return 0;
        }
        let n = match (self.taps.is_empty(), self.tap_window) {
            (true, _) => batches.len(),
            (false, Some(window)) => {
                let mut tail = 0;
                let read = batches.iter().rev().take_while(|b| {
                    let short = tail < window;
                    tail += b.len();
                    short
                });
                batches.len() - read.count()
            }
            (false, None) => 0,
        };
        if n > 1 {
            n
        } else {
            0
        }
    }

    /// Gives the layers lent for a prompt's tiles back to the expert cache,
    /// before a pass that does not run in tiles: no part of such a pass, a
    /// recorded one included, may run while they are lent.
    pub(super) fn give_back_layers(&self) -> kinetic_cuda::Result<()> {
        match &self.offload {
            Some(off) => off.borrow_mut().give_back(&self.gpu),
            None => Ok(()),
        }
    }

    /// Batches of a tile: as many full ones as [`TILE_BYTES`] of streams
    /// hold, at least two.
    pub(super) fn tile_batches(&self) -> usize {
        let width = self.streams.as_ref().map_or(1, |s| s.width());
        (TILE_BYTES / (4 * width * self.batch_rows())).max(2)
    }

    /// Runs `batches`, the first of a prompt of `total` tokens or all of
    /// it, in tiles, filling `out` as running them one by one does: hidden
    /// rows for every token, the head's for the prompt's last row, or every
    /// row with `all_rows`.
    pub(super) fn forward_tiles(
        &self,
        state: &mut CudaState,
        batches: &[&[u32]],
        total: usize,
        all_rows: bool,
        logits: bool,
        out: &mut Output,
    ) -> kinetic_cuda::Result<()> {
        let mut offload = self
            .offload
            .as_ref()
            .expect("tiles need experts")
            .borrow_mut();
        // kept lent for the prompt's next call; see `give_back_layers`
        let lent = offload.lend(&self.gpu)?;
        let ran = self.run_tiles(
            state,
            (batches, total),
            all_rows,
            logits,
            out,
            &mut offload,
            lent,
        );
        if ran.is_err() {
            offload.give_back(&self.gpu)?;
        }
        ran
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tiles(
        &self,
        state: &mut CudaState,
        (batches, total): (&[&[u32]], usize),
        all_rows: bool,
        logits: bool,
        out: &mut Output,
        offload: &mut Offload,
        lent: bool,
    ) -> kinetic_cuda::Result<()> {
        let st = self.streams.as_ref().expect("tiles need streams");
        let w = self.hidden_width();
        let tiles = tiles_of(batches, self.tile_batches());
        let tokens = |tile: &[&[u32]]| tile.iter().map(|b| b.len()).sum::<usize>();
        let most = tiles.iter().map(|t| tokens(t)).max().unwrap_or(0);
        // every batch's streams, between the layers of a tile
        let mut rows = PinnedBuffer::new(&self.gpu.ctx, most * st.width())?;
        let mut done = 0;
        for tile in tiles {
            let starts: Vec<usize> = tile
                .iter()
                .scan(done, |at, b| Some(std::mem::replace(at, *at + b.len())))
                .collect();
            st.queue_tile(
                &self.gpu,
                self.host,
                &self.layers,
                &mut state.work,
                offload,
                state.pos,
                tile,
                (lent, &mut rows),
                |work, tokens| self.embed(work, tokens),
                |i, work| {
                    let (at, n) = (starts[i], tile[i].len());
                    let head = match (all_rows, at + n == total) {
                        (true, _) => Some(0..n),
                        (false, true) => Some(n - 1..n),
                        (false, false) => None,
                    };
                    for rows in head.iter().flat_map(|r| slices(r.clone())) {
                        let m = rows.len();
                        self.queue_head(&mut work.scratch, rows)?;
                        self.read_head(&work.scratch, m, logits, out)?;
                    }
                    self.read_hidden(work, &mut out.hidden[at * w..][..n * w])
                },
            )?;
            let n = tokens(tile);
            state.pos += n;
            done += n;
        }
        Ok(())
    }
}

/// `batches` in tiles of `per_tile`, the last joining the one before when
/// it has less than half a tile's tokens, which would otherwise have every
/// layer copied over for them.
fn tiles_of<'a, 'b>(batches: &'a [&'b [u32]], per_tile: usize) -> Vec<&'a [&'b [u32]]> {
    let mut tiles: Vec<&[&[u32]]> = batches.chunks(per_tile).collect();
    let tokens = |tile: &[&[u32]]| tile.iter().map(|b| b.len()).sum::<usize>();
    if let [.., full, last] = tiles[..] {
        if 2 * tokens(last) < tokens(full) {
            tiles.truncate(tiles.len() - 2);
            tiles.push(&batches[batches.len() - full.len() - last.len()..]);
        }
    }
    tiles
}

#[cfg(test)]
mod tests {
    use super::tiles_of;

    #[test]
    fn a_short_last_tile_joins_the_one_before() {
        let (full, short) = ([0u32; 512], [0u32; 2]);
        let mut batches = vec![&full[..]; 4];
        batches.push(&short[..]);
        let sizes = |b: &[&[u32]], per: usize| -> Vec<usize> {
            tiles_of(b, per).iter().map(|t| t.len()).collect()
        };
        assert_eq!(sizes(&batches, 2), [2, 3]);
        assert_eq!(sizes(&batches[..4], 2), [2, 2]);
        assert_eq!(sizes(&batches[..4], 3), [4]);
        assert_eq!(sizes(&[&full[..]; 5], 4), [5]);
    }
}
