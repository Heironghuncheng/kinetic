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

use kinetic_cuda::Flow;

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
        lent: bool,
        mut embed: impl FnMut(&mut Work, &[u32]) -> kinetic_cuda::Result<()>,
        mut done: impl FnMut(usize, &mut Work) -> kinetic_cuda::Result<()>,
    ) -> kinetic_cuda::Result<()> {
        let width = self.width();
        let tokens: usize = batches.iter().map(|b| b.len()).sum();
        let mut rows = vec![0.0; tokens * width];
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
                let streams = &mut rows[at * width..(at + n) * width];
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
                    streams,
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
        ran
    }

    /// Runs part `part` of the batch in `work`, `tokens`, whose streams
    /// wait in `streams` unless it is the first part, and leaves them there
    /// unless it is the last; the layers `layers_in` belong to the part.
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
        streams: &mut [f32],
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
            b.write(streams)?;
        }
        read_tables(model, layers, states, batch, tokens, layers_in)?;
        let mut run = Part {
            states,
            b,
            experts,
            scratch,
            batch,
        };
        self.advance(gpu, layers, routed, part, &mut run, offload, Flow::Commit)?;
        let Some(&l) = routed.get(part) else {
            return Ok(());
        };
        let n = tokens.len();
        let moe = layers[l].experts.as_ref().expect("a layer with experts");
        let s = &mut *run.scratch;
        moe.finish(part, gpu, s.h.values(), &mut s.y, run.experts, offload, n)?;
        self.absorb(gpu, layers, routed, part, &mut run, offload)?;
        run.b.read(streams)
    }
}

impl CudaModel<'_> {
    /// Whether `batches` of a prompt that commits run in tiles.
    pub(super) fn tiles(&self, batches: usize) -> bool {
        self.streams.is_some() && self.routes_on_host() && self.shards.is_empty() && batches > 1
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

    /// Runs the prompt `batches` in tiles, filling `out` as running them
    /// one by one does: hidden rows for every token, the head's for the
    /// last row, or every row with `all_rows`.
    pub(super) fn forward_tiles(
        &self,
        state: &mut CudaState,
        batches: &[&[u32]],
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
        let ran = self.run_tiles(state, batches, all_rows, logits, out, &mut offload, lent);
        if ran.is_err() {
            offload.give_back(&self.gpu)?;
        }
        ran
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tiles(
        &self,
        state: &mut CudaState,
        batches: &[&[u32]],
        all_rows: bool,
        logits: bool,
        out: &mut Output,
        offload: &mut Offload,
        lent: bool,
    ) -> kinetic_cuda::Result<()> {
        let st = self.streams.as_ref().expect("tiles need streams");
        let total: usize = batches.iter().map(|b| b.len()).sum();
        let w = self.hidden_width();
        let per_tile = self.tile_batches();
        let mut done = 0;
        for tile in batches.chunks(per_tile) {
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
                lent,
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
            let n: usize = tile.iter().map(|b| b.len()).sum();
            state.pos += n;
            done += n;
        }
        Ok(())
    }
}
