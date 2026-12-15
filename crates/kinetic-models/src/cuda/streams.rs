//! A residual of several streams on the device (Qwen4's hyper-connections):
//! the streams of every token are a buffer of their own, each block's input
//! is mixed from them and its output added back to each; see `Streams`.

use std::ops::Range;

use kinetic_cuda::{
    Batch, DeviceBuffer, DeviceMatrix, Flow, GemvInput, Graph, PinnedBuffer, Stream, StreamShape,
};

use super::experts::{ExpertWork, Offload};
use super::layer::{CudaLayer, CudaMixer, LayerState};
use super::network::gemv_bytes;
use super::scratch::{Scratch, Work};
use super::{cuda_error, Gpu};
use crate::blocks::{Mixer, StreamMix, Streams};
use crate::{LoadError, Model};

pub(super) struct CudaStreams {
    shape: StreamShape,
    rank: usize,
    /// Per layer, the mixes before its token mixer and its feed-forward;
    /// `None` for an input layer.
    mixes: Vec<Option<[CudaMix; 2]>>,
    head: CudaMix,
}

struct CudaMix {
    norm: DeviceBuffer<f32>,
    down: DeviceMatrix,
    inject: Option<DeviceMatrix>,
    up: DeviceMatrix,
}

/// A state's buffers for running the streams on batches of up to `rows`.
pub(super) struct StreamBuffers {
    wide: DeviceBuffer<f32>,
    normed: GemvInput,
    low: DeviceBuffer<f32>,
    low_in: GemvInput,
    inject: DeviceBuffer<f32>,
    weights: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    /// Per batch length, the parts of a pass over that many tokens,
    /// recorded once.
    graphs: Vec<Vec<Graph>>,
    /// The input the token mixer of each tapped layer visit read, one
    /// plane of `rows` rows per tap, and the visits they were made for.
    taps: DeviceBuffer<f32>,
    tapped: Vec<usize>,
    rows: usize,
}

impl CudaMix {
    fn upload(gpu: &Gpu, m: &StreamMix) -> Result<CudaMix, LoadError> {
        let matrix = |m| gpu.matrix(m).map_err(cuda_error);
        Ok(CudaMix {
            norm: gpu.vector(&m.norm).map_err(cuda_error)?,
            down: matrix(&m.down)?,
            inject: m.inject.as_ref().map(matrix).transpose()?,
            up: matrix(&m.up)?,
        })
    }

    fn size_bytes(&self) -> usize {
        [&self.down, &self.up]
            .into_iter()
            .chain(&self.inject)
            .map(DeviceMatrix::size_bytes)
            .sum::<usize>()
            + 4 * self.norm.len()
    }
}

impl CudaStreams {
    pub fn upload(gpu: &Gpu, model: &Model, s: &Streams) -> Result<CudaStreams, LoadError> {
        let mixes = s
            .mixes
            .iter()
            .map(|m| {
                m.as_ref()
                    .map(|[a, b]| Ok([CudaMix::upload(gpu, a)?, CudaMix::upload(gpu, b)?]))
                    .transpose()
            })
            .collect::<Result<Vec<_>, LoadError>>()?;
        Ok(CudaStreams {
            shape: StreamShape {
                count: s.count,
                d: model.n_embd,
                eps: s.eps,
            },
            rank: s.head.down.rows,
            mixes,
            head: CudaMix::upload(gpu, &s.head)?,
        })
    }

    pub fn size_bytes(&self) -> usize {
        self.mixes
            .iter()
            .flatten()
            .flatten()
            .chain([&self.head])
            .map(CudaMix::size_bytes)
            .sum()
    }

    pub fn buffers(&self, gpu: &Gpu, rows: usize) -> kinetic_cuda::Result<StreamBuffers> {
        let s = &self.shape;
        let f32s = |len: usize| DeviceBuffer::<f32>::new(&gpu.ctx, rows * len);
        Ok(StreamBuffers {
            wide: f32s(s.width())?,
            normed: GemvInput::batch(&gpu.ctx, s.width(), rows)?,
            low: f32s(self.rank)?,
            low_in: GemvInput::batch(&gpu.ctx, self.rank, rows)?,
            inject: f32s(s.count)?,
            weights: f32s(s.count)?,
            gate: f32s(s.width())?,
            graphs: Vec::new(),
            taps: DeviceBuffer::new(&gpu.ctx, 1)?,
            tapped: Vec::new(),
            rows,
        })
    }

    /// Queues `m` over the `n` rows of the streams into `out`, and with an
    /// injection the weights of the block's output per stream.
    fn mix(
        &self,
        gpu: &Gpu,
        m: &CudaMix,
        b: &mut StreamBuffers,
        out: &mut GemvInput,
        n: usize,
    ) -> kinetic_cuda::Result<()> {
        let (k, stream, s) = (&gpu.kernels, &gpu.stream, &self.shape);
        k.stream_norm(s, &b.wide, &m.norm, &mut b.normed, n, stream)?;
        k.gemv_rows(&m.down, self.rank, &b.normed, 0..n, &mut b.low, stream)?;
        if let Some(inject) = &m.inject {
            k.gemv_rows(inject, s.count, &b.normed, 0..n, &mut b.inject, stream)?;
        }
        let inject = m.inject.as_ref().map(|_| &b.inject);
        k.stream_low(s, &b.low, inject, &mut b.low_in, &mut b.weights, n, stream)?;
        k.gemv_rows(&m.up, s.width(), &b.low_in, 0..n, &mut b.gate, stream)?;
        k.stream_mix(s, &b.normed, &b.gate, out, n, stream)
    }

    /// Queues `layers` of `model` over the batch of `work`, whose embeddings
    /// of `tokens` are in its scratch, and leaves the head's input in the
    /// scratch. The host reads each layer's routing back when some experts
    /// live off the device; with `record`, the work between two read-backs
    /// runs as a graph the state keeps for batches of this length, recorded
    /// the first time. The input the token mixer of each visit in `taps`
    /// reads is kept for [`StreamBuffers::read_taps`].
    #[allow(clippy::too_many_arguments)]
    pub fn queue(
        &self,
        gpu: &Gpu,
        model: &Model,
        layers: &[CudaLayer],
        work: &mut Work,
        offload: &mut Offload,
        tokens: &[u32],
        flow: Flow,
        record: bool,
        taps: &[usize],
    ) -> kinetic_cuda::Result<()> {
        let n = work.batch.len();
        let Work {
            batch,
            scratch,
            layers: states,
            experts,
            streams,
            ..
        } = work;
        let b = streams.as_mut().expect("a state of a model with streams");
        b.set_taps(gpu, taps, self.shape.d)?;
        let slots = tap_slots(taps, &self.mixes);
        let experts = experts.as_mut().expect("a state of an expert model");
        read_tables(model, layers, states, batch, tokens, 0..layers.len())?;
        let routed = routed_layers(layers);
        if b.graphs.len() <= n {
            b.graphs.resize_with(n + 1, Vec::new);
        }
        let mut graphs = std::mem::take(&mut b.graphs[n]);
        let record = record && flow == Flow::Commit && !offload.is_resident();
        let replay = record && graphs.len() == routed.len() + 1;
        if !replay {
            graphs.clear();
        }
        for part in 0..=routed.len() {
            if let Some(p) = part.checked_sub(1) {
                let l = &layers[routed[p]];
                let routed = l.experts.as_ref().expect("a layer with experts");
                routed.finish(
                    p,
                    gpu,
                    scratch.h.values(),
                    &mut scratch.y,
                    experts,
                    offload,
                    n,
                )?;
            }
            let mut queue_part = || {
                let mut run = Part {
                    states: &mut *states,
                    b: &mut *b,
                    experts: &mut *experts,
                    scratch: &mut *scratch,
                    batch,
                };
                if let Some(p) = part.checked_sub(1) {
                    self.absorb(gpu, layers, &routed, p, &mut run, offload)?;
                }
                self.advance(
                    gpu,
                    layers,
                    (&routed, &slots),
                    part,
                    &mut run,
                    offload,
                    flow,
                )
            };
            if replay {
                graphs[part].launch(&gpu.stream)?;
            } else if record {
                let graph = gpu.stream.capture(queue_part)?;
                graph.launch(&gpu.stream)?;
                graphs.push(graph);
            } else {
                queue_part()?;
            }
        }
        b.graphs[n] = graphs;
        Ok(())
    }

    /// Queues the experts of the layer `routed[p]` gathered into its output
    /// and added to the streams, which ends part `p + 1`'s wait for them.
    pub(super) fn absorb(
        &self,
        gpu: &Gpu,
        layers: &[CudaLayer],
        routed: &[usize],
        p: usize,
        run: &mut Part,
        offload: &Offload,
    ) -> kinetic_cuda::Result<()> {
        let n = run.batch.len();
        let moe = layers[routed[p]]
            .experts
            .as_ref()
            .expect("a layer with experts");
        moe.gather(p, gpu, &mut run.scratch.y, run.experts, offload, n)?;
        let (k, b) = (&gpu.kernels, &mut *run.b);
        k.stream_add(
            &self.shape,
            &mut b.wide,
            &run.scratch.y,
            &b.weights,
            n,
            &gpu.stream,
        )
    }

    /// Queues the rest of part `part` after [`CudaStreams::absorb`], up to
    /// the read-back of the routing of the layer `routed[part]`: the streams
    /// made for the first part, the layers before that one, and that one up
    /// to its scores and their read-back; the head's mix after the last.
    /// `slots` gives each layer the taps its token mixer's input goes to.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        &self,
        gpu: &Gpu,
        layers: &[CudaLayer],
        (routed, slots): (&[usize], &[Vec<usize>]),
        part: usize,
        run: &mut Part,
        offload: &Offload,
        flow: Flow,
    ) -> kinetic_cuda::Result<()> {
        let (k, stream, shape) = (&gpu.kernels, &gpu.stream, &self.shape);
        let Part {
            states,
            b,
            experts,
            scratch: s,
            batch,
        } = run;
        let n = batch.len();
        let first = match part.checked_sub(1) {
            Some(p) => routed[p] + 1,
            None => {
                k.stream_spread(shape, &mut b.wide, &s.x, n, stream)?;
                0
            }
        };
        let Some(&last) = routed.get(part) else {
            return self.mix(gpu, &self.head, b, &mut s.h, n);
        };
        for i in first..=last {
            let (layer, state) = (&layers[i], &mut states[i]);
            let Some([before_mixer, before_ffn]) = &self.mixes[i] else {
                let (CudaMixer::Ngram(g), LayerState::Ngram(st)) = (&layer.mixer, state) else {
                    unreachable!("a layer without mixes adds an n-gram input")
                };
                g.queue(gpu, shape, st, &mut b.wide, batch)?;
                continue;
            };
            self.mix(gpu, before_mixer, b, &mut s.h, n)?;
            for &slot in &slots[i] {
                let at = slot * b.rows * shape.d;
                b.taps
                    .copy_from_device(at, s.h.values(), 0..n * shape.d, stream)?;
            }
            layer.mixer.forward(gpu, s, state, flow, batch)?;
            k.stream_add(shape, &mut b.wide, &s.y, &b.weights, n, stream)?;
            self.mix(gpu, before_ffn, b, &mut s.h, n)?;
            layer.shared(gpu, s, n)?;
            if let Some(moe) = &layer.experts {
                moe.score(gpu, &s.h, n, &mut experts.gates)?;
                moe.send(part, gpu, s.h.values(), experts, offload, n)?;
            }
        }
        Ok(())
    }

    /// Values of the streams per token.
    pub(super) fn width(&self) -> usize {
        self.shape.width()
    }
}

/// The layers of `layers` with routed experts.
pub(super) fn routed_layers(layers: &[CudaLayer]) -> Vec<usize> {
    (0..layers.len())
        .filter(|&i| layers[i].experts.is_some())
        .collect()
}

/// Reads the n-gram tables of the layers `range` for `tokens`, which
/// `batch` holds.
pub(super) fn read_tables(
    model: &Model,
    layers: &[CudaLayer],
    states: &mut [LayerState],
    batch: &Batch,
    tokens: &[u32],
    range: Range<usize>,
) -> kinetic_cuda::Result<()> {
    for i in range {
        if let (CudaMixer::Ngram(g), LayerState::Ngram(st), Mixer::Ngram(host)) =
            (&layers[i].mixer, &mut states[i], &model.layers[i].mixer)
        {
            g.read_table(host, st, batch.pos(), tokens)?;
        }
    }
    Ok(())
}

/// The state's buffers one part runs on.
pub(super) struct Part<'a> {
    pub states: &'a mut [LayerState],
    pub b: &'a mut StreamBuffers,
    pub experts: &'a mut ExpertWork,
    pub scratch: &'a mut Scratch,
    pub batch: &'a Batch,
}

/// For each layer, the taps its token mixer's input goes to: those of its
/// own visit and of the input layers' visits just before it.
fn tap_slots(taps: &[usize], mixes: &[Option<[CudaMix; 2]>]) -> Vec<Vec<usize>> {
    let mut slots = vec![Vec::new(); mixes.len()];
    let mut waiting = Vec::new();
    for (i, mix) in mixes.iter().enumerate() {
        waiting.push(i);
        if mix.is_some() {
            slots[i] = (0..taps.len())
                .filter(|&j| waiting.contains(&taps[j]))
                .collect();
            waiting.clear();
        }
    }
    slots
}

impl StreamBuffers {
    /// Makes room for the taps of `taps`, dropping the parts recorded
    /// without them.
    fn set_taps(&mut self, gpu: &Gpu, taps: &[usize], d: usize) -> kinetic_cuda::Result<()> {
        if self.tapped == taps {
            return Ok(());
        }
        self.graphs.clear();
        self.taps = DeviceBuffer::new(&gpu.ctx, (taps.len() * self.rows * d).max(1))?;
        self.tapped = taps.to_vec();
        Ok(())
    }

    /// Copies what each tap kept of the first `n` rows of the last batch to
    /// `out`, a plane of `n` rows per tap.
    pub fn read_taps(&self, n: usize, d: usize, out: &mut [f32]) -> kinetic_cuda::Result<()> {
        for (j, plane) in out.chunks_exact_mut(n * d).enumerate() {
            self.taps.copy_range_to(j * self.rows * d, plane)?;
        }
        Ok(())
    }

    /// Copies the streams of the first rows of the last batch, as many as
    /// `out` holds, to `out`.
    pub fn read(&self, out: &mut [f32]) -> kinetic_cuda::Result<()> {
        self.wide.copy_range_to(0, out)
    }

    /// Queues setting the streams of the first rows to `range` of `rows`.
    ///
    /// # Safety
    ///
    /// `range` of `rows` must not be written, nor `rows` freed, until the
    /// stream has passed the copy.
    pub unsafe fn load_from(
        &mut self,
        rows: &PinnedBuffer<f32>,
        range: Range<usize>,
        stream: &Stream,
    ) -> kinetic_cuda::Result<()> {
        // SAFETY: the caller vouches for `rows`.
        unsafe { rows.upload(range, &mut self.wide, 0, stream) }
    }

    /// Queues copying the streams of the first `len` values into `rows`
    /// from `at`.
    ///
    /// # Safety
    ///
    /// Those values of `rows` must not be read or written, nor `rows` freed,
    /// until the stream has passed the copy.
    pub unsafe fn save_to(
        &self,
        rows: &mut PinnedBuffer<f32>,
        at: usize,
        len: usize,
        stream: &Stream,
    ) -> kinetic_cuda::Result<()> {
        // SAFETY: the caller vouches for `rows`.
        unsafe { rows.download(at, &self.wide, 0..len, stream) }
    }

    pub fn size_bytes(&self) -> usize {
        let f32s = [
            &self.wide,
            &self.low,
            &self.inject,
            &self.weights,
            &self.gate,
            &self.taps,
        ];
        4 * f32s.iter().map(|b| b.len()).sum::<usize>()
            + gemv_bytes(&self.normed)
            + gemv_bytes(&self.low_in)
    }
}
