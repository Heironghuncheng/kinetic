//! The DFlash2 drafter on the device of its target: its layers, keys and
//! values and the target's head run there, and only the candidates of each
//! row and the rows themselves come back for the selector.

use std::rc::Rc;
use std::sync::Arc;

use kinetic_cuda::{
    AttentionIo, AttentionParams, AttentionShape, Batch, BlockConv, DeviceBuffer, DeviceMatrix,
    GemvInput, KvCache, KvType, RmsNorm, TopK, MAX_BATCH,
};

use super::{cuda_error, CudaModel, Gpu};
use crate::arch::dflash2::conv::Conv;
use crate::arch::dflash2::DraftLayer;
use crate::blocks::RopeLayout;
use crate::speculative::Companion;
use crate::{Dflash2, LoadError};

/// Most positions one pass of the drafter takes: a block, or a piece of
/// the positions to commit.
const ROWS: usize = 64;

/// A [`Dflash2`] drafter whose weights and sequence live on the device of
/// its target. Drafters made with [`CudaDflash2::another`] share the
/// weights and keep sequences of their own.
pub struct CudaDflash2<'a> {
    model: Arc<CudaModel<'a>>,
    host: &'a Dflash2<'a>,
    w: Rc<Weights>,
    caches: Vec<KvCache>,
    b: Buffers,
    len: usize,
}

struct Weights {
    layers: Vec<CudaDraftLayer>,
    fc: DeviceMatrix,
    fc_norm: DeviceBuffer<f32>,
    output_norm: DeviceBuffer<f32>,
}

struct CudaDraftLayer {
    shape: AttentionShape,
    attn_norm: DeviceBuffer<f32>,
    q: DeviceMatrix,
    k: DeviceMatrix,
    v: DeviceMatrix,
    o: DeviceMatrix,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    attn_conv: CudaConv,
    ffn_norm: DeviceBuffer<f32>,
    gate: DeviceMatrix,
    up: DeviceMatrix,
    down: DeviceMatrix,
    ffn_conv: CudaConv,
}

struct CudaConv {
    base: DeviceBuffer<f32>,
    proj: DeviceMatrix,
    taps: usize,
    group: usize,
}

struct Buffers {
    batch: Batch,
    positions: Vec<u32>,
    /// The residual of each row.
    x: DeviceBuffer<f32>,
    h: GemvInput,
    conv_in: GemvInput,
    folded: GemvInput,
    coef: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    mixed: GemvInput,
    y: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    act: GemvInput,
    features: GemvInput,
    scratch: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    top: TopK,
}

impl CudaConv {
    fn upload(gpu: &Gpu, c: &Conv) -> Result<CudaConv, LoadError> {
        Ok(CudaConv {
            base: gpu.vector(&c.base).map_err(cuda_error)?,
            proj: gpu.matrix(&c.proj).map_err(cuda_error)?,
            taps: c.taps,
            group: c.group,
        })
    }

    fn kernel(&self) -> BlockConv<'_> {
        BlockConv {
            base: &self.base,
            taps: self.taps,
            group: self.group,
        }
    }
}

impl CudaDraftLayer {
    fn upload(gpu: &Gpu, l: &DraftLayer) -> Result<CudaDraftLayer, LoadError> {
        let a = &l.attention;
        let matrix = |m| gpu.matrix(m).map_err(cuda_error);
        let vector = |v: &[f32]| gpu.vector(v).map_err(cuda_error);
        let norm =
            |n: &Option<Vec<f32>>| vector(n.as_deref().expect("DFlash2 heads are normalized"));
        Ok(CudaDraftLayer {
            shape: AttentionShape {
                n_head: a.n_head,
                n_head_kv: a.n_head_kv,
                head_dim: a.head_dim,
                rope_dims: a.rope.dims,
                rope_base: a.rope.base,
                rope_adjacent: a.rope.layout == RopeLayout::Adjacent,
                rope_mscale: a.rope.mscale,
                norm_after_rope: a.norm_after_rope,
                scale: a.scale.unwrap_or(1.0 / (a.head_dim as f32).sqrt()),
                eps: a.eps,
                window: a.window,
                interleaved_gate: false,
                v_norm: false,
            },
            attn_norm: vector(&l.attn_norm)?,
            q: matrix(&a.q)?,
            k: matrix(&a.k)?,
            v: matrix(&a.v)?,
            o: matrix(&a.o)?,
            q_norm: norm(&a.q_norm)?,
            k_norm: norm(&a.k_norm)?,
            attn_conv: CudaConv::upload(gpu, &l.attn_conv)?,
            ffn_norm: vector(&l.ffn_norm)?,
            gate: matrix(&l.ffn.gate)?,
            up: matrix(&l.ffn.up)?,
            down: matrix(&l.ffn.down)?,
            ffn_conv: CudaConv::upload(gpu, &l.ffn_conv)?,
        })
    }

    fn params(&self) -> AttentionParams<'_> {
        AttentionParams {
            shape: &self.shape,
            q_norm: Some(&self.q_norm),
            k_norm: Some(&self.k_norm),
            rope_factors: None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            store: true,
        }
    }

    /// Cache entries for a context of `context` positions.
    fn slots(&self, context: usize) -> usize {
        self.shape.window.unwrap_or(context) + ROWS
    }
}

impl<'a> CudaDflash2<'a> {
    /// Uploads `host` beside `model`, whose context it covers.
    pub fn new(model: Arc<CudaModel<'a>>, host: &'a Dflash2<'a>) -> Result<Self, LoadError> {
        let gpu = &model.gpu;
        let layers = host
            .layers
            .iter()
            .map(|l| CudaDraftLayer::upload(gpu, l))
            .collect::<Result<Vec<_>, _>>()?;
        if layers.is_empty() {
            return Err(LoadError("a drafter of no layers".into()));
        }
        let w = Rc::new(Weights {
            layers,
            fc: gpu.matrix(&host.fc).map_err(cuda_error)?,
            fc_norm: gpu.vector(&host.fc_norm).map_err(cuda_error)?,
            output_norm: gpu.vector(&host.output_norm).map_err(cuda_error)?,
        });
        CudaDflash2::with_weights(model, host, w).map_err(cuda_error)
    }

    /// A drafter for another sequence on the same weights.
    pub fn another(&self) -> Result<Self, LoadError> {
        let model = Arc::clone(&self.model);
        CudaDflash2::with_weights(model, self.host, Rc::clone(&self.w)).map_err(cuda_error)
    }

    fn with_weights(
        model: Arc<CudaModel<'a>>,
        host: &'a Dflash2<'a>,
        w: Rc<Weights>,
    ) -> kinetic_cuda::Result<Self> {
        let gpu = &model.gpu;
        let first = &w.layers[0];
        let slots = first.slots(model.context);
        let caches = w
            .layers
            .iter()
            .map(|l| KvCache::with_types(&gpu.ctx, &l.shape, slots, KvType::F16, KvType::F16))
            .collect::<kinetic_cuda::Result<Vec<_>>>()?;
        let b = Buffers::new(gpu, host, first, slots, model.n_vocab())?;
        Ok(CudaDflash2 {
            model,
            host,
            w,
            caches,
            b,
            len: 0,
        })
    }

    /// Device bytes the weights of `host` and its buffers take, roughly.
    pub fn device_bytes(host: &Dflash2) -> usize {
        let weights: usize = host
            .layers
            .iter()
            .map(|l| {
                let a = &l.attention;
                [&a.q, &a.k, &a.v, &a.o, &l.ffn.gate, &l.ffn.up, &l.ffn.down]
                    .iter()
                    .map(|m| 2 * m.rows * m.cols)
                    .sum::<usize>()
            })
            .sum();
        weights + 2 * host.fc.rows * host.fc.cols + (64 << 20)
    }

    fn commit_rows(&mut self, features: &[f32]) -> kinetic_cuda::Result<()> {
        let gpu = &self.model.gpu;
        let (k, stream, w) = (&gpu.kernels, &gpu.stream, &*self.w);
        let b = &mut self.b;
        let n = features.len() / w.fc.cols();
        let norm = |w| RmsNorm {
            weight: w,
            eps: self.host.eps,
        };
        b.features.upload(k, features, stream)?;
        k.gemv_rows(&w.fc, w.fc.rows(), &b.features, 0..n, &mut b.y, stream)?;
        k.rms_norm(&b.y, norm(&w.fc_norm), &mut b.h, 0, n, stream)?;
        b.batch.set(self.len, &b.positions[..n], stream)?;
        for (layer, cache) in w.layers.iter().zip(&mut self.caches) {
            k.gemv_rows(&layer.k, layer.k.rows(), &b.h, 0..n, &mut b.k, stream)?;
            k.gemv_rows(&layer.v, layer.v.rows(), &b.h, 0..n, &mut b.v, stream)?;
            let io = AttentionIo {
                q: &mut b.q,
                k: &mut b.k,
                v: &b.v,
                head_gate: None,
                scratch: &mut b.scratch,
                out: &mut b.mixed,
                keep: None,
                paged: None,
            };
            k.attention(layer.params(), io, cache, &b.batch, stream)?;
        }
        self.len += n;
        Ok(())
    }

    /// Runs a block whose input embeddings are `x` from the position after
    /// those committed and leaves the drafter's normalized output in `b.h`.
    fn backbone(&mut self, x: &[f32]) -> kinetic_cuda::Result<usize> {
        let gpu = &self.model.gpu;
        let (k, stream, w) = (&gpu.kernels, &gpu.stream, &*self.w);
        let b = &mut self.b;
        let (d, eps) = (self.host.d, self.host.eps);
        let n = x.len() / d;
        let norm = |w| RmsNorm { weight: w, eps };
        b.x.copy_range_from(0, x)?;
        b.batch.set(self.len, &b.positions[..n], stream)?;
        for (l, cache) in w.layers.iter().zip(&mut self.caches) {
            k.rms_norm(&b.x, norm(&l.attn_norm), &mut b.h, 0, n, stream)?;
            let conv = l.attn_conv.kernel();
            let proj = &l.attn_conv.proj;
            k.gemv_rows(proj, proj.rows(), &b.h, 0..n, &mut b.coef, stream)?;
            k.block_conv_input(conv, b.h.values(), &b.coef, &mut b.conv_in, n, stream)?;
            k.gemv_rows(&l.q, l.q.rows(), &b.conv_in, 0..n, &mut b.q, stream)?;
            k.gemv_rows(&l.k, l.k.rows(), &b.conv_in, 0..n, &mut b.k, stream)?;
            k.gemv_rows(&l.v, l.v.rows(), &b.conv_in, 0..n, &mut b.v, stream)?;
            let io = AttentionIo {
                q: &mut b.q,
                k: &mut b.k,
                v: &b.v,
                head_gate: None,
                scratch: &mut b.scratch,
                out: &mut b.mixed,
                keep: None,
                paged: None,
            };
            k.attention(l.params(), io, cache, &b.batch, stream)?;
            k.gemv_rows(&l.o, d, &b.mixed, 0..n, &mut b.y, stream)?;
            k.block_conv_add(conv, &b.y, &b.coef, &mut b.x, n, stream)?;

            k.rms_norm(&b.x, norm(&l.ffn_norm), &mut b.h, 0, n, stream)?;
            let conv = l.ffn_conv.kernel();
            let proj = &l.ffn_conv.proj;
            k.gemv_rows(proj, proj.rows(), &b.h, 0..n, &mut b.coef, stream)?;
            k.block_conv_input(conv, b.h.values(), &b.coef, &mut b.conv_in, n, stream)?;
            k.gemv_rows(
                &l.gate,
                l.gate.rows(),
                &b.conv_in,
                0..n,
                &mut b.gate,
                stream,
            )?;
            k.gemv_rows(&l.up, l.up.rows(), &b.conv_in, 0..n, &mut b.up, stream)?;
            k.swiglu(&b.gate, &b.up, &mut b.act, n, stream)?;
            k.gemv_rows(&l.down, d, &b.act, 0..n, &mut b.y, stream)?;
            k.block_conv_add(conv, &b.y, &b.coef, &mut b.x, n, stream)?;
        }
        k.rms_norm(&b.x, norm(&w.output_norm), &mut b.h, 0, n, stream)?;
        Ok(n)
    }

    fn draft_rows(&mut self, x: &[f32], anchor: u32) -> kinetic_cuda::Result<Vec<(u32, f32)>> {
        let rows = self.backbone(x)?;
        let (d, n, top) = (self.host.d, rows - 1, self.host.candidates());
        let (model, b) = (&*self.model, &mut self.b);
        model.queue_rows_head(&b.h, 1..rows, &mut b.folded, &mut b.logits)?;
        let (k, stream) = (&model.gpu.kernels, &model.gpu.stream);
        k.top_k(&b.logits, model.n_vocab(), n, &mut b.top, stream)?;
        let (mut ids, mut vals) = (vec![0; n * top], vec![0.0; n * top]);
        let mut hidden = vec![0.0; n * d];
        b.top.ids().copy_range_to(0, &mut ids)?;
        b.top.vals().copy_range_to(0, &mut vals)?;
        b.h.values().copy_range_to(d, &mut hidden)?;
        model.host.cap(&mut vals);
        let candidates: Vec<(u32, f32)> = ids.into_iter().zip(vals).collect();
        Ok(self.host.select(anchor, &hidden, &candidates))
    }
}

impl Buffers {
    fn new(
        gpu: &Gpu,
        host: &Dflash2,
        first: &CudaDraftLayer,
        slots: usize,
        vocab: usize,
    ) -> kinetic_cuda::Result<Buffers> {
        let ctx = &gpu.ctx;
        let f32s = |len: usize| DeviceBuffer::<f32>::new(ctx, ROWS * len);
        let inputs = |width: usize| GemvInput::batch(ctx, width, ROWS);
        let (d, s) = (host.d, &first.shape);
        let kv = s.n_head_kv * s.head_dim;
        let n_ff = host.layers[0].ffn.gate.rows;
        let block = host.max_draft();
        Ok(Buffers {
            batch: Batch::new(ctx, ROWS)?,
            positions: vec![0; ROWS],
            x: f32s(d)?,
            h: inputs(d)?,
            conv_in: inputs(d)?,
            folded: inputs(d)?,
            coef: f32s(first.attn_conv.proj.rows())?,
            q: f32s(s.q_len())?,
            k: f32s(kv)?,
            v: f32s(kv)?,
            mixed: inputs(s.n_head * s.head_dim)?,
            y: f32s(d)?,
            gate: f32s(n_ff)?,
            up: f32s(n_ff)?,
            act: inputs(n_ff)?,
            features: inputs(host.fc.cols)?,
            scratch: DeviceBuffer::new(ctx, s.scratch_len(MAX_BATCH.min(ROWS), slots))?,
            logits: DeviceBuffer::new(ctx, block * vocab)?,
            top: TopK::new(ctx, block, host.candidates())?,
        })
    }
}

impl Companion for CudaDflash2<'_> {
    fn target_layers(&self) -> &[usize] {
        self.host.target_layers()
    }

    fn reads_layer_outputs(&self) -> bool {
        true
    }

    fn n_embd(&self) -> usize {
        self.host.n_embd()
    }

    fn vocab(&self) -> usize {
        self.host.vocab()
    }

    fn max_draft(&self) -> usize {
        self.host.max_draft()
    }

    fn committed(&self) -> usize {
        self.len
    }

    fn commit(&mut self, features: &[f32]) {
        let width = self.w.fc.cols();
        for piece in features.chunks(ROWS * width) {
            self.commit_rows(piece)
                .unwrap_or_else(|e| panic!("CUDA: {e}"));
        }
    }

    fn draft(
        &mut self,
        anchor: u32,
        n: usize,
        embed: &dyn Fn(u32) -> Vec<f32>,
        _head: &dyn Fn(&[f32]) -> Vec<f32>,
    ) -> Vec<(u32, f32)> {
        let n = n.min(self.max_draft());
        if n == 0 || self.len == 0 {
            return Vec::new();
        }
        let mask = embed(self.host.mask_token());
        let mut x = embed(anchor);
        (0..n).for_each(|_| x.extend_from_slice(&mask));
        self.draft_rows(&x, anchor)
            .unwrap_or_else(|e| panic!("CUDA: {e}"))
    }

    fn reset(&mut self) {
        self.len = 0;
    }
}
