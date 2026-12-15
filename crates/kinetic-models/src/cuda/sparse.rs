use kinetic_cuda::{
    index_scores_len, Batch, DeviceBuffer, DeviceMatrix, IndexIo, IndexKeys, IndexShape, KvCache,
};

use super::attention::CudaAttention;
use super::scratch::Scratch;
use super::tensor::Part;
use super::{cuda_error, Gpu};
use crate::blocks::{RopeLayout, SparseAttention};
use crate::LoadError;

/// Attention over the positions an indexer picks, on the device; see
/// [`SparseAttention`].
pub(super) struct CudaSparse {
    attention: CudaAttention,
    q: DeviceMatrix,
    k: DeviceMatrix,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    shape: IndexShape,
}

/// The keys and values, and the index keys.
pub(super) struct SparseState {
    pub kv: KvCache,
    pub keys: IndexKeys,
}

/// The indexer's buffers of a pass, which every sparse layer shares.
pub(super) struct IndexWork {
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    scores: DeviceBuffer<f32>,
    keep: DeviceBuffer<u32>,
}

impl IndexWork {
    /// Buffers for passes of up to `rows` tokens through layers indexed as
    /// `shapes`, over `capacity` positions.
    pub fn new(
        gpu: &Gpu,
        shapes: &[IndexShape],
        capacity: usize,
        rows: usize,
    ) -> kinetic_cuda::Result<IndexWork> {
        let most = |f: &dyn Fn(&IndexShape) -> usize| shapes.iter().map(f).max().unwrap_or(0);
        let f32s = |len: usize| DeviceBuffer::<f32>::new(&gpu.ctx, len.max(1));
        Ok(IndexWork {
            q: f32s(rows * most(&|s| s.heads * s.dim))?,
            k: f32s(rows * most(&|s| s.dim))?,
            scores: f32s(most(&|s| index_scores_len(s, capacity)))?,
            keep: DeviceBuffer::new(&gpu.ctx, (rows * most(&|s| s.words(capacity))).max(1))?,
        })
    }

    pub fn size_bytes(&self) -> usize {
        4 * (self.q.len() + self.k.len() + self.scores.len() + self.keep.len())
    }
}

impl CudaSparse {
    pub fn upload(gpu: &Gpu, s: &SparseAttention) -> Result<CudaSparse, LoadError> {
        let rope = &s.attention.rope;
        if rope.layout != RopeLayout::Neox || rope.factors.is_some() || rope.mscale != 1.0 {
            return Err(LoadError(
                "sparse attention runs on CUDA only with plain NeoX rotations".into(),
            ));
        }
        let vector = |v: &[f32]| gpu.vector(v).map_err(cuda_error);
        Ok(CudaSparse {
            attention: CudaAttention::upload(gpu, &s.attention, Part::WHOLE)?,
            q: gpu.exact_matrix(&s.q).map_err(cuda_error)?,
            k: gpu.exact_matrix(&s.k).map_err(cuda_error)?,
            q_norm: vector(&s.q_norm)?,
            k_norm: vector(&s.k_norm)?,
            shape: IndexShape {
                heads: s.q.rows / s.head_dim,
                dim: s.head_dim,
                rope_dims: rope.dims,
                rope_base: rope.base,
                eps: s.attention.eps,
                ratio: s.ratio,
                top: s.top,
            },
        })
    }

    pub fn shape(&self) -> &IndexShape {
        &self.shape
    }

    pub fn attention(&self) -> &CudaAttention {
        &self.attention
    }

    pub fn size_bytes(&self) -> usize {
        self.attention.size_bytes() + self.q.size_bytes() + self.k.size_bytes()
    }

    pub fn new_state(
        &self,
        gpu: &Gpu,
        capacity: usize,
        rows: usize,
    ) -> kinetic_cuda::Result<SparseState> {
        Ok(SparseState {
            kv: self.attention.new_cache(gpu, capacity, rows)?,
            keys: IndexKeys::new(&gpu.ctx, &self.shape, capacity)?,
        })
    }

    /// Reads `s.h` and leaves the projected output in `s.y`.
    pub fn forward(
        &self,
        gpu: &Gpu,
        s: &mut Scratch,
        state: &mut SparseState,
        batch: &Batch,
    ) -> kinetic_cuda::Result<()> {
        let (k, stream) = (&gpu.kernels, &gpu.stream);
        let n = batch.len();
        self.attention.project(gpu, s, n)?;
        let mut index = s.index.take().expect("a scratch for the indexer");
        k.gemv_rows(&self.q, self.q.rows(), &s.h, 0..n, &mut index.q, stream)?;
        k.gemv_rows(&self.k, self.k.rows(), &s.h, 0..n, &mut index.k, stream)?;
        let io = IndexIo {
            q: &mut index.q,
            k: &index.k,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            scores: &mut index.scores,
            keep: &mut index.keep,
        };
        let mixed = k
            .index(&self.shape, io, &mut state.keys, batch, stream)
            .and_then(|keep| {
                self.attention
                    .mix_keeping(gpu, s, &mut state.kv, batch, Some(keep))
            });
        s.index = Some(index);
        mixed?;
        self.attention.output(gpu, s, n)
    }

    /// Pools the index keys of a state whose first `len` positions were
    /// just loaded.
    pub fn pool_loaded(
        &self,
        gpu: &Gpu,
        state: &mut SparseState,
        len: usize,
    ) -> kinetic_cuda::Result<()> {
        let mut batch = Batch::new(&gpu.ctx, len.max(1))?;
        batch.set(0, &vec![0; len.max(1)], &gpu.stream)?;
        gpu.kernels.index_pool_all(
            &self.shape,
            &self.k_norm,
            &mut state.keys,
            &batch,
            len,
            &gpu.stream,
        )?;
        gpu.stream.synchronize()
    }
}
