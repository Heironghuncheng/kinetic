use kinetic_cuda::{
    index_scores_len, Batch, DeviceBuffer, DeviceMatrix, IndexIo, IndexKeys, IndexShape, KvCache,
};

use super::attention::CudaAttention;
use super::scratch::{Needs, Scratch};
use super::tensor::Part;
use super::tiers::TieredKv;
use super::timing::Marks;
use super::{cuda_error, Gpu, WIDE_VERIFY};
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
    /// The rotary scaling's divisors, which the indexer turns by too.
    rope_factors: Option<DeviceBuffer<f32>>,
    shape: IndexShape,
}

/// The keys and values, and the index keys.
pub(super) struct SparseState {
    pub kv: SparseKv,
    pub keys: IndexKeys,
}

/// Keys and values all on the device, or in tiers with only the index keys
/// of every position there.
pub(super) enum SparseKv {
    Device(KvCache),
    Tiered(Box<TieredKv>),
}

impl SparseState {
    pub fn size_bytes(&self) -> usize {
        self.keys.size_bytes()
            + match &self.kv {
                SparseKv::Device(c) => c.size_bytes(),
                SparseKv::Tiered(t) => t.size_bytes(),
            }
    }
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
        if rope.layout != RopeLayout::Neox {
            return Err(LoadError(
                "sparse attention runs on CUDA only with NeoX rotations".into(),
            ));
        }
        let vector = |v: &[f32]| gpu.vector(v).map_err(cuda_error);
        Ok(CudaSparse {
            attention: CudaAttention::upload(gpu, &s.attention, Part::WHOLE)?,
            q: gpu.exact_matrix(&s.q).map_err(cuda_error)?,
            k: gpu.exact_matrix(&s.k).map_err(cuda_error)?,
            q_norm: vector(&s.q_norm)?,
            k_norm: vector(&s.k_norm)?,
            rope_factors: rope.factors.as_deref().map(vector).transpose()?,
            shape: IndexShape {
                heads: s.q.rows / s.head_dim,
                dim: s.head_dim,
                rope_dims: rope.dims,
                rope_base: rope.base,
                rope_mscale: rope.mscale,
                eps: s.attention.eps,
                ratio: s.ratio,
                top: s.top,
            },
        })
    }

    pub fn shape(&self) -> &IndexShape {
        &self.shape
    }

    pub fn size_bytes(&self) -> usize {
        self.attention.size_bytes() + self.q.size_bytes() + self.k.size_bytes()
    }

    /// A state for `capacity` positions run in batches of up to `rows`; in
    /// tiers when the device says so.
    pub fn new_state(
        &self,
        gpu: &Gpu,
        capacity: usize,
        rows: usize,
    ) -> kinetic_cuda::Result<SparseState> {
        let Some(tiers) = &gpu.kv_tiers else {
            return Ok(SparseState {
                kv: SparseKv::Device(self.attention.new_cache(gpu, capacity, rows)?),
                keys: IndexKeys::new(&gpu.ctx, &self.shape, capacity)?,
            });
        };
        let ratio = self.shape.ratio;
        // a batch, the tokens since a checkpoint and the block before them
        let ring = (rows + WIDE_VERIFY + 2 * ratio).next_multiple_of(ratio);
        let shape = self.attention.shape();
        Ok(SparseState {
            kv: SparseKv::Tiered(Box::new(TieredKv::new(
                gpu,
                shape,
                &self.shape,
                capacity,
                rows,
                tiers,
            )?)),
            keys: IndexKeys::with_ring(&gpu.ctx, &self.shape, capacity, ring)?,
        })
    }

    /// What the layer needs of the scratch.
    pub fn needs(&self, state: &SparseState) -> Needs {
        match &state.kv {
            SparseKv::Device(c) => self.attention.needs(c.slots()),
            SparseKv::Tiered(_) => self
                .attention
                .needs_chunks(kinetic_cuda::kept_chunks(self.shape.top, self.shape.ratio)),
        }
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
        let mut marks = Marks::start(gpu);
        self.attention.project(gpu, s, n)?;
        if let Some(m) = marks.as_mut() {
            m.mark(gpu)?;
        }
        let mut index = s.index.take().expect("a scratch for the indexer");
        k.gemv_rows(&self.q, self.q.rows(), &s.h, 0..n, &mut index.q, stream)?;
        k.gemv_rows(&self.k, self.k.rows(), &s.h, 0..n, &mut index.k, stream)?;
        let io = IndexIo {
            q: &mut index.q,
            k: &index.k,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            rope_factors: self.rope_factors.as_ref(),
            scores: &mut index.scores,
            keep: &mut index.keep,
        };
        let mixed = k
            .index(&self.shape, io, &mut state.keys, batch, stream)
            .and_then(|keep| {
                if let Some(m) = marks.as_mut() {
                    m.mark(gpu)?;
                }
                Ok(keep)
            })
            .and_then(|keep| match &mut state.kv {
                SparseKv::Device(cache) => {
                    self.attention
                        .mix_keeping(gpu, s, cache, batch, Some(keep), None)
                }
                SparseKv::Tiered(t) => {
                    let pos = batch.pos();
                    for (queries, blocks) in t.plan(gpu, keep.blocks, keep.words, pos, n)? {
                        t.bring(gpu, &blocks, pos)?;
                        let (cache, paged) = t.paged(queries);
                        self.attention.mix_keeping(
                            gpu,
                            s,
                            cache,
                            batch,
                            Some(keep),
                            Some(paged),
                        )?;
                    }
                    t.take(gpu, &state.keys, pos, n)
                }
            });
        s.index = Some(index);
        mixed?;
        let Some(mut marks) = marks else {
            return self.attention.output(gpu, s, n);
        };
        marks.mark(gpu)?;
        self.attention.output(gpu, s, n)?;
        marks.mark(gpu)?;
        marks.finish()
    }

    /// The keys, values and index keys of the first `pos` positions, in
    /// the CPU's layout.
    pub fn save(&self, state: &SparseState, pos: usize) -> kinetic_cuda::Result<Vec<Vec<f32>>> {
        Ok(match &state.kv {
            SparseKv::Device(c) => {
                let (k, v) = c.save(0..pos)?;
                vec![k, v, state.keys.save(pos)?]
            }
            SparseKv::Tiered(t) => t.save(pos)?.into(),
        })
    }

    /// Fills a fresh state with `pos` positions from buffers in the layout
    /// of [`CudaSparse::save`].
    pub fn load(
        &self,
        gpu: &Gpu,
        state: &mut SparseState,
        pos: usize,
        bufs: [&[f32]; 3],
    ) -> kinetic_cuda::Result<()> {
        let [k, v, keys] = bufs;
        match &mut state.kv {
            SparseKv::Device(c) => {
                c.load(0, k, v)?;
                state.keys.load(keys)?;
                self.pool(gpu, &mut state.keys, 0, pos)
            }
            SparseKv::Tiered(t) => {
                t.load(pos, k, v, keys)?;
                state.keys.plain_positions(pos)?;
                let ring = state.keys.ring().max(self.shape.ratio);
                for from in (0..pos).step_by(ring) {
                    let to = (from + ring).min(pos);
                    let dim = self.shape.dim;
                    state.keys.put(from, &keys[from * dim..to * dim])?;
                    self.pool(gpu, &mut state.keys, from, to - from)?;
                }
                Ok(())
            }
        }
    }

    /// Readies a state cut back to `pos` positions: a ring of index keys
    /// gets back those of the block `pos` is in.
    pub fn cut(&self, state: &mut SparseState, pos: usize) -> kinetic_cuda::Result<()> {
        let SparseKv::Tiered(t) = &state.kv else {
            return Ok(());
        };
        let from = pos - pos % self.shape.ratio;
        let keys = t.keys(from, pos)?;
        state.keys.put(from, &keys)
    }

    /// Pools the index keys of the blocks positions `from..from + len`
    /// complete, their projected keys loaded.
    fn pool(
        &self,
        gpu: &Gpu,
        keys: &mut IndexKeys,
        from: usize,
        len: usize,
    ) -> kinetic_cuda::Result<()> {
        if len == 0 {
            return Ok(());
        }
        let mut batch = Batch::new(&gpu.ctx, len)?;
        batch.set(from, &vec![0; len], &gpu.stream)?;
        gpu.kernels.index_pool_all(
            &self.shape,
            &self.k_norm,
            self.rope_factors.as_ref(),
            keys,
            &batch,
            len,
            &gpu.stream,
        )?;
        gpu.stream.synchronize()
    }
}
