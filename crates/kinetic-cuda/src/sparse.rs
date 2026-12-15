use std::rc::Rc;

use crate::attention::KeepMask;
use crate::batch::Batch;
use crate::context::Context;
use crate::error::{Error, Result};
use crate::gemv::MAX_BATCH;
use crate::kernels::{arg, launch_struct, Kernels};
use crate::memory::DeviceBuffer;
use crate::module::LaunchConfig;
use crate::pinned::PinnedBuffer;
use crate::stream::Stream;

/// Must match sparse.cuh.
const SELECT_THREADS: u32 = 1024;
const SCORE_POOLS: usize = 64;
const SCORE_THREADS: u32 = 128;

/// The fixed shape of a sparse attention layer's indexer.
#[derive(Clone, Copy, Debug)]
pub struct IndexShape {
    pub heads: usize,
    /// 128.
    pub dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    /// Scales the rotated values, as rotary scaling may.
    pub rope_mscale: f32,
    pub eps: f32,
    /// Positions per block.
    pub ratio: usize,
    /// Most complete blocks a token attends to.
    pub top: usize,
}

impl IndexShape {
    /// Blocks of a sequence of `capacity` positions.
    fn blocks(&self, capacity: usize) -> usize {
        capacity / self.ratio
    }

    /// Words of one token's mask over `capacity` positions.
    pub fn words(&self, capacity: usize) -> usize {
        capacity.div_ceil(self.ratio).div_ceil(32)
    }

    fn check(&self) -> Result<()> {
        let ok = self.dim == 128
            && self.heads > 0
            && self.ratio > 1
            && self.top > 0
            && self.rope_dims.is_multiple_of(2)
            && self.rope_dims <= self.dim;
        if ok {
            Ok(())
        } else {
            Err(Error::Shape(format!("unsupported indexer {self:?}")))
        }
    }
}

/// The index keys of a sequence: every position's as projected, or only
/// the latest in a ring, with every position's (time, row, column) rotary
/// position, and each complete block's pooled.
pub struct IndexKeys {
    keys: DeviceBuffer<f32>,
    positions: DeviceBuffer<u32>,
    pooled: DeviceBuffer<f32>,
    capacity: usize,
    /// Positions `keys` holds as a ring; 0 for all of them.
    ring: usize,
    dim: usize,
}

impl IndexKeys {
    pub fn new(ctx: &Rc<Context>, shape: &IndexShape, capacity: usize) -> Result<IndexKeys> {
        IndexKeys::with_ring(ctx, shape, capacity, 0)
    }

    /// Index keys that keep the projected keys of only the last `ring`
    /// positions, a multiple of the block size, at least a block more than
    /// any batch; 0 keeps all of them.
    pub fn with_ring(
        ctx: &Rc<Context>,
        shape: &IndexShape,
        capacity: usize,
        ring: usize,
    ) -> Result<IndexKeys> {
        shape.check()?;
        if !ring.is_multiple_of(shape.ratio) {
            return Err(Error::Shape(format!(
                "a ring of {ring} index keys for blocks of {}",
                shape.ratio
            )));
        }
        let held = if ring == 0 { capacity } else { ring };
        Ok(IndexKeys {
            keys: DeviceBuffer::new(ctx, held * shape.dim)?,
            positions: DeviceBuffer::new(ctx, 3 * capacity.max(1))?,
            pooled: DeviceBuffer::new(ctx, shape.blocks(capacity).max(1) * shape.dim)?,
            capacity,
            ring,
            dim: shape.dim,
        })
    }

    /// Where `keys` holds position `pos`.
    fn row(&self, pos: usize) -> usize {
        match self.ring {
            0 => pos,
            ring => pos % ring,
        }
    }

    /// Queues copying the projected keys of positions `pos..pos + n`, all
    /// in the ring, into `out`.
    ///
    /// # Safety
    ///
    /// `out` must not be read, written or freed until `stream` has passed
    /// the copies.
    pub unsafe fn take(
        &self,
        pos: usize,
        n: usize,
        out: &mut PinnedBuffer<f32>,
        stream: &Stream,
    ) -> Result<()> {
        let mut done = 0;
        while done < n {
            let row = self.row(pos + done);
            let len = (n - done).min(self.keys.len() / self.dim - row);
            // SAFETY: as the caller guarantees for `out`.
            unsafe {
                out.download(
                    done * self.dim,
                    &self.keys,
                    row * self.dim..(row + len) * self.dim,
                    stream,
                )?;
            }
            done += len;
        }
        Ok(())
    }

    /// Writes projected keys of positions `pos..`, one row of the key size
    /// each, where the ring or the buffer holds them.
    pub fn put(&mut self, pos: usize, keys: &[f32]) -> Result<()> {
        let n = keys.len() / self.dim;
        let mut done = 0;
        while done < n {
            let row = self.row(pos + done);
            let len = (n - done).min(self.keys.len() / self.dim - row);
            self.keys.copy_range_from(
                row * self.dim,
                &keys[done * self.dim..(done + len) * self.dim],
            )?;
            done += len;
        }
        Ok(())
    }

    pub fn size_bytes(&self) -> usize {
        4 * (self.keys.len() + self.positions.len() + self.pooled.len())
    }

    /// Positions the ring of projected keys holds, 0 when it holds all.
    pub fn ring(&self) -> usize {
        self.ring
    }

    /// The projected keys of positions `0..len`, of keys that keep all.
    pub fn save(&self, len: usize) -> Result<Vec<f32>> {
        if self.ring != 0 {
            return Err(Error::Shape(
                "a ring of index keys keeps only the latest".into(),
            ));
        }
        let mut out = vec![0.0; len * self.keys.len() / self.capacity];
        self.keys.copy_range_to(0, &mut out)?;
        Ok(out)
    }

    /// Writes projected keys from [`IndexKeys::save`] at position 0 on, each
    /// turning by its position; the pooled keys come from
    /// [`Kernels::index_pool_all`].
    pub fn load(&mut self, keys: &[f32]) -> Result<()> {
        self.plain_positions(keys.len() / self.dim)?;
        self.keys.copy_range_from(0, keys)
    }

    /// Gives positions `0..len` the rotary positions of text, the same on
    /// every axis.
    pub fn plain_positions(&mut self, len: usize) -> Result<()> {
        let positions: Vec<u32> = (0..len as u32).flat_map(|p| [p; 3]).collect();
        self.positions.copy_range_from(0, &positions)
    }
}

/// A pass's indexer buffers: queries and keys as projected, the scores of
/// up to [`MAX_BATCH`] tokens and the masks of every token.
pub struct IndexIo<'a> {
    pub q: &'a mut DeviceBuffer<f32>,
    pub k: &'a DeviceBuffer<f32>,
    pub q_norm: &'a DeviceBuffer<f32>,
    pub k_norm: &'a DeviceBuffer<f32>,
    /// Per-pair divisors of the rotation frequencies, as rotary scaling
    /// sets them.
    pub rope_factors: Option<&'a DeviceBuffer<f32>>,
    pub scores: &'a mut DeviceBuffer<f32>,
    pub keep: &'a mut DeviceBuffer<u32>,
}

#[repr(C)]
struct IndexArgs {
    batch: u64,
    q: u64,
    k: u64,
    q_norm: u64,
    k_norm: u64,
    keys: u64,
    pooled: u64,
    scores: u64,
    keep: u64,
    grid: u64,
    positions: u64,
    heads: u32,
    dim: u32,
    rope_dims: u32,
    rope_base: f32,
    eps: f32,
    ratio: u32,
    top: u32,
    blocks: u32,
    words: u32,
    n: u32,
    first: u32,
    ring: u32,
    rope_factors: u64,
    rope_mscale: f32,
}

/// Values of the scores a pass over up to [`MAX_BATCH`] tokens at a time
/// needs over `capacity` positions.
pub fn index_scores_len(shape: &IndexShape, capacity: usize) -> usize {
    MAX_BATCH * shape.blocks(capacity).max(1)
}

impl Kernels {
    /// Queues the indexer for the tokens of `batch`: their keys stored, the
    /// blocks they complete pooled, their queries prepared, and the mask of
    /// the blocks each attends to written to `io.keep`, which the returned
    /// [`KeepMask`] describes.
    pub fn index<'k>(
        &self,
        shape: &IndexShape,
        io: IndexIo<'k>,
        keys: &mut IndexKeys,
        batch: &Batch,
        stream: &Stream,
    ) -> Result<KeepMask<'k>> {
        shape.check()?;
        let n = batch.len();
        let capacity = keys.capacity;
        let (blocks, words) = (shape.blocks(capacity).max(1), shape.words(capacity));
        if batch.pos() + n > capacity || (keys.ring != 0 && n + shape.ratio > keys.ring) {
            return Err(Error::Shape(format!(
                "positions up to {} in index keys of {capacity}, ring {}",
                batch.pos() + n,
                keys.ring
            )));
        }
        io.q.check_holds(n * shape.heads * shape.dim, "index queries")?;
        io.k.check_holds(n * shape.dim, "index keys")?;
        io.q_norm.check_holds(shape.dim, "index query norm")?;
        io.k_norm.check_holds(shape.dim, "index key norm")?;
        io.scores
            .check_holds(n.min(MAX_BATCH) * blocks, "index scores")?;
        io.keep.check_holds(n * words, "attention mask")?;
        let mut args = IndexArgs {
            batch: batch.device_ptr(),
            q: io.q.device_ptr(),
            k: io.k.device_ptr(),
            q_norm: io.q_norm.device_ptr(),
            k_norm: io.k_norm.device_ptr(),
            keys: keys.keys.device_ptr(),
            pooled: keys.pooled.device_ptr(),
            scores: io.scores.device_ptr(),
            keep: io.keep.device_ptr(),
            grid: batch.grid_ptr(),
            positions: keys.positions.device_ptr(),
            heads: shape.heads as u32,
            dim: shape.dim as u32,
            rope_dims: shape.rope_dims as u32,
            rope_base: shape.rope_base,
            eps: shape.eps,
            ratio: shape.ratio as u32,
            top: shape.top as u32,
            blocks: blocks as u32,
            words: words as u32,
            n: n as u32,
            first: 0,
            ring: keys.ring as u32,
            rope_factors: io.rope_factors.map_or(0, DeviceBuffer::device_ptr),
            rope_mscale: shape.rope_mscale,
        };
        let config = |grid: [usize; 2], threads: u32| LaunchConfig {
            grid: [grid[0] as u32, grid[1] as u32, 1],
            block: [threads, 1, 1],
            shared_bytes: 0,
        };
        let dim = shape.dim as u32;
        // SAFETY: the kernels take `IndexArgs`. Every buffer holds what `n`
        // tokens touch, as checked: keys, their positions and pooled keys up
        // to the batch's last position, scores of MAX_BATCH tokens per launch
        // and masks of `words` per token; grid positions, when the batch has
        // them, follow its ids.
        unsafe {
            launch_struct(
                &self.index_prepare,
                config([n, shape.heads + 1], dim),
                stream,
                &args,
            )?;
            launch_struct(&self.index_pool, config([n, 1], dim), stream, &args)?;
            for first in (0..n).step_by(MAX_BATCH) {
                let m = (n - first).min(MAX_BATCH);
                args.first = first as u32;
                let chunks = blocks.div_ceil(SCORE_POOLS);
                launch_struct(
                    &self.index_scores,
                    config([m, chunks], SCORE_THREADS),
                    stream,
                    &args,
                )?;
                launch_struct(
                    &self.index_select,
                    config([m, 1], SELECT_THREADS),
                    stream,
                    &args,
                )?;
            }
        }
        Ok(KeepMask {
            blocks: io.keep,
            ratio: shape.ratio,
            words,
        })
    }

    /// Queues pooling every block that positions `pos..pos + len` complete,
    /// `batch` starting at `pos`, as after loading their keys; a ring must
    /// hold the blocks whole, from a `pos` at a block's start.
    #[allow(clippy::too_many_arguments)]
    pub fn index_pool_all(
        &self,
        shape: &IndexShape,
        k_norm: &DeviceBuffer<f32>,
        rope_factors: Option<&DeviceBuffer<f32>>,
        keys: &mut IndexKeys,
        batch: &Batch,
        len: usize,
        stream: &Stream,
    ) -> Result<()> {
        shape.check()?;
        if len == 0 {
            return Ok(());
        }
        let args = IndexArgs {
            batch: batch.device_ptr(),
            q: 0,
            k: 0,
            q_norm: 0,
            k_norm: k_norm.device_ptr(),
            keys: keys.keys.device_ptr(),
            pooled: keys.pooled.device_ptr(),
            scores: 0,
            keep: 0,
            grid: 0,
            positions: keys.positions.device_ptr(),
            heads: shape.heads as u32,
            dim: shape.dim as u32,
            rope_dims: shape.rope_dims as u32,
            rope_base: shape.rope_base,
            eps: shape.eps,
            ratio: shape.ratio as u32,
            top: shape.top as u32,
            blocks: 0,
            words: 0,
            n: len as u32,
            first: 0,
            ring: keys.ring as u32,
            rope_factors: rope_factors.map_or(0, DeviceBuffer::device_ptr),
            rope_mscale: shape.rope_mscale,
        };
        let pos = batch.pos();
        let ring_fits = keys.ring == 0 || (pos.is_multiple_of(shape.ratio) && len <= keys.ring);
        if pos + len > keys.capacity || !ring_fits {
            return Err(Error::Shape(format!(
                "pooling {len} positions from {pos} in index keys of {}",
                keys.capacity
            )));
        }
        let config = LaunchConfig {
            grid: [len as u32, 1, 1],
            block: [shape.dim as u32, 1, 1],
            shared_bytes: 0,
        };
        // SAFETY: matches `index_pool(IndexArgs)`; it reads the keys of the
        // blocks the positions complete, all held as checked, and their
        // positions, and writes their pooled keys below the capacity.
        unsafe { launch_struct(&self.index_pool, config, stream, &args) }
    }
}

impl Kernels {
    /// Queues writing to `out` from word `at` on the blocks that any of
    /// the masks of `tokens` in `keep`, `words` words each, keeps.
    pub fn index_union(
        &self,
        keep: &DeviceBuffer<u32>,
        words: usize,
        tokens: std::ops::Range<usize>,
        out: &mut DeviceBuffer<u32>,
        at: usize,
        stream: &Stream,
    ) -> Result<()> {
        keep.check_holds(tokens.end * words, "attention masks")?;
        out.check_holds(at + words, "union of masks")?;
        let (keep, out_ptr) = (keep.ptr_at(tokens.start * words), out.ptr_at(at));
        let (w, count) = (words as u32, tokens.len() as u32);
        let config = LaunchConfig {
            grid: [w.div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_bytes: 0,
        };
        let mut args = [arg(&keep), arg(&out_ptr), arg(&w), arg(&count)];
        // SAFETY: matches `index_union(const unsigned*, unsigned*, unsigned,
        // unsigned)`; both buffers hold what it touches, as checked.
        unsafe { self.index_union.launch(config, stream, &mut args) }
    }
}
