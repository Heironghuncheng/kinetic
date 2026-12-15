use std::rc::Rc;

use crate::attention::{AttentionShape, KvCache, KvType};
use crate::context::Context;
use crate::error::{Error, Result};
use crate::kernels::{launch_struct, Kernels};
use crate::memory::DeviceBuffer;
use crate::module::LaunchConfig;
use crate::pinned::PinnedBuffer;
use crate::stream::Stream;

/// The staged index of a block that comes to the cache with nothing in it.
pub const NOT_STAGED: u32 = u32::MAX;

const THREADS: u32 = 256;

/// A sequence's keys and values held a block of `ratio` positions at a
/// time: an f16 cache of `slots` blocks and a table giving each block of
/// the sequence the cache block that holds it, which attention reads
/// through (see [`Paged`](crate::Paged)). Blocks come in staged from the
/// host and the rows of new positions go out the same way.
pub struct PagedKv {
    cache: KvCache,
    table: DeviceBuffer<u32>,
    ratio: usize,
    slots: usize,
    kv_dim: usize,
    staged_k: DeviceBuffer<u16>,
    staged_v: DeviceBuffer<u16>,
    moves: DeviceBuffer<u32>,
    taken_k: DeviceBuffer<u16>,
    taken_v: DeviceBuffer<u16>,
}

/// Blocks for [`PagedKv::place`]: per move, three values of `moves` give
/// the block, its cache block and the block of `k` and `v` staged for it,
/// or [`NOT_STAGED`] for none; `count` moves and `staged` blocks in all.
pub struct Moves<'a> {
    pub moves: &'a PinnedBuffer<u32>,
    pub count: usize,
    pub k: &'a PinnedBuffer<u16>,
    pub v: &'a PinnedBuffer<u16>,
    pub staged: usize,
}

#[repr(C)]
struct PlaceArgs {
    moves: u64,
    k_in: u64,
    v_in: u64,
    k: u64,
    v: u64,
    table: u64,
    ratio: u32,
    kv_dim: u32,
}

#[repr(C)]
struct TakeArgs {
    table: u64,
    k: u64,
    v: u64,
    k_out: u64,
    v_out: u64,
    ratio: u32,
    kv_dim: u32,
    pos: u32,
}

impl PagedKv {
    /// A cache of `slots` blocks for a sequence of up to `positions`, which
    /// stages up to `staged` blocks at once and takes out up to `rows` rows.
    pub fn new(
        ctx: &Rc<Context>,
        shape: &AttentionShape,
        positions: usize,
        ratio: usize,
        slots: usize,
        staged: usize,
        rows: usize,
    ) -> Result<PagedKv> {
        if shape.window.is_some() || ratio == 0 || slots == 0 {
            return Err(Error::Shape(format!(
                "a paged cache of {slots} blocks of {ratio} for {shape:?}"
            )));
        }
        let kv_dim = shape.kv_dim();
        let block = ratio * kv_dim;
        let mut table = DeviceBuffer::new(ctx, positions.div_ceil(ratio).max(1))?;
        table.zero()?;
        // blocks no token keeps are read with weight zero, which keeps them
        // out of the sums only while they hold finite values
        let mut cache = KvCache::with_types(ctx, shape, slots * ratio, KvType::F16, KvType::F16)?;
        cache.zero()?;
        Ok(PagedKv {
            cache,
            table,
            ratio,
            slots,
            kv_dim,
            staged_k: DeviceBuffer::new(ctx, staged.max(1) * block)?,
            staged_v: DeviceBuffer::new(ctx, staged.max(1) * block)?,
            moves: DeviceBuffer::new(ctx, 3 * staged.max(slots).max(1))?,
            taken_k: DeviceBuffer::new(ctx, rows.max(1) * kv_dim)?,
            taken_v: DeviceBuffer::new(ctx, rows.max(1) * kv_dim)?,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn ratio(&self) -> usize {
        self.ratio
    }

    /// Values in one row of keys or of values.
    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Most blocks staged at once.
    pub fn staged(&self) -> usize {
        self.staged_k.len() / (self.ratio * self.kv_dim)
    }

    pub fn size_bytes(&self) -> usize {
        self.cache.size_bytes()
            + 4 * (self.table.len() + self.moves.len())
            + 2 * (self.staged_k.len()
                + self.staged_v.len()
                + self.taken_k.len()
                + self.taken_v.len())
    }

    /// The cache and the table attention reads it through.
    pub fn parts(&mut self) -> (&mut KvCache, &DeviceBuffer<u32>) {
        (&mut self.cache, &self.table)
    }

    /// Queues moving blocks into the cache, the staged blocks copied to the
    /// device first.
    ///
    /// # Safety
    ///
    /// The host buffers must stay unchanged until `stream` has passed the
    /// copies.
    pub unsafe fn place(&mut self, kernels: &Kernels, m: Moves, stream: &Stream) -> Result<()> {
        let Moves {
            moves,
            count,
            k,
            v,
            staged,
        } = m;
        if count == 0 {
            return Ok(());
        }
        let block = self.ratio * self.kv_dim;
        let all = moves
            .as_slice()
            .get(..3 * count)
            .ok_or_else(|| Error::Shape(format!("{count} moves in {} values", moves.len())))?;
        let bad = all.chunks_exact(3).any(|m| {
            m[0] as usize >= self.table.len()
                || m[1] as usize >= self.slots
                || (m[2] != NOT_STAGED && m[2] as usize >= staged)
        });
        if bad || staged > self.staged() {
            return Err(Error::Shape(format!(
                "moves into a cache of {} blocks staging {staged}",
                self.slots
            )));
        }
        // SAFETY: the caller keeps the host buffers alive and unchanged
        // until the stream passes the copies; every range was checked.
        unsafe {
            moves.upload(0..3 * count, &mut self.moves, 0, stream)?;
            k.upload(0..staged * block, &mut self.staged_k, 0, stream)?;
            v.upload(0..staged * block, &mut self.staged_v, 0, stream)?;
        }
        let (k_cache, v_cache) = self.cache.f16_ptrs()?;
        let args = PlaceArgs {
            moves: self.moves.device_ptr(),
            k_in: self.staged_k.device_ptr(),
            v_in: self.staged_v.device_ptr(),
            k: k_cache,
            v: v_cache,
            table: self.table.device_ptr(),
            ratio: self.ratio as u32,
            kv_dim: self.kv_dim as u32,
        };
        let config = LaunchConfig {
            grid: [count as u32, self.ratio as u32, 1],
            block: [THREADS, 1, 1],
            shared_bytes: 0,
        };
        // SAFETY: matches `kv_place(KvPlaceArgs)`; every block and cache
        // block was checked to lie inside the table and the cache, and every
        // staged block inside the staging buffers.
        unsafe { launch_struct(&kernels.kv_place, config, stream, &args) }
    }

    /// Queues copying the keys and values of positions `pos..pos + n`,
    /// whose blocks the cache holds, into `k` and `v`.
    ///
    /// # Safety
    ///
    /// `k` and `v` must not be read, written or freed until `stream` has
    /// passed the copies.
    pub unsafe fn take(
        &mut self,
        kernels: &Kernels,
        pos: usize,
        n: usize,
        k: &mut PinnedBuffer<u16>,
        v: &mut PinnedBuffer<u16>,
        stream: &Stream,
    ) -> Result<()> {
        let rows = n * self.kv_dim;
        if n == 0 {
            return Ok(());
        }
        if (pos + n).div_ceil(self.ratio) > self.table.len() || rows > self.taken_k.len() {
            return Err(Error::Shape(format!("{n} rows from position {pos}")));
        }
        let (k_cache, v_cache) = self.cache.f16_ptrs()?;
        let args = TakeArgs {
            table: self.table.device_ptr(),
            k: k_cache,
            v: v_cache,
            k_out: self.taken_k.device_ptr(),
            v_out: self.taken_v.device_ptr(),
            ratio: self.ratio as u32,
            kv_dim: self.kv_dim as u32,
            pos: pos as u32,
        };
        let config = LaunchConfig {
            grid: [n as u32, 1, 1],
            block: [THREADS, 1, 1],
            shared_bytes: 0,
        };
        // SAFETY: matches `kv_take(KvTakeArgs)`; the positions lie inside
        // the table, whose entries all name cache blocks, and the rows fit
        // the buffers taken into, as checked.
        unsafe {
            launch_struct(&kernels.kv_take, config, stream, &args)?;
            k.download(0, &self.taken_k, 0..rows, stream)?;
            v.download(0, &self.taken_v, 0..rows, stream)
        }
    }
}
