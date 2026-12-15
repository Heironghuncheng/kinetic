//! Keys and values of sparse attention kept off the device, in host memory
//! and a file, with a device cache of the blocks attention picks; see
//! [`crate::kv_blocks`].

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use kinetic_cuda::{
    kept_chunks, AttentionShape, DeviceBuffer, Error, IndexKeys, IndexShape, KvCache, Moves, Paged,
    PagedKv, PinnedBuffer, NOT_STAGED, PAGED_QUERIES,
};

use super::Gpu;
use crate::kv_blocks::{BlockCache, BlockStore, KvRounding, LossyTiles, StoreStats};

/// Where a sparse attention layer keeps its keys and values: a device cache
/// of `device_blocks` blocks, records in up to `host_bytes` of host memory,
/// and the rest in a file in `dir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvTiers {
    pub device_blocks: usize,
    pub host_bytes: usize,
    pub dir: PathBuf,
    /// Rounds the keys and values of all but the latest positions in host
    /// memory and the file, which changes what attention reads; `None`
    /// keeps them exact.
    pub rounding: Option<KvRounding>,
}

/// Positions rounded together.
const TILE: usize = 128;
/// Latest positions that stay exact, past those a checkpoint may undo.
const KEEP_EXACT: usize = 2 * TILE;
/// Most tiles rounded together.
const ROUNDED_AT_ONCE: usize = 64;

/// What the tiers of one or more layers have done.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierStats {
    /// Blocks attention asked for, the batch's own included.
    pub asked: u64,
    /// Of those, blocks the device cache held.
    pub device_hits: u64,
    /// Blocks copied to the device from host memory or the file.
    pub copied: u64,
    pub store: StoreStats,
    /// Positions held rounded, in the layer that holds most.
    pub rounded: usize,
    /// Seconds spent reading copied blocks from host memory or the file
    /// and decoding rounded ones.
    pub staging_seconds: f64,
}

impl TierStats {
    pub fn add(&mut self, other: &TierStats) {
        self.asked += other.asked;
        self.device_hits += other.device_hits;
        self.copied += other.copied;
        self.store.hits += other.store.hits;
        self.store.reads += other.store.reads;
        self.store.writes += other.store.writes;
        self.rounded = self.rounded.max(other.rounded);
        self.staging_seconds += other.staging_seconds;
    }
}

/// Blocks staged for one copy to the device; more go in rounds.
const STAGED: usize = 512;

/// Tells the files of states apart.
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

/// One layer's keys and values in tiers. Every block lives in the store;
/// the device cache holds those in use, and the rows of the latest batch
/// wait in `taken` until the next step moves them into the store.
pub(super) struct TieredKv {
    paged: PagedKv,
    cache: BlockCache,
    store: RefCell<BlockStore>,
    lossy: Option<RefCell<LossyTiles>>,
    union: DeviceBuffer<u32>,
    union_host: PinnedBuffer<u32>,
    moves: PinnedBuffer<u32>,
    staged_k: PinnedBuffer<u16>,
    staged_v: PinnedBuffer<u16>,
    taken_k: PinnedBuffer<u16>,
    taken_v: PinnedBuffer<u16>,
    taken_keys: PinnedBuffer<f32>,
    /// Positions whose rows wait in `taken`.
    pending: Cell<Option<(usize, usize)>>,
    chunks: DeviceBuffer<u32>,
    max_chunks: usize,
    key_dim: usize,
    stats: TierStats,
}

fn store_error(e: std::io::Error) -> Error {
    Error::Shape(format!("key-value store: {e}"))
}

impl TieredKv {
    pub fn new(
        gpu: &Gpu,
        attention: &AttentionShape,
        index: &IndexShape,
        capacity: usize,
        rows: usize,
        tiers: &KvTiers,
    ) -> kinetic_cuda::Result<TieredKv> {
        let ratio = index.ratio;
        let slots = tiers
            .device_blocks
            .max(index.top + rows.div_ceil(ratio) + 1);
        let paged = PagedKv::new(&gpu.ctx, attention, capacity, ratio, slots, STAGED, rows)?;
        let kv_dim = paged.kv_dim();
        let record = 4 * ratio * kv_dim + 4 * ratio * index.dim;
        let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let file = |kind: &str| {
            tiers
                .dir
                .join(format!("kinetic-kv-{}-{id}.{kind}", std::process::id()))
        };
        let lossy = tiers.rounding.map(|r| {
            let heads = attention.n_head_kv;
            let tiles = LossyTiles::new(
                r,
                TILE,
                kv_dim / heads,
                heads,
                tiers.host_bytes,
                file("rounded"),
            );
            RefCell::new(tiles)
        });
        let words = index.words(capacity).max(1);
        let parts = rows.div_ceil(PAGED_QUERIES).max(2);
        let max_chunks = kept_chunks(index.top, ratio);
        let pinned16 = |len| PinnedBuffer::<u16>::new(&gpu.ctx, len);
        Ok(TieredKv {
            cache: BlockCache::new(slots),
            store: RefCell::new(BlockStore::new(record, tiers.host_bytes, file("blocks"))),
            lossy,
            union: DeviceBuffer::new(&gpu.ctx, parts * words)?,
            union_host: PinnedBuffer::new(&gpu.ctx, parts * words)?,
            moves: PinnedBuffer::new(&gpu.ctx, 3 * STAGED.max(slots))?,
            staged_k: pinned16(STAGED * ratio * kv_dim)?,
            staged_v: pinned16(STAGED * ratio * kv_dim)?,
            taken_k: pinned16(rows * kv_dim)?,
            taken_v: pinned16(rows * kv_dim)?,
            taken_keys: PinnedBuffer::new(&gpu.ctx, rows * index.dim)?,
            pending: Cell::new(None),
            chunks: DeviceBuffer::new(&gpu.ctx, rows * (max_chunks + 1))?,
            max_chunks,
            key_dim: index.dim,
            stats: TierStats::default(),
            paged,
        })
    }

    pub fn size_bytes(&self) -> usize {
        self.paged.size_bytes() + 4 * (self.union.len() + self.chunks.len())
    }

    pub fn stats(&self) -> TierStats {
        let mut store = self.store.borrow().stats();
        let mut rounded = 0;
        if let Some(l) = &self.lossy {
            let l = l.borrow();
            let s = l.stats();
            store.hits += s.hits;
            store.reads += s.reads;
            store.writes += s.writes;
            rounded = l.positions();
        }
        TierStats {
            store,
            rounded,
            ..self.stats
        }
    }

    /// Positions held rounded.
    fn rounded(&self) -> usize {
        self.lossy.as_ref().map_or(0, |l| l.borrow().positions())
    }

    pub fn reset_stats(&mut self) {
        self.stats = TierStats::default();
    }

    fn ratio(&self) -> usize {
        self.paged.ratio()
    }

    fn kv_bytes(&self) -> usize {
        2 * self.ratio() * self.paged.kv_dim()
    }

    /// Splits a batch of `n` tokens from `pos`, whose masks are the first
    /// `n` of `keep`, `words` words each, into runs of queries whose kept
    /// blocks and the batch's own fit the device cache together, each with
    /// those blocks. Runs fill the large-batch kernels' tiles while their
    /// blocks fit and split them where they do not. Waits for the work
    /// queued so far.
    pub fn plan(
        &mut self,
        gpu: &Gpu,
        keep: &DeviceBuffer<u32>,
        words: usize,
        pos: usize,
        n: usize,
    ) -> kinetic_cuda::Result<Vec<(Range<usize>, Vec<usize>)>> {
        let ratio = self.ratio();
        let (first, last) = (pos / ratio, (pos + n - 1) / ratio);
        let before = first.div_ceil(32);
        let parts: Vec<Range<usize>> = (0..n)
            .step_by(PAGED_QUERIES)
            .map(|t| t..(t + PAGED_QUERIES).min(n))
            .collect();
        let masks = Masks {
            keep,
            words,
            before,
            first,
        };
        let unions = self.unions(gpu, &masks, &parts)?;
        self.settle()?;
        let room = self.cache.slots() - (last - first + 1);
        let mut pieces = Vec::new();
        for (part, bits) in parts.into_iter().zip(unions) {
            self.fit(gpu, &masks, part, bits, room, &mut pieces)?;
        }
        let mut runs: Vec<(Range<usize>, Vec<u32>)> = Vec::new();
        for (queries, bits) in pieces {
            if let Some((r, b)) = runs.last_mut() {
                let or: Vec<u32> = b.iter().zip(&bits).map(|(x, y)| x | y).collect();
                if count(&or) <= room {
                    (r.end, *b) = (queries.end, or);
                    continue;
                }
            }
            runs.push((queries, bits));
        }
        Ok(runs
            .into_iter()
            .map(|(queries, bits)| {
                let mut blocks: Vec<usize> = (0..first)
                    .filter(|&b| bits[b / 32] >> (b % 32) & 1 == 1)
                    .collect();
                blocks.extend(first..=last);
                (queries, blocks)
            })
            .collect())
    }

    /// The blocks before the batch's own that any query of each of
    /// `parts` keeps, as masks of `masks.before` words.
    fn unions(
        &mut self,
        gpu: &Gpu,
        masks: &Masks,
        parts: &[Range<usize>],
    ) -> kinetic_cuda::Result<Vec<Vec<u32>>> {
        let (words, before) = (masks.words, masks.before);
        if before > 0 {
            for (i, part) in parts.iter().enumerate() {
                gpu.kernels.index_union(
                    masks.keep,
                    words,
                    part.clone(),
                    &mut self.union,
                    i * words,
                    &gpu.stream,
                )?;
                // SAFETY: read below only after the stream has synchronized.
                unsafe {
                    self.union_host.download(
                        i * before,
                        &self.union,
                        i * words..i * words + before,
                        &gpu.stream,
                    )?
                };
            }
        }
        gpu.stream.synchronize()?;
        let host = self.union_host.as_slice();
        let tail = match masks.first % 32 {
            0 => u32::MAX,
            bits => (1 << bits) - 1,
        };
        Ok((0..parts.len())
            .map(|i| {
                let mut bits = host[i * before..(i + 1) * before].to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= tail;
                }
                bits
            })
            .collect())
    }

    /// Adds `queries`, which keep `bits`, to `pieces`, halved until the
    /// blocks of each piece take at most `room` of the device cache.
    fn fit(
        &mut self,
        gpu: &Gpu,
        masks: &Masks,
        queries: Range<usize>,
        bits: Vec<u32>,
        room: usize,
        pieces: &mut Vec<(Range<usize>, Vec<u32>)>,
    ) -> kinetic_cuda::Result<()> {
        let kept = count(&bits);
        if kept <= room {
            pieces.push((queries, bits));
            return Ok(());
        }
        if queries.len() == 1 {
            return Err(Error::Shape(format!(
                "a query keeps {kept} blocks, more than the {room} the device cache has room for"
            )));
        }
        let mid = queries.start + queries.len() / 2;
        let halves = [queries.start..mid, mid..queries.end];
        let [low, high] =
            <[Vec<u32>; 2]>::try_from(self.unions(gpu, masks, &halves)?).expect("two halves");
        let [a, b] = halves;
        self.fit(gpu, masks, a, low, room, pieces)?;
        self.fit(gpu, masks, b, high, room, pieces)
    }

    /// Brings `blocks` into the device cache, those holding positions
    /// before `pos` with their keys and values, ahead of attention.
    pub fn bring(&mut self, gpu: &Gpu, blocks: &[usize], pos: usize) -> kinetic_cuda::Result<()> {
        gpu.stream.synchronize()?;
        let ratio = self.ratio();
        let plan = self.cache.request(blocks).map_err(|full| {
            Error::Shape(format!(
                "attention keeps {} blocks, more than the {} of its device cache",
                full.asked, full.slots
            ))
        })?;
        self.stats.asked += blocks.len() as u64;
        self.stats.device_hits += (blocks.len() - plan.misses.len()) as u64;
        let (block, kv_bytes) = (ratio * self.paged.kv_dim(), self.kv_bytes());
        let rounded = self.rounded();
        let (mut count, mut staged) = (0, 0);
        let mut decode = Vec::with_capacity(STAGED);
        let start = std::time::Instant::now();
        for (i, miss) in plan.misses.iter().enumerate() {
            let first = miss.block * ratio;
            let from = if first < pos {
                if first < rounded {
                    decode.push(Some(first));
                } else {
                    decode.push(None);
                    let k = &mut self.staged_k.as_mut_slice()[staged * block..][..block];
                    let v = &mut self.staged_v.as_mut_slice()[staged * block..][..block];
                    let store = self.store.get_mut();
                    let slot = store.fetch(&[miss.block]).map_err(store_error)?[0];
                    let record = store.slot(slot);
                    widen(&record[..kv_bytes], k);
                    widen(&record[kv_bytes..2 * kv_bytes], v);
                }
                staged += 1;
                self.stats.copied += 1;
                staged as u32 - 1
            } else {
                NOT_STAGED
            };
            let at = 3 * count;
            self.moves.as_mut_slice()[at..at + 3].copy_from_slice(&[
                miss.block as u32,
                miss.slot as u32,
                from,
            ]);
            count += 1;
            let done = i + 1 == plan.misses.len();
            if staged == STAGED || 3 * count == self.moves.len() || done {
                if decode.iter().any(Option::is_some) {
                    let lossy = self.lossy.as_ref().expect("rounded rows");
                    lossy
                        .borrow_mut()
                        .decode(
                            &decode,
                            ratio,
                            &mut self.staged_k.as_mut_slice()[..staged * block],
                            &mut self.staged_v.as_mut_slice()[..staged * block],
                        )
                        .map_err(store_error)?;
                }
                // SAFETY: the host buffers are rewritten only after the
                // stream synchronizes, below or in the next `bring`.
                unsafe {
                    let moves = Moves {
                        moves: &self.moves,
                        count,
                        k: &self.staged_k,
                        v: &self.staged_v,
                        staged,
                    };
                    self.paged.place(&gpu.kernels, moves, &gpu.stream)?;
                }
                if !done {
                    gpu.stream.synchronize()?;
                }
                (count, staged) = (0, 0);
                decode.clear();
            }
        }
        self.stats.staging_seconds += start.elapsed().as_secs_f64();
        Ok(())
    }

    /// The cache attention runs over and how `queries` of the batch read
    /// it.
    pub fn paged(&mut self, queries: Range<usize>) -> (&mut KvCache, Paged<'_>) {
        let (cache, table) = self.paged.parts();
        let paged = Paged {
            table,
            chunks: &mut self.chunks,
            max_chunks: self.max_chunks,
            queries,
        };
        (cache, paged)
    }

    /// Queues taking out the rows of positions `pos..pos + n` just stored,
    /// and their index keys from `keys`, for the store.
    pub fn take(
        &mut self,
        gpu: &Gpu,
        keys: &IndexKeys,
        pos: usize,
        n: usize,
    ) -> kinetic_cuda::Result<()> {
        // SAFETY: the rows are read in `settle`, after the stream has
        // synchronized.
        unsafe {
            self.paged.take(
                &gpu.kernels,
                pos,
                n,
                &mut self.taken_k,
                &mut self.taken_v,
                &gpu.stream,
            )?;
            keys.take(pos, n, &mut self.taken_keys, &gpu.stream)?;
        }
        self.pending.set(Some((pos, n)));
        Ok(())
    }

    /// Moves the rows taken out last into the store; the stream must have
    /// passed their copies.
    pub fn settle(&self) -> kinetic_cuda::Result<()> {
        let Some((pos, n)) = self.pending.take() else {
            return Ok(());
        };
        let (ratio, kv_dim, dim) = (self.ratio(), self.paged.kv_dim(), self.key_dim);
        let kv_bytes = self.kv_bytes();
        let mut store = self.store.borrow_mut();
        for t in 0..n {
            let (b, r) = ((pos + t) / ratio, (pos + t) % ratio);
            let slot = store.fetch(&[b]).map_err(store_error)?[0];
            let k = &self.taken_k.as_slice()[t * kv_dim..][..kv_dim];
            let v = &self.taken_v.as_slice()[t * kv_dim..][..kv_dim];
            let key = &self.taken_keys.as_slice()[t * dim..][..dim];
            let record = store.slot_mut(slot);
            narrow_bits(k, &mut record[r * 2 * kv_dim..][..2 * kv_dim]);
            narrow_bits(v, &mut record[kv_bytes + r * 2 * kv_dim..][..2 * kv_dim]);
            let keys = &mut record[2 * kv_bytes + r * 4 * dim..][..4 * dim];
            for (out, x) in keys.chunks_exact_mut(4).zip(key) {
                out.copy_from_slice(&x.to_le_bytes());
            }
        }
        drop(store);
        self.round(pos + n)
    }

    /// Rounds every tile that ends before the latest positions of a
    /// sequence of `len`, and drops its exact records.
    fn round(&self, len: usize) -> kinetic_cuda::Result<()> {
        let Some(lossy) = &self.lossy else {
            return Ok(());
        };
        let mut lossy = lossy.borrow_mut();
        let mut store = self.store.borrow_mut();
        let (ratio, kv_dim, kv_bytes) = (self.ratio(), self.paged.kv_dim(), self.kv_bytes());
        let rows = ratio * kv_dim;
        let tiles = len.saturating_sub(KEEP_EXACT) / TILE;
        while lossy.positions() / TILE < tiles {
            let ready = (tiles - lossy.positions() / TILE).min(ROUNDED_AT_ONCE);
            let blocks = lossy.positions() / ratio..(lossy.positions() + ready * TILE) / ratio;
            let (mut k, mut v) = (vec![0; blocks.len() * rows], vec![0; blocks.len() * rows]);
            for (i, b) in blocks.clone().enumerate() {
                let slot = store.fetch(&[b]).map_err(store_error)?[0];
                let record = store.slot(slot);
                widen(&record[..kv_bytes], &mut k[i * rows..][..rows]);
                widen(&record[kv_bytes..2 * kv_bytes], &mut v[i * rows..][..rows]);
            }
            lossy.push(&k, &v).map_err(store_error)?;
            blocks.for_each(|b| store.discard(b));
        }
        Ok(())
    }

    /// The keys, values and index keys of positions `0..len` as f32, in
    /// the CPU's layout.
    pub fn save(&self, len: usize) -> kinetic_cuda::Result<[Vec<f32>; 3]> {
        self.settle()?;
        if self.rounded() > 0 {
            return Err(Error::Shape(
                "rounded keys and values have no exact copy".into(),
            ));
        }
        let mut store = self.store.borrow_mut();
        let (ratio, kv_dim, dim) = (self.ratio(), self.paged.kv_dim(), self.key_dim);
        let kv_bytes = self.kv_bytes();
        let (mut k, mut v, mut keys) = (
            Vec::with_capacity(len * kv_dim),
            Vec::with_capacity(len * kv_dim),
            Vec::with_capacity(len * dim),
        );
        for b in 0..len.div_ceil(ratio) {
            let slot = store.fetch(&[b]).map_err(store_error)?[0];
            let record = store.slot(slot);
            let rows = (len - b * ratio).min(ratio);
            let half_rows = |bytes: &[u8]| {
                bytes[..rows * 2 * kv_dim]
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect::<Vec<_>>()
            };
            k.extend(half_rows(&record[..kv_bytes]));
            v.extend(half_rows(&record[kv_bytes..2 * kv_bytes]));
            keys.extend(
                record[2 * kv_bytes..][..rows * 4 * dim]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            );
        }
        Ok([k, v, keys])
    }

    /// Fills the store from buffers in the layout of [`TieredKv::save`],
    /// for a fresh state; the device cache starts empty.
    pub fn load(
        &mut self,
        len: usize,
        k: &[f32],
        v: &[f32],
        keys: &[f32],
    ) -> kinetic_cuda::Result<()> {
        let (ratio, kv_dim, dim) = (self.ratio(), self.paged.kv_dim(), self.key_dim);
        let kv_bytes = self.kv_bytes();
        self.cache.forget_from(0);
        self.pending.set(None);
        if let Some(l) = &self.lossy {
            l.borrow_mut().forget_from(0);
        }
        let store = self.store.get_mut();
        for p in 0..len {
            let (b, r) = (p / ratio, p % ratio);
            let slot = store.fetch(&[b]).map_err(store_error)?[0];
            let record = store.slot_mut(slot);
            for (src, at) in [(k, r * 2 * kv_dim), (v, kv_bytes + r * 2 * kv_dim)] {
                let row = &src[p * kv_dim..][..kv_dim];
                for (out, x) in record[at..][..2 * kv_dim].chunks_exact_mut(2).zip(row) {
                    out.copy_from_slice(&f16::from_f32(*x).to_le_bytes());
                }
            }
            let key = &keys[p * dim..][..dim];
            let at = 2 * kv_bytes + r * 4 * dim;
            for (out, x) in record[at..][..4 * dim].chunks_exact_mut(4).zip(key) {
                out.copy_from_slice(&x.to_le_bytes());
            }
        }
        Ok(())
    }

    /// The index keys of positions `from..to`, all in the store.
    pub fn keys(&self, from: usize, to: usize) -> kinetic_cuda::Result<Vec<f32>> {
        self.settle()?;
        if from < self.rounded() {
            return Err(Error::Shape(
                "cutting back into rounded keys and values is not supported".into(),
            ));
        }
        let mut store = self.store.borrow_mut();
        let (ratio, dim) = (self.ratio(), self.key_dim);
        let at = 2 * self.kv_bytes();
        let mut out = Vec::with_capacity((to - from) * dim);
        for p in from..to {
            let slot = store.fetch(&[p / ratio]).map_err(store_error)?[0];
            let record = store.slot(slot);
            out.extend(
                record[at + p % ratio * 4 * dim..][..4 * dim]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            );
        }
        Ok(out)
    }
}

/// The masks of a batch: `words` words per token in `keep`, of which the
/// first `before` cover the `first` blocks before the batch's own.
struct Masks<'a> {
    keep: &'a DeviceBuffer<u32>,
    words: usize,
    before: usize,
    first: usize,
}

/// Blocks set in a mask.
fn count(bits: &[u32]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

/// f16 values stored as little-endian bytes, as bits.
fn widen(bytes: &[u8], out: &mut [u16]) {
    for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *o = u16::from_le_bytes([c[0], c[1]]);
    }
}

/// f16 bits as little-endian bytes.
fn narrow_bits(bits: &[u16], out: &mut [u8]) {
    for (o, b) in out.chunks_exact_mut(2).zip(bits) {
        o.copy_from_slice(&b.to_le_bytes());
    }
}

/// Bytes of host memory the tiers of all layers take at most, of what is
/// available: the rest is the model's and the system's.
const HOST_SHARE: u64 = 4;
/// Bytes of device memory the block caches of all layers take, of the
/// device's total.
const DEVICE_SHARE: usize = 16;
/// Device memory past which keys and values leave the device, of the total.
const OFFLOAD_SHARE: usize = 4;

/// The tiers `placement` asks for, or, when it leaves the choice, tiers
/// when the keys and values of `context` positions of `model`'s attention
/// that selects blocks would take more than its share of `device` bytes.
pub(super) fn choose(
    model: &crate::Model,
    context: usize,
    device: usize,
    placement: &super::Placement,
) -> Option<KvTiers> {
    let layers: Vec<&crate::blocks::SparseAttention> = model
        .layers
        .iter()
        .filter_map(|l| match &l.mixer {
            crate::blocks::Mixer::Sparse(s) => Some(&**s),
            _ => None,
        })
        .collect();
    let first = layers.first()?;
    let row = |s: &crate::blocks::SparseAttention| {
        4 * s.attention.n_head_kv * s.attention.head_dim + 4 * s.head_dim
    };
    let full: usize = layers.iter().map(|s| row(s) * context).sum();
    let on = placement
        .kv_offload
        .unwrap_or(full > device / OFFLOAD_SHARE);
    if !on {
        return None;
    }
    if let Some(t) = &placement.kv_tiers {
        return Some(t.clone());
    }
    let block = first.ratio * row(first);
    let host = crate::memory::available().unwrap_or(4 << 30) / HOST_SHARE;
    Some(KvTiers {
        device_blocks: device / DEVICE_SHARE / layers.len() / block,
        host_bytes: (host / layers.len() as u64) as usize,
        dir: placement.kv_dir.clone().unwrap_or_else(std::env::temp_dir),
        rounding: placement.kv_rounding,
    })
}
