//! The transit slots as a ring that large batches stream experts through.
//!
//! A large batch uses most experts of every layer, more than the transit
//! slots hold. Its experts take ring positions in turn, [`ROUND`] slots at
//! a time: the copy stream fills a round once the products reading its
//! previous experts have passed, and the products of a round wait only for
//! its own copies, so copies and products overlap. The experts the next
//! layer's router predicts are copied while the host waits for that layer's
//! routing; a position whose expert turns out unused stays empty.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::time::Instant;

use kinetic_cpu::pool;
use kinetic_cuda::{Event, Stream};

use super::form::stage;
use super::offload::{Offload, DEMAND_STAGING, TRANSIT_SLOTS};
use super::place::COPY_FROM;
use super::Gpu;

/// Transit slots per round.
pub(super) const ROUND: usize = 32;
const ROUNDS: usize = TRANSIT_SLOTS / ROUND;

/// Fewest tokens per batch for which a layer streams its experts through
/// the ring: prompt batches, past the widest batch that verifies drafts.
pub(super) const STREAM_FROM: usize = 256;

pub(super) struct Ring {
    /// Ring position of the next expert, counted since the first.
    next: usize,
    /// Position of the current layer's first expert, at a round's start.
    base: usize,
    /// Experts to copy: layer, expert and position, in position order.
    queue: VecDeque<(usize, usize, usize)>,
    /// The latest round the copy stream waited for.
    open: Option<usize>,
    side: usize,
    /// Per round of slots, recorded on the main stream after the products
    /// that read it and on the copy stream after the copies into it.
    read: Vec<Event>,
    filled: Vec<Event>,
    /// Products outside the ring read transit slots, so its next layer
    /// waits for everything queued before it.
    dirty: bool,
    /// The layer copied ahead and, per expert, its position in that layer.
    ahead_layer: Option<usize>,
    ahead: Vec<Option<u32>>,
    /// Positions of the current layer whose experts the cache takes into
    /// these slots once their products are queued.
    keep: Vec<(usize, u32)>,
}

impl Ring {
    pub fn new(gpu: &Gpu, n_experts: usize) -> kinetic_cuda::Result<Ring> {
        let events = || {
            (0..ROUNDS)
                .map(|_| Event::new(&gpu.ctx))
                .collect::<kinetic_cuda::Result<Vec<_>>>()
        };
        Ok(Ring {
            next: 0,
            base: 0,
            queue: VecDeque::new(),
            open: None,
            side: 0,
            read: events()?,
            filled: events()?,
            dirty: false,
            ahead_layer: None,
            ahead: vec![None; n_experts],
            keep: Vec::new(),
        })
    }

    /// The current layer's first position.
    pub fn base(&self) -> usize {
        self.base
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Starts a layer at the next round.
    fn start_layer(&mut self, main: &Stream) -> kinetic_cuda::Result<()> {
        if self.dirty {
            for e in &self.read {
                e.record(main)?;
            }
            self.dirty = false;
        }
        self.base = self.next.next_multiple_of(ROUND);
        self.next = self.base;
        self.queue.clear();
        self.keep.clear();
        self.ahead_layer = None;
        self.ahead.fill(None);
        Ok(())
    }

    /// Queues expert `e` of layer `l` for a copy and returns its position
    /// in the layer.
    pub fn push(&mut self, l: usize, e: usize) -> u32 {
        self.queue.push_back((l, e, self.next));
        self.next += 1;
        (self.next - 1 - self.base) as u32
    }

    /// Has the cache take the expert at position `at` of the current layer
    /// into `slot`.
    pub fn keep(&mut self, at: u32, slot: u32) {
        self.keep.push((at as usize, slot));
    }

    /// The position of expert `e` of layer `l` if it was copied ahead.
    pub fn ahead(&self, l: usize, e: usize) -> Option<u32> {
        self.ahead_layer.filter(|&a| a == l).and(self.ahead[e])
    }

    /// Whether copies ahead are queued or were made for a layer to come.
    fn is_ahead(&self) -> bool {
        self.ahead_layer.is_some() || !self.queue.is_empty()
    }

    /// The half of the demand staging to fill next; the other is used after.
    pub fn flip(&mut self) -> usize {
        self.side ^= 1;
        self.side ^ 1
    }

    /// Forgets the copies ahead of the streamed batch before, which a batch
    /// that does not stream would otherwise find for its own layers.
    pub fn forget(&mut self) {
        self.queue.clear();
        self.keep.clear();
        self.ahead_layer = None;
        self.ahead.fill(None);
        self.open = None;
    }
}

impl Offload<'_> {
    /// Leaves the ring before a batch that does not stream: drops what the
    /// streamed batch before copied or queued ahead, and has the main stream
    /// wait for copies into transit slots still under way, which the batch
    /// may load other experts into.
    pub(super) fn leave_ring(&mut self, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        if !self.ring.is_ahead() {
            return Ok(());
        }
        self.ring.forget();
        self.copied.record(&self.copies)?;
        gpu.stream.wait(&self.copied)
    }

    /// Starts layer `l` in the ring, whose experts run `tokens_of` tokens
    /// each: of the copies ahead not staged yet, drops those of experts
    /// with too few tokens to copy.
    pub(super) fn ring_layer(
        &mut self,
        l: usize,
        tokens_of: &[usize],
        gpu: &Gpu,
    ) -> kinetic_cuda::Result<()> {
        let ring = &mut self.ring;
        ring.keep.clear();
        if ring.ahead_layer != Some(l) {
            return ring.start_layer(&gpu.stream);
        }
        ring.queue.retain(|&(_, e, _)| {
            let keep = tokens_of[e] >= COPY_FROM;
            if !keep {
                ring.ahead[e] = None;
            }
            keep
        });
        let copied = ring.ahead.iter().flatten().count();
        self.stats.prefetched += copied as u64;
        self.stats.prefetched_bytes += (copied * self.layouts[l].bytes()) as u64;
        Ok(())
    }

    /// Starts layer `l` in the ring with copies of its experts that the
    /// tokens of `counts`, as predicted, would run on the device, most
    /// tokens first; the host stages them while it waits for the device.
    /// Every expert the counts use and the cache lacks is meanwhile read
    /// from disk, if the system has not kept it in memory.
    pub(super) fn copy_ahead(
        &mut self,
        l: usize,
        counts: &[usize],
        gpu: &Gpu,
    ) -> kinetic_cuda::Result<()> {
        self.ring.start_layer(&gpu.stream)?;
        self.ring.ahead_layer = Some(l);
        let moe = &self.moes[l];
        let cold = |e: &usize| counts[*e] > 0 && self.cache.slot(l, *e).is_none();
        let pages: Vec<&[u8]> = (0..counts.len())
            .filter(cold)
            .flat_map(|e| [&moe.gate, &moe.up, &moe.down].map(|m| m.expert(e).data))
            .collect();
        kinetic_gguf::will_need(&pages);
        let bytes = self.layouts[l].bytes();
        let mut experts: Vec<usize> = (0..counts.len())
            .filter(|&e| {
                counts[e] >= COPY_FROM
                    && self.cache.slot(l, e).is_none()
                    && self.costs.host(bytes, counts[e]) >= self.costs.copy(bytes)
            })
            .collect();
        experts.sort_by_key(|&e| Reverse(counts[e]));
        experts.truncate(TRANSIT_SLOTS);
        for &e in &experts {
            let at = self.ring.push(l, e);
            self.ring.ahead[e] = Some(at);
        }
        self.stats.predicted += experts.len() as u64;
        self.predicted = experts.into_iter().map(|e| e as u32).collect();
        Ok(())
    }

    /// Stages and copies the queued experts of the current layer's rounds
    /// up to `round`, and has the main stream wait for those copies.
    pub(super) fn fill_round(&mut self, round: usize, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        let end = self.ring.base + (round + 1) * ROUND;
        let start = Instant::now();
        while self.ring.queue.front().is_some_and(|q| q.2 < end) {
            self.stage_ring(end)?;
        }
        self.stats.load_seconds += start.elapsed().as_secs_f64();
        let at = (self.ring.base / ROUND + round) % ROUNDS;
        gpu.stream.wait(&self.ring.filled[at])
    }

    /// Records that the products of layer `l`'s `round` are queued, after
    /// copying the round's experts the cache keeps into their slots.
    pub(super) fn read_round(
        &mut self,
        l: usize,
        round: usize,
        gpu: &Gpu,
    ) -> kinetic_cuda::Result<()> {
        let (region, len) = (self.staging.region, self.layouts[l].bytes());
        let pool = self.cache.pool_of(l);
        let slot_bytes = self.plan.pools[pool].slot_bytes;
        let rounds = round * ROUND..(round + 1) * ROUND;
        for &(at, slot) in self.ring.keep.iter().filter(|k| rounds.contains(&k.0)) {
            let from = (self.ring.base + at) % TRANSIT_SLOTS * region;
            self.arenas[pool].copy_from_device(
                slot as usize * slot_bytes,
                &self.transit,
                from..from + len,
                &gpu.stream,
            )?;
        }
        let at = (self.ring.base / ROUND + round) % ROUNDS;
        self.ring.read[at].record(&gpu.stream)
    }

    /// Stages the next queued experts before position `end`, at most half
    /// the staging, and queues their copies; false when none is queued.
    pub(super) fn stage_ring(&mut self, end: usize) -> kinetic_cuda::Result<bool> {
        let half = DEMAND_STAGING / 2;
        let count = self
            .ring
            .queue
            .iter()
            .take(half)
            .take_while(|q| q.2 < end)
            .count();
        if count == 0 {
            return Ok(false);
        }
        let batch: Vec<(usize, usize, usize)> = self.ring.queue.drain(..count).collect();
        let (region, side) = (self.staging.region, self.ring.flip());
        self.staged[side].synchronize()?;
        let moes = &self.moes;
        let staging = &mut self.staging.demand.as_mut_slice()[side * half * region..];
        pool::for_each_chunk(&mut staging[..count * region], region, |i, dst| {
            let (l, e, _) = batch[i];
            stage(&moes[l], e, dst);
        });
        for (i, &(l, _, at)) in batch.iter().enumerate() {
            let round = at / ROUND;
            if self.ring.open != Some(round) {
                if let Some(open) = self.ring.open {
                    self.ring.filled[open % ROUNDS].record(&self.copies)?;
                }
                self.copies.wait(&self.ring.read[round % ROUNDS])?;
                self.ring.open = Some(round);
            }
            let from = (side * half + i) * region;
            let len = self.layouts[l].bytes();
            // SAFETY: this half of the staging is rewritten only after its
            // event, recorded below, and the slot is read only by products
            // that wait for the round's event, recorded after this copy.
            unsafe {
                self.staging.demand.upload(
                    from..from + len,
                    &mut self.transit,
                    (at % TRANSIT_SLOTS) * region,
                    &self.copies,
                )?
            };
        }
        if let Some(open) = self.ring.open {
            self.ring.filled[open % ROUNDS].record(&self.copies)?;
        }
        self.staged[side].record(&self.copies)?;
        Ok(true)
    }
}
