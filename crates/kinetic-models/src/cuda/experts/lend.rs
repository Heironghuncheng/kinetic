//! Whole layers on the device for a long prompt run in tiles.
//!
//! A tile of thousands of tokens picks every expert of every layer, so
//! while it runs, the memory of the expert cache and the transit slots
//! holds two whole layers instead: the layer the tile's batches run
//! through, and the next one, copied over meanwhile. Every expert then
//! runs on the device and is copied once per tile. Afterwards the cache
//! comes back, filled with the experts used most.

use std::collections::VecDeque;

use kinetic_cpu::pool;
use kinetic_cuda::{DeviceBuffer, Event, ExpertArena};

use super::cache::ExpertCache;
use super::form::stage;
use super::offload::{Offload, DEMAND_STAGING, TRANSIT_SLOTS};
use super::place::Place;
use super::Gpu;
use crate::blocks::Pick;

/// Two buffers of a whole layer's experts each, slot `e` holding expert `e`.
pub(in crate::cuda) struct Lent {
    layers: [DeviceBuffer<u8>; 2],
    /// The layer each buffer holds or is being filled with.
    holds: [Option<usize>; 2],
    /// Recorded on the copy stream after a buffer's copies, and on the main
    /// stream after the products that read it.
    filled: [Event; 2],
    read: [Event; 2],
    /// Whether the copy stream waited for a buffer's readers before its
    /// first copy into it.
    cleared: [bool; 2],
    /// The buffer of the layer the tile runs through.
    running: Option<usize>,
    /// Experts to stage: buffer, layer and expert.
    queue: VecDeque<(usize, usize, usize)>,
}

impl Lent {
    fn buffer_of(&self, layer: usize) -> Option<usize> {
        self.holds.iter().position(|&h| h == Some(layer))
    }
}

impl Offload<'_> {
    /// Gives the memory of the cache and the transit slots to two whole
    /// layers; false, with the cache as it was, when they do not fit.
    pub fn lend(&mut self, gpu: &Gpu) -> kinetic_cuda::Result<bool> {
        if self.lent.is_some() {
            return Ok(true);
        }
        gpu.stream.synchronize()?;
        self.copies.synchronize()?;
        let bytes = self.n_experts() * self.staging.region;
        let ctx = &gpu.ctx;
        self.arenas = (0..self.arenas.len())
            .map(|_| DeviceBuffer::new(ctx, 1))
            .collect::<kinetic_cuda::Result<_>>()?;
        self.transit = DeviceBuffer::new(ctx, 1)?;
        let first = DeviceBuffer::new(ctx, bytes);
        let second = first.is_ok().then(|| DeviceBuffer::new(ctx, bytes));
        let layers = match (first, second) {
            (Ok(a), Some(Ok(b))) => Some([a, b]),
            _ => None,
        };
        let Some(layers) = layers else {
            self.restore(gpu)?;
            return Ok(false);
        };
        self.forget_cache();
        self.lent = Some(Lent {
            layers,
            holds: [None; 2],
            filled: [Event::new(ctx)?, Event::new(ctx)?],
            read: [Event::new(ctx)?, Event::new(ctx)?],
            cleared: [true; 2],
            running: None,
            queue: VecDeque::new(),
        });
        Ok(true)
    }

    /// Takes the two layers' memory back for the cache and the transit
    /// slots, and fills the cache with the experts used most.
    pub fn give_back(&mut self, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        if self.lent.is_none() {
            return Ok(());
        }
        gpu.stream.synchronize()?;
        self.copies.synchronize()?;
        self.lent = None;
        self.restore(gpu)?;
        self.refill(gpu)
    }

    fn restore(&mut self, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        let ctx = &gpu.ctx;
        self.arenas = self
            .plan
            .pools
            .iter()
            .map(|p| DeviceBuffer::new(ctx, (p.slots * p.slot_bytes).max(1)))
            .collect::<kinetic_cuda::Result<_>>()?;
        self.transit = DeviceBuffer::new(ctx, TRANSIT_SLOTS * self.staging.region)?;
        self.forget_cache();
        Ok(())
    }

    /// Empties the cache, whose slots no longer hold their experts.
    fn forget_cache(&mut self) {
        let slots: Vec<usize> = self.plan.pools.iter().map(|p| p.slots).collect();
        let pool_of = (0..self.moes.len())
            .map(|l| self.cache.pool_of(l))
            .collect();
        self.cache = ExpertCache::new(&slots, pool_of, self.n_experts());
        self.admissions.clear();
        self.in_flight = 0;
        self.ring.forget();
    }

    /// Copies into the cache the experts used most, as many as it holds.
    fn refill(&mut self, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        let n_exp = self.n_experts();
        let mut order: Vec<(usize, usize)> = (0..self.moes.len())
            .flat_map(|l| (0..n_exp).map(move |e| (l, e)))
            .filter(|&(l, e)| self.usage[l * n_exp + e] > 0)
            .collect();
        order.sort_by_key(|&(l, e)| std::cmp::Reverse(self.usage[l * n_exp + e]));
        let mut loads: Vec<Vec<(usize, Place)>> = vec![Vec::new(); self.moes.len()];
        for (l, e) in order {
            let usage = &self.usage;
            let uses = |layer: usize, x: usize| usage[layer * n_exp + x];
            if let Some(slot) = self.cache.admit(l, e, uses, uses(l, e), false) {
                loads[l].push((e, Place::Device(slot)));
            }
        }
        for (l, loads) in loads.iter().enumerate() {
            self.load(l, loads, gpu)?;
        }
        gpu.stream.synchronize()
    }

    /// The buffer of `layer` while layers are lent.
    pub(super) fn lent_arena(&self, layer: usize) -> Option<ExpertArena<'_>> {
        let lent = self.lent.as_ref()?;
        let b = lent
            .buffer_of(layer)
            .expect("the layer running is lent a buffer");
        Some(ExpertArena {
            data: &lent.layers[b],
            slot_bytes: self.staging.region,
        })
    }

    /// Has `layer` whole on the device before the main stream's next work:
    /// queues its copies if they are not yet, and stages what is left.
    pub fn lend_layer(&mut self, layer: usize, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        let held = self.lent.as_ref().and_then(|l| l.buffer_of(layer));
        let b = match held {
            Some(b) => b,
            None => self.queue_layer(layer),
        };
        while self.stage_lent(Some(layer), DEMAND_STAGING / 2)? {}
        let lent = self.lent.as_mut().expect("layers are lent");
        lent.running = Some(b);
        gpu.stream.wait(&lent.filled[b])
    }

    /// Queues copies of `layer` into the buffer not running, staged while
    /// the host waits for the device.
    pub fn lend_next(&mut self, layer: usize) {
        let held = self.lent.as_ref().and_then(|l| l.buffer_of(layer));
        if held.is_none() {
            self.queue_layer(layer);
        }
    }

    /// Records that the products reading `layer` are queued.
    pub fn done_with(&mut self, layer: usize, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        let lent = self.lent.as_mut().expect("layers are lent");
        let b = lent.buffer_of(layer).expect("the layer has a buffer");
        lent.read[b].record(&gpu.stream)
    }

    /// Queues every expert of `layer` for the buffer not running and
    /// returns the buffer.
    fn queue_layer(&mut self, layer: usize) -> usize {
        let n_exp = self.n_experts();
        let lent = self.lent.as_mut().expect("layers are lent");
        let b = lent.running.map_or(0, |r| 1 - r);
        lent.queue.retain(|q| q.0 != b);
        lent.holds[b] = Some(layer);
        lent.cleared[b] = false;
        lent.queue.extend((0..n_exp).map(|e| (b, layer, e)));
        b
    }

    /// Stages the next queued experts, of `layer` only if given, at most
    /// `most` and half the staging, and queues their copies; false when
    /// none is queued.
    pub(super) fn stage_lent(
        &mut self,
        layer: Option<usize>,
        most: usize,
    ) -> kinetic_cuda::Result<bool> {
        let Some(lent) = self.lent.as_mut() else {
            return Ok(false);
        };
        let half = DEMAND_STAGING / 2;
        let count = lent
            .queue
            .iter()
            .take(half.min(most))
            .take_while(|q| layer.is_none_or(|l| q.1 == l))
            .count();
        if count == 0 {
            return Ok(false);
        }
        let batch: Vec<(usize, usize, usize)> = lent.queue.drain(..count).collect();
        let (region, side) = (self.staging.region, self.ring.flip());
        self.staged[side].synchronize()?;
        let moes = &self.moes;
        let staging = &mut self.staging.demand.as_mut_slice()[side * half * region..];
        pool::for_each_chunk(&mut staging[..count * region], region, |i, dst| {
            let (_, l, e) = batch[i];
            stage(&moes[l], e, dst);
        });
        let lent = self.lent.as_mut().expect("layers are lent");
        for (i, &(b, l, e)) in batch.iter().enumerate() {
            if !lent.cleared[b] {
                self.copies.wait(&lent.read[b])?;
                lent.cleared[b] = true;
            }
            let from = (side * half + i) * region;
            let len = self.layouts[l].bytes();
            // SAFETY: this half of the staging is rewritten only after its
            // event, recorded below, and the buffer is read only by products
            // that wait for its event, recorded after this copy.
            unsafe {
                self.staging.demand.upload(
                    from..from + len,
                    &mut lent.layers[b],
                    e * region,
                    &self.copies,
                )?
            };
            lent.filled[b].record(&self.copies)?;
        }
        self.staged[side].record(&self.copies)?;
        self.stats.prefetched += count as u64;
        self.stats.prefetched_bytes += (count * self.layouts[batch[0].1].bytes()) as u64;
        Ok(true)
    }

    /// Places every expert `picks` use in its slot of layer `l`'s buffer
    /// and counts the picks.
    pub(super) fn route_lent(&mut self, l: usize, picks: &[Pick]) -> Vec<Place> {
        let n_exp = self.n_experts();
        let mut place = vec![Place::Unused; n_exp];
        for p in picks {
            place[p.expert as usize] = Place::Device(p.expert);
        }
        let used = place.iter().filter(|p| **p != Place::Unused).count();
        for (e, p) in place.iter().enumerate() {
            if *p != Place::Unused {
                self.usage[l * n_exp + e] += 1;
            }
        }
        if l == 0 {
            self.stats.tokens += (picks.len() / self.moes[0].n_used) as u64;
        }
        self.stats.picks += picks.len() as u64;
        self.stats.hits += picks.len() as u64;
        self.stats.used += used as u64;
        place
    }
}
