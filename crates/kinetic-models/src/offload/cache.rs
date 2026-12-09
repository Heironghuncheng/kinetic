//! Which experts the device holds: per slot size a pool of slots, each
//! holding one expert's matrices, refilled least-recently-used first.
//!
//! Recency counts in passes over the model, so all the experts one pass
//! used are equally recent, whichever layer used them; among those the
//! least used goes first. An expert the current pass used is never evicted
//! by it, so one long prompt cannot flush the cache in a single pass.

/// Where one layer's expert matrices sit inside a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotLayout {
    pub gate: usize,
    pub up: usize,
    pub down: usize,
    /// The expert's scales of its three products, if it has them.
    pub scales: usize,
}

impl SlotLayout {
    pub fn bytes(&self) -> usize {
        self.gate + self.up + self.down + self.scales
    }
}

/// The bookkeeping of one pool's slots.
struct Pool {
    /// The (layer, expert) each slot holds.
    holder: Vec<Option<(usize, usize)>>,
    /// The pass that last used each slot.
    last_use: Vec<u64>,
    /// Slots whose copy has been queued on the prefetch stream.
    pending: Vec<bool>,
    /// Slots the work in flight reads, which must keep their contents.
    protected: Vec<bool>,
}

pub(crate) struct ExpertCache {
    pools: Vec<Pool>,
    /// The pool of each layer.
    pool_of: Vec<usize>,
    /// The slot of each expert of each layer, if cached.
    slot_of: Vec<Vec<Option<u32>>>,
    /// The current pass, counted from one.
    pass: u64,
}

impl ExpertCache {
    /// Pools of `slots[p]` slots; layer `l` uses pool `pool_of[l]` and has
    /// `n_experts` experts.
    pub fn new(slots: &[usize], pool_of: Vec<usize>, n_experts: usize) -> ExpertCache {
        let pools = slots
            .iter()
            .map(|&n| Pool {
                holder: vec![None; n],
                last_use: vec![0; n],
                pending: vec![false; n],
                protected: vec![false; n],
            })
            .collect();
        ExpertCache {
            slot_of: vec![vec![None; n_experts]; pool_of.len()],
            pools,
            pool_of,
            pass: 1,
        }
    }

    pub fn pool_of(&self, layer: usize) -> usize {
        self.pool_of[layer]
    }

    fn pool_mut(&mut self, layer: usize) -> &mut Pool {
        &mut self.pools[self.pool_of[layer]]
    }

    /// Starts a new pass over the model.
    pub fn next_pass(&mut self) {
        self.pass += 1;
    }

    /// The slot holding expert `e` of `layer`, marked as used by this pass.
    pub fn lookup(&mut self, layer: usize, e: usize) -> Option<u32> {
        let slot = self.slot_of[layer][e]?;
        let pass = self.pass;
        self.pool_mut(layer).last_use[slot as usize] = pass;
        Some(slot)
    }

    /// The slot holding expert `e` of `layer`, without marking it used.
    pub fn slot(&self, layer: usize, e: usize) -> Option<u32> {
        self.slot_of[layer][e]
    }

    pub fn is_pending(&self, layer: usize, slot: u32) -> bool {
        self.pools[self.pool_of[layer]].pending[slot as usize]
    }

    /// Marks every pending copy as done.
    pub fn settle(&mut self) {
        self.pools.iter_mut().for_each(|p| p.pending.fill(false));
    }

    /// Marks `slot` of `layer`'s pool as awaiting a copy again.
    pub fn set_pending(&mut self, layer: usize, slot: u32) {
        self.pool_mut(layer).pending[slot as usize] = true;
    }

    /// Keeps `slot` of `layer`'s pool until [`ExpertCache::release`].
    pub fn protect(&mut self, layer: usize, slot: u32) {
        self.pool_mut(layer).protected[slot as usize] = true;
    }

    pub fn release(&mut self) {
        self.pools.iter_mut().for_each(|p| p.protected.fill(false));
    }

    /// A slot of `layer`'s pool for expert `e`: a free one, or the one used
    /// longest ago, the one whose holder has the fewest `uses` among
    /// equals, unless this pass used it. Protected slots and pending copies
    /// are never taken. The slot is given to `e`, as used by this pass,
    /// and, with `pending`, marked as awaiting a copy.
    pub fn admit(
        &mut self,
        layer: usize,
        e: usize,
        uses: impl Fn(usize, usize) -> u32,
        pending: bool,
    ) -> Option<u32> {
        let pool = &self.pools[self.pool_of[layer]];
        let rank = |s: usize| match pool.holder[s] {
            None => (0, 0, 0),
            Some((l, x)) => (1, pool.last_use[s], uses(l, x)),
        };
        let victim = (0..pool.holder.len())
            .filter(|&s| !pool.pending[s] && !pool.protected[s])
            .min_by_key(|&s| rank(s))?;
        if let Some((l, x)) = pool.holder[victim] {
            if pool.last_use[victim] >= self.pass {
                return None;
            }
            self.slot_of[l][x] = None;
        }
        let pass = self.pass;
        let pool = self.pool_mut(layer);
        pool.holder[victim] = Some((layer, e));
        pool.last_use[victim] = pass;
        pool.pending[victim] = pending;
        self.slot_of[layer][e] = Some(victim as u32);
        Some(victim as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_the_least_recently_used_then_the_least_used() {
        let mut cache = ExpertCache::new(&[3], vec![0, 0], 4);
        let uses = |l: usize, e: usize| [[5, 1, 9, 0], [0, 0, 0, 0]][l][e];
        assert_eq!(cache.admit(0, 0, uses, false), Some(0));
        assert_eq!(cache.admit(0, 1, uses, false), Some(1));
        assert_eq!(cache.admit(0, 2, uses, false), Some(2));
        // nothing this pass used is evicted
        assert_eq!(cache.admit(1, 0, uses, false), None);
        cache.next_pass();
        cache.lookup(0, 1);
        // experts 0 and 2 are older than 1; of those 0 is used less
        assert_eq!(cache.admit(1, 0, uses, false), Some(0));
        assert_eq!(cache.slot(0, 0), None);
        assert_eq!(cache.admit(1, 1, uses, false), Some(2));
        assert_eq!(cache.admit(1, 2, uses, false), None);
        cache.next_pass();
        // all three from the last pass: expert 1 of layer 0 is used most
        assert_eq!(cache.admit(1, 2, uses, false), Some(0));
        assert_eq!(cache.lookup(1, 2), Some(0));
        assert_eq!(cache.slot(0, 1), Some(1));
    }

    #[test]
    fn protected_and_pending_slots_stay() {
        let mut cache = ExpertCache::new(&[2], vec![0], 4);
        let none = |_: usize, _: usize| 0;
        let a = cache.admit(0, 0, none, true).unwrap();
        let b = cache.admit(0, 1, none, false).unwrap();
        cache.next_pass();
        cache.protect(0, b);
        assert_eq!(cache.admit(0, 2, none, false), None);
        cache.release();
        cache.settle();
        assert!(!cache.is_pending(0, a));
        assert_eq!(cache.admit(0, 2, none, false), Some(a));
    }
}
