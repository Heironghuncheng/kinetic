use std::collections::{BTreeSet, HashMap};

/// Which of a sequence's blocks a fixed number of slots holds, and which to
/// give up for new ones: the one used longest ago, where each request that
/// uses a block again earns it one more request of grace, up to
/// [`MOST_GRACE`].
#[derive(Clone, Debug)]
pub struct BlockCache {
    slot_of: HashMap<usize, usize>,
    slots: Vec<Option<Entry>>,
    free: Vec<usize>,
    /// Slots outside the request in flight, by rank, lowest first.
    order: BTreeSet<(u64, usize)>,
    clock: u64,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    block: usize,
    rank: u64,
    uses: u64,
}

/// Most requests of grace a block earns by being used often.
pub const MOST_GRACE: u64 = 8;

/// Where a request's blocks go: every block's slot in the order asked, and
/// the blocks that were not there before, with the block each displaced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub slots: Vec<usize>,
    pub misses: Vec<Miss>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Miss {
    pub block: usize,
    pub slot: usize,
    pub evicted: Option<usize>,
}

/// A request for more distinct blocks than there are slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Full {
    pub asked: usize,
    pub slots: usize,
}

impl BlockCache {
    pub fn new(slots: usize) -> BlockCache {
        BlockCache {
            slot_of: HashMap::new(),
            slots: vec![None; slots],
            free: (0..slots).rev().collect(),
            order: BTreeSet::new(),
            clock: 0,
        }
    }

    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    pub fn slot(&self, block: usize) -> Option<usize> {
        self.slot_of.get(&block).copied()
    }

    /// Gives every block of `blocks` a slot, all of them held at once: the
    /// blocks present stay, the others take free slots or those of the
    /// lowest ranked blocks outside the request. A block may be asked for
    /// twice. A request that does not fit changes nothing.
    pub fn request(&mut self, blocks: &[usize]) -> Result<Plan, Full> {
        let mut distinct = blocks.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() > self.slots.len() {
            return Err(Full {
                asked: distinct.len(),
                slots: self.slots.len(),
            });
        }
        self.clock += 1;
        for &b in &distinct {
            if let Some(&slot) = self.slot_of.get(&b) {
                let e = self.slots[slot]
                    .as_ref()
                    .expect("a mapped slot holds its block");
                self.order.remove(&(e.rank, slot));
            }
        }
        let mut plan = Plan::default();
        for &b in blocks {
            let slot = match self.slot_of.get(&b) {
                Some(&slot) => slot,
                None => {
                    let (slot, evicted) = self.take();
                    self.slot_of.insert(b, slot);
                    self.slots[slot] = Some(Entry {
                        block: b,
                        rank: 0,
                        uses: 0,
                    });
                    plan.misses.push(Miss {
                        block: b,
                        slot,
                        evicted,
                    });
                    slot
                }
            };
            plan.slots.push(slot);
        }
        for &b in &distinct {
            let slot = self.slot_of[&b];
            let e = self.slots[slot]
                .as_mut()
                .expect("a mapped slot holds its block");
            e.rank = self.clock + e.uses.min(MOST_GRACE);
            e.uses += 1;
            self.order.insert((e.rank, slot));
        }
        Ok(plan)
    }

    /// Forgets every block from `first` on, as after a sequence is cut back
    /// to before it.
    pub fn forget_from(&mut self, first: usize) {
        let gone: Vec<usize> = self
            .slot_of
            .keys()
            .copied()
            .filter(|&b| b >= first)
            .collect();
        gone.into_iter().for_each(|b| self.forget(b));
    }

    /// Frees the slot of `block`, if it has one.
    pub fn forget(&mut self, block: usize) {
        let Some(slot) = self.slot_of.remove(&block) else {
            return;
        };
        let e = self.slots[slot]
            .take()
            .expect("a mapped slot holds its block");
        self.order.remove(&(e.rank, slot));
        self.free.push(slot);
    }

    /// Every block held, with its slot.
    pub fn held(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.slot_of.iter().map(|(&b, &s)| (b, s))
    }

    /// A free slot, or the lowest ranked one outside the request and the
    /// block it held.
    fn take(&mut self) -> (usize, Option<usize>) {
        if let Some(slot) = self.free.pop() {
            return (slot, None);
        }
        let (_, slot) = self
            .order
            .pop_first()
            .expect("a request that fits finds a slot outside it");
        let e = self.slots[slot]
            .take()
            .expect("a ranked slot holds its block");
        self.slot_of.remove(&e.block);
        (slot, Some(e.block))
    }
}
