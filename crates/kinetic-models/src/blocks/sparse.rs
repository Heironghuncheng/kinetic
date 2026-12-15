use kinetic_cpu::{dot, matmul_many, pool, rms_norm};
use kinetic_quant::Matrix;

use super::attention::{Attention, KvCache};
use super::tree::Tree;
use super::{by_parts, output, Part};

/// Visits only the positions an indexer picks (Qwen Sparse Attention).
/// Each block of `ratio` positions gets one index key, the mean of its own,
/// letting every query score whole blocks with its index heads. A query
/// only attends to its `top` best complete blocks and to the positions of
/// its own incomplete block; while it sees no more than `top` complete
/// blocks, that is every position, as in plain attention.
pub struct SparseAttention<'a> {
    pub attention: Attention<'a>,
    /// Index queries, heads of `head_dim`.
    pub q: Matrix<'a>,
    /// Index keys, one head of `head_dim`.
    pub k: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub head_dim: usize,
    pub ratio: usize,
    pub top: usize,
}

/// The keys and values, and every position's index key as projected,
/// before pooling, norm or rotation.
#[derive(Clone, Default)]
pub struct SparseState {
    pub(super) kv: KvCache,
    pub(super) keys: KvCache,
    /// The (time, row, column) rotary position of every stored position;
    /// one missing, as from a restored copy, turns by its index.
    pub(super) grid: Vec<[usize; 3]>,
}

impl SparseState {
    pub fn checkpoint(&mut self) {
        self.kv.checkpoint();
        self.keys.checkpoint();
    }

    pub(super) fn rollback(&mut self, rows: &[usize]) {
        let mark = self.grid.len().saturating_sub(self.keys.since_checkpoint());
        self.kv.rollback(rows, None);
        self.keys.rollback(rows, None);
        let kept: Vec<[usize; 3]> = rows
            .iter()
            .filter_map(|&r| self.grid.get(mark + r).copied())
            .collect();
        self.grid.truncate(mark);
        self.grid.extend(kept);
    }

    fn rotary(&self, s: usize) -> [usize; 3] {
        self.grid.get(s).copied().unwrap_or([s; 3])
    }

    fn stored(&self, dim: usize) -> usize {
        self.keys.k.len() / dim
    }
}

/// The complete blocks of positions each batch token keeps: `None` when it
/// keeps all of them. Positions after its last complete block are kept.
pub(crate) struct Keep {
    ratio: usize,
    blocks: Vec<Option<Vec<bool>>>,
}

impl Keep {
    /// The complete blocks of `blocks` that token `t` keeps, in order.
    #[cfg(test)]
    fn kept(&self, t: usize, blocks: usize) -> Vec<usize> {
        match &self.blocks[t] {
            Some(kept) => (0..blocks)
                .filter(|&b| kept.get(b) != Some(&false))
                .collect(),
            None => (0..blocks).collect(),
        }
    }

    /// Sets the scores of the positions token `t` does not keep to minus
    /// infinity.
    pub(super) fn mask(&self, t: usize, scores: &mut [f32]) {
        let Some(blocks) = &self.blocks[t] else {
            return;
        };
        for (s, score) in scores.iter_mut().enumerate() {
            if blocks.get(s / self.ratio) == Some(&false) {
                *score = f32::NEG_INFINITY;
            }
        }
    }
}

impl SparseAttention<'_> {
    /// Runs a batch from position `pos0`; with `grid`, token `t` turns by
    /// the (time, row, column) position `grid[t]` instead.
    pub fn forward(
        &self,
        h: &[f32],
        pos0: usize,
        grid: Option<&[[usize; 3]]>,
        tree: Option<&Tree>,
        state: &mut SparseState,
    ) -> Vec<f32> {
        let n = h.len() / self.q.cols;
        let mixed = self.mix(self.project(h), n, pos0, grid, tree, state);
        output(&self.attention.o, &mixed)
    }

    /// [`SparseAttention::forward`] on a batch made of `parts`.
    pub fn forward_parts(&self, h: &[f32], parts: &mut [Part]) -> Vec<f32> {
        by_parts(
            h,
            parts,
            &self.attention.o,
            self.project(h),
            |p, n, part| {
                let super::MixerState::Sparse(s) = &mut *part.state else {
                    unreachable!("state does not belong to this mixer")
                };
                self.mix(p, n, part.pos0, None, None, s)
            },
        )
    }

    /// The attention's projections followed by the index queries and keys.
    fn project(&self, h: &[f32]) -> Vec<Vec<f32>> {
        let n = h.len() / self.q.cols;
        let mut p = self.attention.project(h);
        let mut q = vec![0.0; n * self.q.rows];
        let mut k = vec![0.0; n * self.k.rows];
        matmul_many(&[&self.q, &self.k], h, &mut [&mut q, &mut k]);
        p.extend([q, k]);
        p
    }

    fn mix(
        &self,
        mut p: Vec<Vec<f32>>,
        n: usize,
        pos0: usize,
        grid: Option<&[[usize; 3]]>,
        tree: Option<&Tree>,
        state: &mut SparseState,
    ) -> Vec<f32> {
        let raw = p.pop().expect("index keys");
        let iq = p.pop().expect("index queries");
        let depth = |t: usize| tree.map_or(t, |tree| tree.depth(t));
        let rotary: Vec<[usize; 3]> = match grid {
            Some(grid) => grid.to_vec(),
            None => (0..n).map(|t| [pos0 + depth(t); 3]).collect(),
        };
        let keep = self.select(&iq, &raw, &rotary, tree, state);
        let out = self
            .attention
            .mix_keeping(p, n, pos0, grid, tree, &mut state.kv, Some(&keep));
        let before = state.stored(self.head_dim);
        let missing = (state.grid.len()..before).map(|s| [s; 3]);
        state.grid.extend(missing.chain(rotary));
        for (t, k) in raw.chunks_exact(self.head_dim).enumerate() {
            state.keys.store(None, pos0 + depth(t), k, &[]);
        }
        out
    }

    /// The blocks each batch token keeps, from its index queries `iq`, the
    /// batch's index keys `raw` and their rotary positions `rotary`, with
    /// `state` holding those before it.
    fn select(
        &self,
        iq: &[f32],
        raw: &[f32],
        rotary: &[[usize; 3]],
        tree: Option<&Tree>,
        state: &SparseState,
    ) -> Keep {
        let dim = self.head_dim;
        let before = state.stored(dim);
        let path = |t: usize| tree.map_or_else(|| (0..=t).collect(), |tree| tree.path(t));
        // a position's index key and rotary position, given the batch rows
        // on the path to it
        let key = |s: usize, path: &[usize]| match s.checked_sub(before) {
            Some(j) => &raw[path[j] * dim..][..dim],
            None => &state.keys.k[s * dim..][..dim],
        };
        let position = |s: usize, path: &[usize]| match s.checked_sub(before) {
            Some(j) => rotary[path[j]],
            None => state.rotary(s),
        };
        let blocks = pool::map(rotary.len(), |t| {
            let path = path(t);
            let seen = (before + path.len()) / self.ratio;
            if seen <= self.top {
                return None;
            }
            let mut q = iq[t * self.q.rows..][..self.q.rows].to_vec();
            self.prepare(&mut q, rotary[t]);
            let scores: Vec<f32> = (0..seen)
                .map(|b| {
                    let pooled = self.pool(b, |s| key(s, &path), |s| position(s, &path));
                    q.chunks_exact(dim)
                        .map(|q| dot(q, &pooled).max(0.0))
                        .sum::<f32>()
                        / (dim as f32).sqrt()
                })
                .collect();
            Some(best(&scores, self.top))
        });
        Keep {
            ratio: self.ratio,
            blocks,
        }
    }

    /// Block `b`'s index key: the mean of its positions' keys, normalized
    /// and rotated to the position of its first.
    fn pool<'k>(
        &self,
        b: usize,
        key: impl Fn(usize) -> &'k [f32],
        position: impl Fn(usize) -> [usize; 3],
    ) -> Vec<f32> {
        let first = b * self.ratio;
        let mut sum = vec![0.0; self.head_dim];
        for s in first..first + self.ratio {
            sum.iter_mut().zip(key(s)).for_each(|(a, k)| *a += k);
        }
        let mut pooled: Vec<f32> = sum.iter().map(|v| v / self.ratio as f32).collect();
        rms_norm(&mut pooled, &self.k_norm, self.attention.eps);
        let rope = &self.attention.rope;
        rope.rotate(&mut pooled, &rope.grid_angles(position(first)));
        pooled
    }

    /// Normalizes and rotates one token's index query heads.
    fn prepare(&self, q: &mut [f32], pos: [usize; 3]) {
        let rope = &self.attention.rope;
        let angles = rope.grid_angles(pos);
        for head in q.chunks_exact_mut(self.head_dim) {
            rms_norm(head, &self.q_norm, self.attention.eps);
            rope.rotate(head, &angles);
        }
    }

    /// Values in the state of a sequence `len` tokens long.
    pub fn state_floats(&self, len: usize) -> usize {
        let a = &self.attention;
        len * (2 * a.n_head_kv * a.head_dim + self.head_dim)
    }
}

/// Marks the `top` highest of `scores`, ties going to the lower index.
fn best(scores: &[f32], top: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut kept = vec![false; scores.len()];
    order[..top].iter().for_each(|&b| kept[b] = true);
    kept
}

#[cfg(test)]
mod tests;
