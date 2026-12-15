use kinetic_cpu::{dot, matmul};
use kinetic_quant::{dequantize_row, Matrix};

/// Chooses a path through the `top_k` best tokens the target's head gives
/// each block row: a candidate scores its logit plus how well it follows
/// the token chosen before it, a low-rank product of a code of that token,
/// a projection of the row's hidden state and a code of the candidate.
pub(super) struct Selector<'a> {
    /// Hidden state to the rank.
    pub proj: Matrix<'a>,
    /// One code per token as a predecessor, and as a successor.
    pub pred: Matrix<'a>,
    pub succ: Matrix<'a>,
    pub top_k: usize,
}

impl Selector<'_> {
    /// The greedy path after `anchor` through rows of `hidden` whose best
    /// tokens under the target's head and their logits are `candidates`,
    /// `top_k` a row, each token with the chance the selector gives it
    /// among its row's candidates.
    pub fn walk(&self, anchor: u32, hidden: &[f32], candidates: &[(u32, f32)]) -> Vec<(u32, f32)> {
        let rank = self.proj.rows;
        let rows = hidden.len() / self.proj.cols;
        let mut projected = vec![0.0; rows * rank];
        matmul(&self.proj, hidden, &mut projected);
        let mut prev = anchor;
        let mut path = Vec::with_capacity(rows);
        for (h, row) in projected
            .chunks_exact(rank)
            .zip(candidates.chunks_exact(self.top_k))
        {
            let mut code = self.code(&self.pred, prev);
            code.iter_mut().zip(h).for_each(|(c, h)| *c *= h);
            let scores: Vec<(u32, f32)> = row
                .iter()
                .map(|&(t, logit)| (t, logit + dot(&code, &self.code(&self.succ, t))))
                .collect();
            let best = scores
                .iter()
                .enumerate()
                .fold(0, |b, (i, s)| if s.1 > scores[b].1 { i } else { b });
            let max = scores[best].1;
            let total: f32 = scores.iter().map(|s| (s.1 - max).exp()).sum();
            prev = scores[best].0;
            path.push((prev, 1.0 / total));
        }
        path
    }

    fn code(&self, table: &Matrix, token: u32) -> Vec<f32> {
        let mut code = vec![0.0; table.cols];
        dequantize_row(table.ty, table.data, token as usize, &mut code)
            .expect("selector code type");
        code
    }
}

/// The `k` largest values of `row` and their indices, largest first; the
/// lower index first among equals.
pub(crate) fn top(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in row.iter().enumerate() {
        if best.len() == k && best[k - 1].1 >= v {
            continue;
        }
        let at = best.partition_point(|b| b.1 >= v);
        best.insert(at, (i as u32, v));
        best.truncate(k);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::top;

    #[test]
    fn top_keeps_the_largest_in_order_and_lower_indices_on_ties() {
        let row = [0.5, 3.0, -1.0, 3.0, 2.0, 7.0];
        assert_eq!(top(&row, 3), [(5, 7.0), (1, 3.0), (3, 3.0)]);
        assert_eq!(top(&row, 1), [(5, 7.0)]);
    }
}
