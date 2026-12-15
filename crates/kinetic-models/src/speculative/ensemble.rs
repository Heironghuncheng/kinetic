use std::time::{Duration, Instant};

use super::{Draft, Drafter, Target};

/// How fast a source's score and cost follow its latest drafts.
const RATE: f32 = 0.2;

/// A source is dear when a draft of it takes this many times as long as
/// the sources asked before it together, and at least [`DEAR_FLOOR`].
const DEAR: f32 = 4.0;
const DEAR_FLOOR: Duration = Duration::from_micros(200);

/// Steps a dear source is left out for at most before it is asked again,
/// so that its score keeps up with what it would now draft.
const MOST_SKIPPED: usize = 16;

/// Drafts with several drafters at once, so new and repeated text both get
/// the drafter that suits them.
///
/// Every step each source proposes a branch, and the branches form a token
/// tree whose shared prefixes add up their sources' scores. Children are
/// ordered heaviest first, so the tree's leading chain is its heaviest path:
/// at each depth, the token whose branches weigh most. A source's score is
/// the running mean of how many leading tokens of its drafts came true,
/// measured against the tokens produced whether or not its branch was
/// verified, so no source needs to be tried to be judged.
///
/// Sources are asked cheapest first, by how long their drafts take. A dear
/// source is left out of a step when one asked before it drafted and is
/// expected to get as far, so a costly drafter runs where only it has
/// something to say.
///
/// Each token's chance of acceptance is estimated from the best source
/// through it: a mean run of `s` hits is what a per-token hit rate of
/// `s / (1 + s)` gives, and siblings, which cannot both be right, share at
/// most their parent's chance.
///
/// Sources of different types go in as boxed trait objects.
pub struct Ensemble<D> {
    sources: Vec<Source<D>>,
}

struct Source<D> {
    drafter: D,
    score: f32,
    /// Seconds a draft takes; `None` until one is timed.
    cost: Option<f32>,
    /// Steps in a row it was left out of.
    skipped: usize,
    /// The latest draft and the context length it continues.
    last: Option<(usize, Vec<u32>)>,
}

impl<D> Ensemble<D> {
    /// Earlier sources win ties.
    pub fn new(drafters: Vec<D>) -> Self {
        Ensemble {
            sources: drafters
                .into_iter()
                .map(|drafter| Source {
                    drafter,
                    score: 1.0,
                    cost: None,
                    skipped: 0,
                    last: None,
                })
                .collect(),
        }
    }

    /// Each source's score, in the order given to [`Ensemble::new`].
    pub fn scores(&self) -> Vec<f32> {
        self.sources.iter().map(|s| s.score).collect()
    }

    /// Source indices, cheapest first; untimed ones count as free.
    fn by_cost(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.sources.len()).collect();
        let cost = |i: usize| self.sources[i].cost.unwrap_or(0.0);
        order.sort_by(|&a, &b| cost(a).total_cmp(&cost(b)));
        order
    }
}

impl<M: Target, D: Drafter<M>> Drafter<M> for Ensemble<D> {
    fn observe(&mut self, model: &M, tokens: &[u32], hidden: &[f32]) {
        for s in &mut self.sources {
            s.drafter.observe(model, tokens, hidden);
        }
    }

    fn propose(&mut self, model: &M, context: &[u32], limit: usize) -> Vec<u32> {
        let mut draft = self.propose_tree(model, context, limit);
        draft.keep_chain();
        draft.tokens
    }

    fn propose_tree(&mut self, model: &M, context: &[u32], limit: usize) -> Draft {
        for s in &mut self.sources {
            if let Some((at, draft)) = s.last.take() {
                let hits = draft
                    .iter()
                    .zip(context.get(at..).unwrap_or_default())
                    .take_while(|(a, b)| a == b)
                    .count();
                s.score += RATE * (hits as f32 - s.score);
            }
        }
        let mut branches = vec![None; self.sources.len()];
        let (mut spent, mut best) = (0.0, None::<f32>);
        for i in self.by_cost() {
            let s = &mut self.sources[i];
            let dear = s
                .cost
                .is_some_and(|c| c > DEAR_FLOOR.as_secs_f32().max(DEAR * spent));
            if dear && best.is_some_and(|b| b >= s.score) && s.skipped < MOST_SKIPPED {
                s.skipped += 1;
                continue;
            }
            s.skipped = 0;
            let asked = Instant::now();
            let draft = s.drafter.propose(model, context, limit);
            let took = asked.elapsed().as_secs_f32();
            s.cost = Some(s.cost.map_or(took, |c| c + RATE * (took - c)));
            spent += took;
            if !draft.is_empty() {
                best = Some(best.map_or(s.score, |b| b.max(s.score)));
                branches[i] = Some((draft.clone(), s.score));
                s.last = Some((context.len(), draft));
            }
        }
        let branches: Vec<_> = branches.into_iter().flatten().collect();
        merge(&branches)
    }

    fn reset(&mut self, model: &M) {
        for s in &mut self.sources {
            s.drafter.reset(model);
            s.last = None;
        }
    }
}

/// A token of the merged tree, before it is laid out.
struct Node {
    token: u32,
    parent: Option<usize>,
    weight: f32,
    rate: f32,
}

/// The tree of `branches`, each with its source's score, laid out depth
/// first with heavier children first; the earlier branch wins a tie.
fn merge(branches: &[(Vec<u32>, f32)]) -> Draft {
    let mut nodes: Vec<Node> = Vec::new();
    for (branch, score) in branches {
        let mut parent = None;
        for &token in branch {
            let i = match nodes
                .iter()
                .position(|n| n.parent == parent && n.token == token)
            {
                Some(i) => i,
                None => {
                    nodes.push(Node {
                        token,
                        parent,
                        weight: 0.0,
                        rate: 0.0,
                    });
                    nodes.len() - 1
                }
            };
            nodes[i].weight += score;
            nodes[i].rate = nodes[i].rate.max(score / (1.0 + score));
            parent = Some(i);
        }
    }
    let mut draft = Draft::default();
    lay_out(&nodes, None, None, 1.0, &mut draft);
    draft
}

/// Appends the children of `node`, placed at `at` in `draft` with chance
/// `chance`, and everything below them.
fn lay_out(nodes: &[Node], node: Option<usize>, at: Option<usize>, chance: f32, draft: &mut Draft) {
    let mut children: Vec<usize> = (0..nodes.len())
        .filter(|&i| nodes[i].parent == node)
        .collect();
    children.sort_by(|&a, &b| nodes[b].weight.total_cmp(&nodes[a].weight));
    let total: f32 = children.iter().map(|&c| nodes[c].rate).sum();
    let share = chance / total.max(1.0);
    for c in children {
        let chance = share * nodes[c].rate;
        let i = draft.push(nodes[c].token, at, chance);
        lay_out(nodes, Some(c), Some(i), chance, draft);
    }
}

#[cfg(test)]
mod tests {
    use super::merge;

    #[test]
    fn agreeing_branches_outweigh_a_heavier_one() {
        let chain = |branches: &[(Vec<u32>, f32)]| {
            let mut draft = merge(branches);
            draft.keep_chain();
            draft.tokens
        };
        let branches = [
            (vec![1, 2, 3, 4], 0.6),
            (vec![1, 2, 7], 0.5),
            (vec![5, 6], 1.0),
        ];
        assert_eq!(chain(&branches), vec![1, 2, 3, 4]);
        let branches = [(vec![1, 2, 3, 4], 0.4), (vec![1, 7], 0.5), (vec![5], 0.8)];
        assert_eq!(chain(&branches), vec![1, 7]);
        assert!(merge(&[]).is_empty());
    }

    #[test]
    fn branches_share_prefixes_and_their_parents_chance() {
        let draft = merge(&[(vec![1, 2, 3], 3.0), (vec![1, 4], 1.0), (vec![5], 1.0)]);
        assert_eq!(draft.tokens, [1, 2, 3, 4, 5]);
        assert_eq!(draft.parents, [None, Some(0), Some(1), Some(0), None]);
        // Roots 1 and 5 rate 0.75 and 0.5, so they split the whole chance.
        let c = &draft.chances;
        assert!(
            (c[0] - 0.6).abs() < 1e-6 && (c[4] - 0.4).abs() < 1e-6,
            "{c:?}"
        );
        assert!(c[1] + c[3] <= c[0] && c[2] < c[1], "{c:?}");
    }
}
