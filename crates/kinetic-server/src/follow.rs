//! Output known in advance, as a receipt records it: decoded in passes as
//! wide as drafts are verified, and either checked token for token or
//! taken as given and judged against this device's logits.

use std::sync::{Mutex, MutexGuard, PoisonError};

use kinetic_models::speculative::{Judgement, Policy, Sampler, Target};

use crate::constrained::Constrained;

/// Tokens a request decodes along.
pub struct Follow {
    tokens: Vec<u32>,
    /// When the tokens are taken as given: the largest margin a token may
    /// have before it ends the run, and the judgement of each so far.
    judged: Option<(f32, Mutex<Vec<Judgement>>)>,
}

impl Follow {
    /// Drafts `tokens`: what comes out is what plain decoding gives, and it
    /// ends one token after the first that differs from them, or one after
    /// them all.
    pub fn exact(tokens: Vec<u32>) -> Self {
        Follow {
            tokens,
            judged: None,
        }
    }

    /// Takes `tokens` as the output whatever this device would choose, and
    /// judges each against its logits; ends after the first token whose
    /// margin is above `tolerance`.
    pub fn judged(tokens: Vec<u32>, tolerance: f32) -> Self {
        Follow {
            tokens,
            judged: Some((tolerance, Mutex::default())),
        }
    }

    /// The judgement of every token so far, in order.
    pub fn judgements(&self) -> Vec<Judgement> {
        self.judged
            .as_ref()
            .map_or_else(Vec::new, |(_, j)| lock(j).clone())
    }

    pub(crate) fn judges(&self) -> bool {
        self.judged.is_some()
    }

    /// The tokens to draft after `done`, the output so far, and `next`, the
    /// token chosen after it: at most `most`, none once the output parts
    /// from the tokens followed.
    pub(crate) fn draft(&self, done: &[u32], next: u32, most: usize) -> &[u32] {
        let at = done.len() + 1;
        if !self.tokens.starts_with(done) || self.tokens.get(done.len()) != Some(&next) {
            return &[];
        }
        &self.tokens[at.min(self.tokens.len())..(at + most).min(self.tokens.len())]
    }

    /// Whether output token `i`, `t`, is the last the run generates.
    pub(crate) fn ends_at(&self, i: usize, t: u32) -> bool {
        if self.tokens.get(i) != Some(&t) {
            return true;
        }
        self.judged
            .as_ref()
            .is_some_and(|(tolerance, j)| lock(j).get(i).is_some_and(|j| j.margin > *tolerance))
    }

    fn record(&self, i: usize, judgement: Judgement) {
        if let Some((_, j)) = &self.judged {
            let mut j = lock(j);
            if j.len() == i {
                j.push(judgement);
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The policy of a [`Follow::judged`] run: every followed token is taken
/// as chosen, judged against this device's whole logits, held to the
/// grammar if there is one.
pub(crate) struct Judging<'f, 'g> {
    follow: &'f Follow,
    sampler: Sampler,
    grammar: Option<Constrained<'g>>,
    /// The context length where the output starts.
    start: usize,
}

impl<'f, 'g> Judging<'f, 'g> {
    pub(crate) fn new(
        follow: &'f Follow,
        sampler: Sampler,
        grammar: Option<Constrained<'g>>,
        start: usize,
    ) -> Self {
        Judging {
            follow,
            sampler,
            grammar,
            start,
        }
    }
}

impl<M: Target> Policy<M> for Judging<'_, '_> {
    type Scores = Vec<f32>;

    fn score(
        &self,
        model: &M,
        state: &mut M::State,
        tokens: &[u32],
        all_rows: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        model.logits(state, tokens, all_rows)
    }

    fn choose(&mut self, model: &M, scores: &Vec<f32>, row: usize, history: &[u32]) -> u32 {
        let vocab = model.n_vocab();
        let row = &scores[row * vocab..][..vocab];
        let masked = self.grammar.as_mut().map(|g| g.masked(row, history));
        let logits = match &masked {
            Some(Err(stop)) => Err(*stop),
            Some(Ok(masked)) => Ok(&masked[..]),
            None => Ok(row),
        };
        let i = history.len() - self.start;
        let Some(&token) = self.follow.tokens.get(i) else {
            return logits.map_or_else(|stop| stop, |l| self.sampler.sample(l, history));
        };
        let judgement = match logits {
            Ok(logits) => self.sampler.judge(logits, history, token),
            Err(stop) => Judgement {
                chosen: stop,
                margin: if stop == token { 0.0 } else { f32::INFINITY },
            },
        };
        self.follow.record(i, judgement);
        token
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_only_while_the_output_follows() {
        let f = Follow::exact(vec![1, 2, 3, 4, 5]);
        assert_eq!(f.draft(&[], 1, 2), [2, 3]);
        assert_eq!(f.draft(&[1, 2], 3, 9), [4, 5]);
        assert_eq!(f.draft(&[1, 2, 3, 4], 5, 9), [] as [u32; 0]);
        assert_eq!(f.draft(&[1], 7, 9), [] as [u32; 0]);
        assert_eq!(f.draft(&[1, 2, 3, 4, 5], 6, 9), [] as [u32; 0]);
    }

    #[test]
    fn ends_after_a_difference_or_past_the_end() {
        let f = Follow::exact(vec![1, 2, 3]);
        assert!(!f.ends_at(0, 1) && !f.ends_at(2, 3));
        assert!(f.ends_at(1, 9));
        assert!(f.ends_at(3, 4));
    }

    #[test]
    fn a_judged_run_ends_after_a_token_beyond_the_tolerance() {
        let f = Follow::judged(vec![1, 2, 3], 0.1);
        f.record(
            0,
            Judgement {
                chosen: 1,
                margin: 0.0,
            },
        );
        f.record(
            1,
            Judgement {
                chosen: 7,
                margin: 0.05,
            },
        );
        f.record(
            1,
            Judgement {
                chosen: 7,
                margin: 9.0,
            },
        );
        assert!(!f.ends_at(0, 1) && !f.ends_at(1, 2));
        f.record(
            2,
            Judgement {
                chosen: 8,
                margin: 0.5,
            },
        );
        assert!(f.ends_at(2, 3));
        assert_eq!(f.judgements().len(), 3);
    }
}
