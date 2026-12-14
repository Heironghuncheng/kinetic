/// What a decoder's steps did since it was made: where the tokens of each
/// pass came from and where drafts were lost on the way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub steps: usize,
    /// Tokens the steps added.
    pub tokens: usize,
    /// Steps that did not ask for a draft: paused after misses, judged not
    /// to pay, at a stop token or at the end of the budget.
    pub unasked: usize,
    /// Steps whose drafter was asked and proposed nothing.
    pub empty: usize,
    /// Draft tokens proposed; those not verified were cut because they
    /// were not expected to pay.
    pub proposed: usize,
    /// Draft tokens verified, and how many of them were accepted.
    pub verified: usize,
    pub accepted: usize,
}

impl Tally {
    /// Draft tokens proposed but not verified.
    pub fn cut(&self) -> usize {
        self.proposed - self.verified
    }

    pub fn tokens_per_step(&self) -> f64 {
        self.tokens as f64 / self.steps.max(1) as f64
    }
}
