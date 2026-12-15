use super::{Drafter, Target};

/// How far past where a copy left off a lookup searches for where the
/// output picked it up again, and how far a single token may resume it.
const RESUME_WINDOW: usize = 64;
const RESUME_NEAR: usize = 8;

/// Drafts from the context itself. Free to compute, and right whenever the
/// output repeats the input, as edits of code or quoted passages do.
///
/// A draft continues the copy the last one came from for as long as the
/// output follows it, so a file rewritten from an earlier read is copied
/// in order even where its lines repeat. Where the output leaves the copy,
/// such as at an edit or where the input had line numbers the output drops,
/// the copy is picked up again a little further on if the output's last
/// tokens appear there. Otherwise a draft is what followed the most recent
/// earlier occurrence of the last few tokens.
#[derive(Clone, Debug)]
pub struct Lookup {
    /// Longest and shortest suffix of the context to look up.
    pub max_ngram: usize,
    pub min_ngram: usize,
    /// The context length the latest draft continued and the position of
    /// the token it copied first.
    copy: Option<(usize, usize)>,
}

impl Default for Lookup {
    fn default() -> Self {
        Lookup::new(2, 4)
    }
}

impl<M: Target> Drafter<M> for Lookup {
    fn propose(&mut self, _model: &M, context: &[u32], limit: usize) -> Vec<u32> {
        self.draft(context, limit)
    }

    fn reset(&mut self, _model: &M) {
        self.copy = None;
    }
}

impl Lookup {
    /// Looks up suffixes of `min_ngram` to `max_ngram` tokens.
    pub fn new(min_ngram: usize, max_ngram: usize) -> Self {
        Lookup {
            max_ngram,
            min_ngram,
            copy: None,
        }
    }

    fn draft(&mut self, context: &[u32], limit: usize) -> Vec<u32> {
        let len = context.len();
        let start = self
            .follow(context)
            .or_else(|| self.search(context))
            .filter(|&s| s < len);
        self.copy = start.map(|s| (len, s));
        start.map_or_else(Vec::new, |s| context[s..(s + limit).min(len)].to_vec())
    }

    /// Where the copy the latest draft came from goes on, if the tokens
    /// generated since follow it or pick it up again soon after.
    fn follow(&self, context: &[u32]) -> Option<usize> {
        let (at, from) = self.copy?;
        let generated = context.get(at..)?;
        let kept = generated
            .iter()
            .zip(&context[from..])
            .take_while(|(a, b)| a == b)
            .count();
        let left = from + kept;
        if kept == generated.len() {
            return Some(left);
        }
        let window = context.get(left..(left + RESUME_WINDOW).min(at))?;
        (1..=self.max_ngram).rev().find_map(|g| {
            let suffix = &context[context.len().checked_sub(g)?..];
            let found = window.windows(g).position(|w| w == suffix)?;
            (g > 1 || found < RESUME_NEAR).then_some(left + found + g)
        })
    }

    /// What followed the latest earlier occurrence of the longest suffix
    /// of the context looked up.
    fn search(&self, context: &[u32]) -> Option<usize> {
        let len = context.len();
        (self.min_ngram..=self.max_ngram)
            .rev()
            .filter(|&g| g < len)
            .find_map(|g| {
                let suffix = &context[len - g..];
                (0..len - g)
                    .rev()
                    .find(|&i| &context[i..i + g] == suffix)
                    .map(|i| i + g)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_what_followed_the_latest_match() {
        let context = [1, 2, 3, 4, 5, 9, 2, 3, 7, 8, 1, 2, 3];
        assert_eq!(Lookup::new(2, 3).draft(&context, 3), vec![4, 5, 9]);
        assert_eq!(Lookup::new(2, 3).draft(&context, 2), vec![4, 5]);
    }

    #[test]
    fn no_match_means_no_draft() {
        assert!(Lookup::default().draft(&[1, 2, 3, 4, 5], 8).is_empty());
    }

    /// A copy goes on in order where the latest match of its last tokens
    /// is the copy itself.
    #[test]
    fn a_copy_goes_on_where_it_left_off() {
        let mut context = vec![9, 1, 2, 3, 1, 2, 4, 5, 8, 9, 1];
        let mut lookup = Lookup::new(2, 2);
        assert_eq!(lookup.draft(&context, 2), vec![2, 3]);
        context.extend([2, 3, 1, 2]);
        assert_eq!(lookup.draft(&context, 3), vec![4, 5, 8]);
        assert_eq!(Lookup::new(2, 2).draft(&context, 3), vec![3, 1, 2]);
    }

    /// Output that skips part of its source, such as line numbers, or
    /// changes a token of it picks the copy up again past that.
    #[test]
    fn a_copy_is_picked_up_past_what_the_output_skips() {
        let mut context = vec![40, 1, 2, 3, 50, 51, 4, 5, 6, 52, 53, 7, 8, 0, 40, 1];
        let mut lookup = Lookup::new(2, 3);
        assert_eq!(lookup.draft(&context, 4), vec![2, 3, 50, 51]);
        context.extend([2, 3, 4]);
        assert_eq!(lookup.draft(&context, 3), vec![5, 6, 52]);
        context.extend([5, 6, 99, 7]);
        assert_eq!(lookup.draft(&context, 2), vec![8, 0]);
    }
}
