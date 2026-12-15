//! Judging a token another device chose against this device's logits.
//!
//! Devices that sum in other orders give logits a little apart, so a token
//! chosen on one is not always the token the same seed picks from another's
//! logits. A token is judged by the smallest difference per logit found
//! that makes the sampler pick it here, with the random number the
//! receipt's seed gives: zero when it is picked as is.

use std::cmp::Ordering;

use super::{argmax, by_logit, draw, gather, modify, softmax, truncate};
use super::{Mirostat, Pick, Sampler, SplitMix64};

/// How a token chosen elsewhere fares against this device's logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Judgement {
    /// The token the sampler picks from this device's logits.
    pub chosen: u32,
    /// The smallest difference per logit, in nats, found to make the token
    /// judged the choice: zero when it is chosen here or ties, infinity when
    /// none up to [`FARTHEST`] does.
    pub margin: f32,
}

/// The largest difference per logit searched.
pub const FARTHEST: f32 = 64.0;

/// Where the search for a margin starts, doubling from there.
const NEAREST: f32 = 1.0 / 4096.0;

/// Halvings that narrow a margin down once one is found.
const NARROWING: usize = 12;

/// Tokens on each side of the candidates' cut that may fall either side.
const EDGE: usize = 3;

/// Neighbours below the token judged that may be moved above it.
const SWAPS: usize = 3;

/// What a pick leaves behind: the token, and the generator and Mirostat
/// states after it.
type Trial = (u32, SplitMix64, Mirostat);

impl Sampler {
    /// Judges `token`, chosen after `history` on another device, against
    /// `logits` from this one, then moves on as if this sampler had chosen
    /// it.
    ///
    /// A greedy token's margin is half its logit's gap to the highest. A
    /// sampled one is drawn with the random number the seed gives here: its
    /// margin is the smallest change of each logit by at most that much
    /// which makes it a candidate and lands the draw on it, the candidates
    /// at the cut counted in or out as suits it; typical-p, whose cut is
    /// not the likeliest tokens, can come out a few times too wide. XTC and
    /// Mirostat, whose draws depend on more than the one random number, are
    /// judged by picking again from the logits moved in the ways that
    /// favour the token most, which may overstate a margin more.
    pub fn judge(&mut self, logits: &[f32], history: &[u32], token: u32) -> Judgement {
        if self.params.modifies_logits() {
            let m = &mut self.modified;
            modify(&self.params, &self.breakers, m, logits, history);
        } else {
            self.modified.clear();
            self.modified.extend_from_slice(logits);
        }
        let base = std::mem::take(&mut self.modified);
        let here = self.trial(&base);
        let chosen = here.0;
        let p = &self.params;
        let one_draw = p.mirostat == 0 && (p.xtc_probability <= 0.0 || p.xtc_threshold > 0.5);
        let (margin, after) = if chosen == token {
            (0.0, here)
        } else if p.temperature <= 0.0 {
            let top = base[argmax(&base) as usize];
            ((top - base[token as usize]) / 2.0, here)
        } else if one_draw {
            let r = self.rng.clone().next_f32();
            let found = self.search(|s, m| s.lands(&base, token, r, m).then_some(()));
            (found.map_or(f32::INFINITY, |(m, _)| m), here)
        } else {
            let found = self.search(|s, m| s.reach(&base, token, m));
            found.unwrap_or((f32::INFINITY, here))
        };
        self.modified = base;
        (_, self.rng, self.mirostat) = after;
        Judgement { chosen, margin }
    }

    /// The smallest difference per logit for which `test` finds something,
    /// doubling from [`NEAREST`] and then narrowing down, with what it
    /// found there.
    fn search<T>(&mut self, mut test: impl FnMut(&mut Self, f32) -> Option<T>) -> Option<(f32, T)> {
        let mut m = NEAREST;
        let mut found = loop {
            if let Some(t) = test(self, m) {
                break (m, t);
            }
            m *= 2.0;
            if m > FARTHEST {
                return None;
            }
        };
        let mut below = if m == NEAREST { 0.0 } else { m / 2.0 };
        for _ in 0..NARROWING {
            let mid = (below + found.0) / 2.0;
            match test(self, mid) {
                Some(t) => found = (mid, t),
                None => below = mid,
            }
        }
        Some(found)
    }

    /// Whether moving every logit of `base` by at most `m` can make `token`
    /// a candidate and land draw `r` on it.
    fn lands(&mut self, base: &[f32], token: u32, r: f32, m: f32) -> bool {
        let t = token as usize;
        let mut raised = base.to_vec();
        raised[t] += 2.0 * m;
        if !self.kept(&raised).contains(&token) {
            return false;
        }
        let kept = self.kept(base);
        let either = self.either_side(base, &kept, token, m);
        let above = |u: u32| {
            let u = u as usize;
            base[u] > base[t] || (base[u] == base[t] && u < t)
        };
        let members = |in_above: bool| -> Vec<u32> {
            let wanted = |u: &u32| *u == token || !either.contains(u) || above(*u) == in_above;
            let mut ids: Vec<u32> = kept.iter().copied().filter(wanted).collect();
            let extra = either
                .iter()
                .filter(|u| !kept.contains(u) && above(**u) == in_above);
            ids.extend(extra);
            if !ids.contains(&token) {
                ids.push(token);
            }
            ids
        };
        let slot = Slot {
            base,
            token,
            r,
            temperature: self.params.temperature,
        };
        let falling = members(false);
        if slot.reached(&falling, &|u| u == token || !above(u), m) {
            return true;
        }
        let rising = members(true);
        if slot.reached(&rising, &|u| u == token || above(u), m) {
            return true;
        }
        let mut below: Vec<u32> = rising
            .iter()
            .copied()
            .filter(|&u| u != token && !above(u) && base[t] - base[u as usize] < 2.0 * m)
            .collect();
        below.sort_unstable_by(|&a, &b| base[b as usize].total_cmp(&base[a as usize]));
        (1..=below.len().min(SWAPS)).any(|k| {
            let lifted = &below[..k];
            slot.reached(&rising, &|u| above(u) || lifted.contains(&u), m)
        })
    }

    /// The candidates the cuts keep from `logits`, highest first.
    fn kept(&mut self, logits: &[f32]) -> Vec<u32> {
        let c = &mut self.candidates;
        if !gather(c, logits) {
            return Vec::new();
        }
        truncate(c, &self.params);
        c.iter().map(|&(id, _)| id).collect()
    }

    /// The tokens next to the cut of `kept`, the candidates of `base`,
    /// other than `token`, that moving every logit by at most `m` can
    /// bring in or put out.
    fn either_side(&mut self, base: &[f32], kept: &[u32], token: u32, m: f32) -> Vec<u32> {
        let mut outside: Vec<(u32, f32)> = (0u32..)
            .zip(base.iter().copied())
            .filter(|&(u, l)| l > f32::NEG_INFINITY && !kept.contains(&u))
            .collect();
        if outside.len() > EDGE {
            outside.select_nth_unstable_by(EDGE - 1, by_logit);
            outside.truncate(EDGE);
        }
        let inside = kept.iter().rev().filter(|&&u| u != token).take(EDGE);
        let mut either = Vec::new();
        let mut moved = base.to_vec();
        for (u, shift) in outside
            .iter()
            .map(|&(u, _)| (u, 2.0 * m))
            .chain(inside.map(|&u| (u, -2.0 * m)))
        {
            moved[u as usize] += shift;
            if self.kept(&moved).contains(&u) == (shift > 0.0) {
                either.push(u);
            }
            moved[u as usize] = base[u as usize];
        }
        either
    }

    /// A pick of `token` from `base` with every logit moved by at most `m`,
    /// raising it alone, with every token ranked below it, or with every
    /// token ranked above it.
    fn reach(&mut self, base: &[f32], token: u32, m: f32) -> Option<Trial> {
        let at = base[token as usize];
        let above = |i: usize| base[i] > at || (base[i] == at && i < token as usize);
        let changes: [&dyn Fn(usize) -> bool; 3] =
            [&|i| i == token as usize, &|i| !above(i), &|i| {
                above(i) || i == token as usize
            }];
        let mut moved = base.to_vec();
        for raised in changes {
            for (i, (x, &b)) in moved.iter_mut().zip(base).enumerate() {
                *x = if raised(i) { b + 2.0 * m } else { b };
            }
            let t = self.trial(&moved);
            if t.0 == token {
                return Some(t);
            }
        }
        None
    }

    /// The pick from `logits`, biases and penalties applied, that this
    /// sampler would make now.
    fn trial(&mut self, logits: &[f32]) -> Trial {
        let (mut rng, mut mirostat) = (self.rng.clone(), self.mirostat.clone());
        let pick = Pick {
            params: &self.params,
            candidates: &mut self.candidates,
        };
        let token = pick.run(logits, &mut rng, &mut mirostat);
        (token, rng, mirostat)
    }
}

/// The slot of `token` among candidates, which draw `r` lands on or not.
struct Slot<'b> {
    base: &'b [f32],
    token: u32,
    r: f32,
    temperature: f32,
}

impl Slot<'_> {
    /// Whether raising the candidates `ids` for which `up` holds by up to
    /// `m` and lowering the others as much lands the draw on the token.
    /// Between the amounts where a candidate passes the token the slot
    /// moves steadily, so it is enough to look at the ends of each stretch.
    fn reached(&self, ids: &[u32], up: &dyn Fn(u32) -> bool, m: f32) -> bool {
        let at = |u: u32| self.base[u as usize];
        let rises = up(self.token);
        let passes = |u: u32| {
            let above = at(u) > at(self.token) || (at(u) == at(self.token) && u < self.token);
            u != self.token && up(u) != rises && above == rises
        };
        let mut ends: Vec<f32> = ids
            .iter()
            .filter(|&&u| passes(u))
            .map(|&u| (at(u) - at(self.token)).abs() / 2.0)
            .filter(|&x| x < m)
            .chain([0.0, m])
            .collect();
        ends.sort_unstable_by(f32::total_cmp);
        ends.dedup();
        ends.windows(2).any(|w| {
            let inside = (w[1] - w[0]) / 1024.0;
            let first = self.side(ids, up, w[0] + inside);
            let last = self.side(ids, up, if w[1] == m { m } else { w[1] - inside });
            first == Ordering::Equal || last == Ordering::Equal || first != last
        })
    }

    /// Where the draw falls against the token's slot with the candidates
    /// `up` picks raised by `x` and the others lowered as much: before it,
    /// on it or after it.
    fn side(&self, ids: &[u32], up: &dyn Fn(u32) -> bool, x: f32) -> Ordering {
        let moved = |u: u32| self.base[u as usize] + if up(u) { x } else { -x };
        let mut c: Vec<(u32, f32)> = ids.iter().map(|&u| (u, moved(u))).collect();
        c.sort_unstable_by(by_logit);
        softmax(&mut c, self.temperature);
        let drawn = draw(&c, self.r);
        let at = c
            .iter()
            .position(|&(u, _)| u == self.token)
            .expect("the token");
        at.cmp(&drawn).reverse()
    }
}

#[cfg(test)]
mod tests;
