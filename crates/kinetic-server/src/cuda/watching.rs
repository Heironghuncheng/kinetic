//! What a model on CUDA shows the console: where its experts are, how
//! often the cache had them, the latest picks and where a token's time
//! went.

use std::time::{Duration, Instant};

use kinetic_models::cuda::{CudaModel, Stats};

use crate::{Place, Seen, Step, Watch};

/// How often the console's view is refreshed at most while tokens come.
const EVERY: Duration = Duration::from_millis(250);

/// Puts where the experts of `gpu` are now, the cache's hit rate and the
/// latest picks into `seen`.
pub(super) fn refresh(gpu: &CudaModel, seen: &mut Seen) {
    let place = |here: bool| if here { Place::Gpu } else { Place::Ram };
    let experts = gpu.experts_on_device().unwrap_or_default().into_iter();
    seen.experts = experts
        .map(|(block, here)| (block, here.into_iter().map(place).collect()))
        .collect();
    seen.hit_rate = gpu.stats().filter(|s| s.picks > 0).map(|s| s.hit_rate());
    seen.active = gpu.latest_picks();
}

/// Times the tokens of a request after its first, refreshing a [`Watch`]
/// as they come out.
pub(super) struct Timer<'w> {
    watch: &'w Watch,
    /// When the first token came out, and the expert counters then.
    first: Option<(Instant, Stats)>,
    /// Tokens out since.
    tokens: usize,
    shown: Instant,
}

impl<'w> Timer<'w> {
    pub fn new(watch: &'w Watch) -> Self {
        Timer {
            watch,
            first: None,
            tokens: 0,
            shown: Instant::now(),
        }
    }

    /// Counts `tokens` just out of `gpu`, and refreshes the watch when it
    /// was not lately.
    pub fn tick(&mut self, gpu: &CudaModel, tokens: usize) {
        match self.first {
            None => self.first = gpu.stats().map(|s| (Instant::now(), s)),
            Some(_) => self.tokens += tokens,
        }
        if self.shown.elapsed() >= EVERY {
            self.show(gpu);
        }
    }

    /// Refreshes the watch, with the time per token so far.
    pub fn show(&mut self, gpu: &CudaModel) {
        self.shown = Instant::now();
        let now = gpu.stats();
        let step = match (self.first, now) {
            (Some((at, before)), Some(now)) if self.tokens > 0 => {
                Some(step(at.elapsed(), &before, &now, self.tokens))
            }
            _ => None,
        };
        self.watch.update(|seen| {
            refresh(gpu, seen);
            seen.step = step.or(seen.step);
        });
    }
}

/// One token's share of `wall` and of the timers' growth from `before` to
/// `after`, over `tokens` tokens.
fn step(wall: Duration, before: &Stats, after: &Stats, tokens: usize) -> Step {
    let per = |seconds: f64| Duration::from_secs_f64(seconds.max(0.0) / tokens as f64);
    Step {
        total: wall / tokens as u32,
        host: per(after.host_seconds - before.host_seconds),
        wait: per(after.wait_seconds - before.wait_seconds),
        copy: per(after.load_seconds - before.load_seconds),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_one_token_of_the_growth() {
        let before = Stats {
            host_seconds: 1.0,
            wait_seconds: 2.0,
            load_seconds: 0.5,
            ..Stats::default()
        };
        let after = Stats {
            host_seconds: 1.4,
            wait_seconds: 2.2,
            load_seconds: 0.5,
            ..Stats::default()
        };
        let s = step(Duration::from_secs(1), &before, &after, 10);
        assert_eq!(s.total, Duration::from_millis(100));
        assert!((s.host.as_secs_f64() - 0.04).abs() < 1e-9);
        assert!((s.wait.as_secs_f64() - 0.02).abs() < 1e-9);
        assert_eq!(s.copy, Duration::ZERO);
    }
}
