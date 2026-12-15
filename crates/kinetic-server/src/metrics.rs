//! What the server has done so far, for `/metrics`, `/slots` and the
//! console.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::backend::Timings;
use crate::engine::Request;

/// Totals since the server started and the state of each slot.
#[derive(Default)]
pub struct Stats {
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    prompt_us: AtomicU64,
    generated: AtomicU64,
    decode_us: AtomicU64,
    longest: AtomicU64,
    tasks: AtomicU64,
    /// Decode steps after the first token of each request, and the tokens
    /// they gave.
    steps: AtomicU64,
    stepped: AtomicU64,
    slots: Mutex<Vec<Slot>>,
    /// When the last request finished, and its timings.
    last: Mutex<Option<(Instant, Timings)>>,
}

/// How long the speeds of a finished request still count as current.
const RECENT: Duration = Duration::from_secs(3);

/// One slot's current or last request.
#[derive(Clone, Debug, Default)]
pub struct Slot {
    pub processing: bool,
    pub task: Option<u64>,
    pub request: Option<Request>,
    pub prompt: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub decoded: usize,
    pub max_tokens: usize,
    /// When the first and the latest tokens came out.
    pub first_at: Option<Instant>,
    pub last_at: Option<Instant>,
    /// Tokens in the first batch, which the prompt pass chose.
    pub first_batch: usize,
    /// Decode steps since the first batch.
    pub steps: usize,
}

impl Slot {
    /// Tokens a second since the first batch, once a step has run.
    fn decode_rate(&self) -> Option<f64> {
        let secs = self.last_at?.duration_since(self.first_at?).as_secs_f64();
        (self.steps > 0 && secs > 0.0)
            .then(|| self.decoded.saturating_sub(self.first_batch) as f64 / secs)
    }
}

/// Speeds and counts for the console.
#[derive(Debug, PartialEq)]
pub struct Live {
    /// Output tokens a second of the requests running, or of the last one
    /// if it finished just now.
    pub decode_tps: f64,
    /// Prompt tokens a second of the last request, if it finished just now.
    pub prompt_tps: f64,
    /// Tokens per decode step, over every request so far.
    pub tokens_per_pass: Option<f64>,
    /// Prompt tokens reused from the cache, over every request so far.
    pub reused_tokens: u64,
}

/// The gauges `/metrics` adds to the totals.
pub struct Load {
    pub processing: usize,
    pub deferred: usize,
}

impl Stats {
    pub fn new(slots: usize) -> Self {
        Stats {
            slots: Mutex::new(vec![Slot::default(); slots]),
            ..Stats::default()
        }
    }

    pub fn resize(&mut self, slots: usize) {
        self.slots
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .resize(slots, Slot::default());
    }

    /// Marks slot `id` busy with a new request and returns its task id.
    pub fn start(&self, id: usize, request: &Request, prompt: String, max_tokens: usize) -> u64 {
        let task = self.tasks.fetch_add(1, Ordering::Relaxed);
        self.update(id, |s| {
            *s = Slot {
                processing: true,
                task: Some(task),
                request: Some(request.clone()),
                prompt,
                max_tokens,
                ..Slot::default()
            }
        });
        task
    }

    /// Notes that slot `id` has generated `decoded` tokens so far, the
    /// newest of them in one batch.
    pub fn emitted(&self, id: usize, decoded: usize) {
        let now = Instant::now();
        self.update(id, |s| {
            if s.first_at.is_none() {
                s.first_at = Some(now);
                s.first_batch = decoded;
            } else {
                s.steps += 1;
            }
            s.last_at = Some(now);
            s.decoded = decoded;
        });
    }

    pub fn update(&self, id: usize, f: impl FnOnce(&mut Slot)) {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = slots.get_mut(id) {
            f(slot);
        }
    }

    /// Adds a finished request to the totals and frees its slot.
    pub fn finish(&self, id: usize, t: &Timings) {
        let us = |d: Duration| d.as_micros() as u64;
        self.requests.fetch_add(1, Ordering::Relaxed);
        let fresh = t.prompt_tokens.saturating_sub(t.cached_tokens) as u64;
        self.prompt_tokens.fetch_add(fresh, Ordering::Relaxed);
        self.cached_tokens
            .fetch_add(t.cached_tokens as u64, Ordering::Relaxed);
        self.prompt_us.fetch_add(us(t.prefill), Ordering::Relaxed);
        self.generated
            .fetch_add(t.generated as u64, Ordering::Relaxed);
        self.decode_us.fetch_add(us(t.decode), Ordering::Relaxed);
        self.longest
            .fetch_max((t.prompt_tokens + t.generated) as u64, Ordering::Relaxed);
        self.update(id, |s| {
            if s.steps > 0 {
                self.steps.fetch_add(s.steps as u64, Ordering::Relaxed);
                let stepped = t.generated.saturating_sub(s.first_batch) as u64;
                self.stepped.fetch_add(stepped, Ordering::Relaxed);
            }
            s.processing = false;
            s.prompt_tokens = t.prompt_tokens;
            s.cached_tokens = t.cached_tokens;
            s.decoded = t.generated;
        });
        *self.last.lock().unwrap_or_else(PoisonError::into_inner) = Some((Instant::now(), *t));
    }

    /// The speeds and counts of [`Live`] as of `now`.
    pub fn live(&self, now: Instant) -> Live {
        let running: Vec<f64> = self
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|s| s.processing)
            .filter_map(Slot::decode_rate)
            .collect();
        let last = *self.last.lock().unwrap_or_else(PoisonError::into_inner);
        let recent = last
            .filter(|(at, _)| now.saturating_duration_since(*at) < RECENT)
            .map(|(_, t)| t);
        let rate = |n: usize, d: Duration| match d.is_zero() {
            true => 0.0,
            false => n as f64 / d.as_secs_f64(),
        };
        let decode_tps = match (running.is_empty(), recent) {
            (false, _) => running.iter().sum(),
            (true, Some(t)) => rate(t.generated, t.decode),
            (true, None) => 0.0,
        };
        let steps = self.steps.load(Ordering::Relaxed);
        Live {
            decode_tps,
            prompt_tps: recent.map_or(0.0, |t| {
                rate(t.prompt_tokens.saturating_sub(t.cached_tokens), t.prefill)
            }),
            tokens_per_pass: (steps > 0)
                .then(|| self.stepped.load(Ordering::Relaxed) as f64 / steps as f64),
            reused_tokens: self.cached_tokens.load(Ordering::Relaxed),
        }
    }

    pub fn slots(&self) -> Vec<Slot> {
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The totals in Prometheus' text format, under llama-server's names.
    pub fn prometheus(&self, load: &Load) -> String {
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let secs = |a: &AtomicU64| get(a) as f64 / 1e6;
        let rate = |n: &AtomicU64, us: &AtomicU64| match get(us) {
            0 => 0.0,
            t => get(n) as f64 * 1e6 / t as f64,
        };
        let counters = [
            (
                "requests_total",
                "Requests answered",
                get(&self.requests) as f64,
            ),
            (
                "prompt_tokens_total",
                "Number of prompt tokens processed, excluding cached tokens",
                get(&self.prompt_tokens) as f64,
            ),
            (
                "prompt_tokens_cached_total",
                "Number of prompt tokens reused from the cache",
                get(&self.cached_tokens) as f64,
            ),
            (
                "prompt_seconds_total",
                "Total time spent processing prompts",
                secs(&self.prompt_us),
            ),
            (
                "tokens_predicted_total",
                "Number of generation tokens processed",
                get(&self.generated) as f64,
            ),
            (
                "tokens_predicted_seconds_total",
                "Total time spent generating tokens",
                secs(&self.decode_us),
            ),
            (
                "n_tokens_max",
                "Largest observed sequence length (prompt + generation)",
                get(&self.longest) as f64,
            ),
        ];
        let gauges = [
            (
                "prompt_tokens_seconds",
                "Average prompt throughput in tokens/s",
                rate(&self.prompt_tokens, &self.prompt_us),
            ),
            (
                "predicted_tokens_seconds",
                "Average generation throughput in tokens/s",
                rate(&self.generated, &self.decode_us),
            ),
            (
                "requests_processing",
                "Number of requests processing",
                load.processing as f64,
            ),
            (
                "requests_deferred",
                "Number of requests deferred",
                load.deferred as f64,
            ),
        ];
        let mut out = String::new();
        for (kind, items) in [("counter", &counters[..]), ("gauge", &gauges[..])] {
            for (name, help, value) in items {
                let _ = writeln!(out, "# HELP llamacpp:{name} {help}");
                let _ = writeln!(out, "# TYPE llamacpp:{name} {kind}");
                let _ = writeln!(out, "llamacpp:{name} {value}");
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_and_rates() {
        let stats = Stats::new(2);
        let req = Request {
            sampling: Default::default(),
            max_tokens: Some(8),
            stop: Vec::new(),
            grammar: None,
        };
        assert_eq!(stats.start(1, &req, "hi".into(), 8), 0);
        assert!(stats.slots()[1].processing);
        stats.finish(
            1,
            &Timings {
                prompt_tokens: 120,
                cached_tokens: 20,
                prefill: Duration::from_millis(500),
                generated: 50,
                decode: Duration::from_secs(1),
            },
        );
        let text = stats.prometheus(&Load {
            processing: 0,
            deferred: 3,
        });
        for line in [
            "llamacpp:requests_total 1\n",
            "llamacpp:prompt_tokens_total 100\n",
            "llamacpp:prompt_tokens_cached_total 20\n",
            "llamacpp:prompt_seconds_total 0.5\n",
            "llamacpp:tokens_predicted_total 50\n",
            "llamacpp:prompt_tokens_seconds 200\n",
            "llamacpp:predicted_tokens_seconds 50\n",
            "llamacpp:n_tokens_max 170\n",
            "llamacpp:requests_deferred 3\n",
            "# TYPE llamacpp:requests_processing gauge\n",
        ] {
            assert!(text.contains(line), "{line:?} not in\n{text}");
        }
        let slot = &stats.slots()[1];
        assert!(!slot.processing);
        assert_eq!((slot.decoded, slot.cached_tokens), (50, 20));
    }

    #[test]
    fn live_speeds_and_steps() {
        let stats = Stats::new(1);
        let req = Request {
            sampling: Default::default(),
            max_tokens: None,
            stop: Vec::new(),
            grammar: None,
        };
        let idle = stats.live(Instant::now());
        assert_eq!(idle.decode_tps, 0.0);
        assert_eq!(idle.tokens_per_pass, None);

        stats.start(0, &req, String::new(), 64);
        for decoded in [1, 3, 5, 6] {
            stats.emitted(0, decoded);
        }
        let first = stats.slots()[0].first_at.unwrap();
        stats.update(0, |s| s.last_at = Some(first + Duration::from_millis(500)));
        assert_eq!(stats.live(Instant::now()).decode_tps, 10.0);

        let t = Timings {
            prompt_tokens: 300,
            cached_tokens: 100,
            prefill: Duration::from_millis(400),
            generated: 6,
            decode: Duration::from_millis(600),
        };
        stats.finish(0, &t);
        let now = Instant::now();
        let live = stats.live(now);
        assert_eq!(live.decode_tps, 10.0);
        assert_eq!(live.prompt_tps, 500.0);
        assert_eq!(live.tokens_per_pass, Some(5.0 / 3.0));
        assert_eq!(live.reused_tokens, 100);

        let later = stats.live(now + RECENT);
        assert_eq!((later.decode_tps, later.prompt_tps), (0.0, 0.0));
        assert_eq!(later.tokens_per_pass, Some(5.0 / 3.0));
    }
}
