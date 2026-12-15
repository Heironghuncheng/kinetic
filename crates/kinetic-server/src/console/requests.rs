//! The last requests the server finished, for the console.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::engine::Completion;

/// Requests kept; older ones are dropped.
const KEPT: usize = 200;

/// One finished request.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finished {
    /// When it finished, in milliseconds since the Unix epoch.
    pub time: u64,
    pub id: String,
    pub endpoint: &'static str,
    pub prompt: usize,
    /// Prompt tokens reused rather than run.
    pub cached: usize,
    pub output: usize,
    /// Output tokens a second while generating.
    pub tps: f64,
    /// Prompt and generation, in milliseconds.
    pub ms: f64,
}

/// The last [`KEPT`] finished requests, oldest first.
#[derive(Default)]
pub struct Requests {
    next: AtomicU64,
    kept: Mutex<VecDeque<Finished>>,
}

impl Requests {
    /// Keeps `c`, answered on `endpoint`.
    pub fn record(&self, endpoint: &'static str, c: &Completion) {
        let t = &c.timings;
        let n = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let decode = t.decode.as_secs_f64();
        self.push(Finished {
            time: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64),
            id: format!("r_{n}"),
            endpoint,
            prompt: c.prompt_tokens,
            cached: t.cached_tokens,
            output: c.completion_tokens,
            tps: if decode > 0.0 {
                t.generated as f64 / decode
            } else {
                0.0
            },
            ms: (t.prefill + t.decode).as_secs_f64() * 1e3,
        });
    }

    fn push(&self, finished: Finished) {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.len() == KEPT {
            kept.pop_front();
        }
        kept.push_back(finished);
    }

    /// The kept requests, newest first.
    pub fn newest_first(&self) -> Vec<Finished> {
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.iter().rev().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::backend::Timings;
    use crate::engine::Finish;

    fn completion(prompt: usize, cached: usize, output: usize) -> Completion {
        Completion {
            content: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            finish: Finish::Stop,
            prompt_tokens: prompt,
            completion_tokens: output,
            timings: Timings {
                prompt_tokens: prompt,
                cached_tokens: cached,
                prefill: Duration::from_millis(250),
                generated: output,
                decode: Duration::from_millis(500),
            },
            prompt_ids: Vec::new(),
            output_ids: Vec::new(),
        }
    }

    #[test]
    fn keeps_the_newest_and_drops_the_oldest() {
        let r = Requests::default();
        for i in 0..KEPT + 5 {
            r.record("chat", &completion(i + 1, 0, 1));
        }
        let kept = r.newest_first();
        assert_eq!(kept.len(), KEPT);
        assert_eq!(kept[0].id, format!("r_{}", KEPT + 5));
        assert_eq!(kept[0].prompt, KEPT + 5);
        assert_eq!(kept[KEPT - 1].id, "r_6");
    }

    #[test]
    fn one_request_as_the_console_reads_it() {
        let r = Requests::default();
        r.record("completions", &completion(120, 100, 40));
        let row = serde_json::to_value(&r.newest_first()[0]).unwrap();
        assert_eq!(row["endpoint"], "completions");
        assert_eq!(row["prompt"], 120);
        assert_eq!(row["cached"], 100);
        assert_eq!(row["output"], 40);
        assert_eq!(row["tps"], 80.0);
        assert_eq!(row["ms"], 750.0);
        assert!(row["time"].as_u64().unwrap() > 1_700_000_000_000);
    }
}
