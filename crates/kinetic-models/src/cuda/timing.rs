//! Device time of the parts of sparse attention layers in prompt passes,
//! kept when `KINETIC_SPARSE_TIMES` is set: each pass then waits for its
//! layers, so this is for measuring, not for serving.

use std::sync::{Mutex, OnceLock};

use kinetic_cuda::Event;

use super::Gpu;

/// Seconds the sparse layers spent in each part since the last
/// [`take_sparse_times`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SparseTimes {
    /// Scoring blocks and choosing those each token keeps.
    pub index: f64,
    /// Attention over the kept blocks, with any copies XLC-1 makes first.
    pub attention: f64,
    /// The projections in and out.
    pub projections: f64,
}

static TIMES: Mutex<SparseTimes> = Mutex::new(SparseTimes {
    index: 0.0,
    attention: 0.0,
    projections: 0.0,
});

/// The times kept so far, which start over.
pub fn take_sparse_times() -> SparseTimes {
    std::mem::take(&mut *TIMES.lock().unwrap_or_else(|e| e.into_inner()))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KINETIC_SPARSE_TIMES").is_some())
}

/// Marks between the parts of one layer's pass.
pub(super) struct Marks(Vec<Event>);

impl Marks {
    /// Marks for a pass, or none while a graph records it.
    pub fn start(gpu: &Gpu) -> Option<Marks> {
        if !enabled() || kinetic_cuda::capturing() {
            return None;
        }
        let mut marks = Marks(Vec::with_capacity(5));
        marks.mark(gpu).ok()?;
        Some(marks)
    }

    pub fn mark(&mut self, gpu: &Gpu) -> kinetic_cuda::Result<()> {
        let event = Event::new(&gpu.ctx)?;
        event.record(&gpu.stream)?;
        self.0.push(event);
        Ok(())
    }

    /// Adds the spans between the five marks of a pass: projection in,
    /// indexer, attention, projection out.
    pub fn finish(self) -> kinetic_cuda::Result<()> {
        let [start, projected, indexed, mixed, end] = &self.0[..] else {
            return Ok(());
        };
        end.synchronize()?;
        let s = |a: &Event, b: &Event| a.elapsed_ms(b).map(|ms| f64::from(ms) / 1e3);
        let mut t = TIMES.lock().unwrap_or_else(|e| e.into_inner());
        t.projections += s(start, projected)? + s(mixed, end)?;
        t.index += s(projected, indexed)?;
        t.attention += s(indexed, mixed)?;
        Ok(())
    }
}
