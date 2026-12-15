//! Records of what routers choose, for experiments on expert placement;
//! built only with the `trace` feature. While a recording runs, every
//! routing on the CPU is kept in the order it happens: one entry per
//! mixture-of-experts layer per batch.

use std::sync::Mutex;

pub use super::Pick;

/// One routing: the experts each row of a batch picked, `k` per row, best
/// first, with their weights after normalization.
pub struct Routing {
    pub rows: usize,
    pub picks: Vec<Pick>,
}

struct Recording {
    routings: Vec<Routing>,
    /// For each mixture-of-experts layer in order, the experts it may pick
    /// from; a routing takes the set of its layer.
    allowed: Option<Vec<Vec<bool>>>,
}

static RECORDING: Mutex<Option<Recording>> = Mutex::new(None);

/// Starts recording. With `allowed`, each layer's router chooses only among
/// its allowed experts, as if the others did not exist: their probability
/// is zero and the weights of the picks are normalized over the rest.
pub fn start(allowed: Option<Vec<Vec<bool>>>) {
    *RECORDING.lock().unwrap() = Some(Recording {
        routings: Vec::new(),
        allowed,
    });
}

/// Stops recording and returns what was recorded.
pub fn stop() -> Vec<Routing> {
    RECORDING
        .lock()
        .unwrap()
        .take()
        .map_or_else(Vec::new, |r| r.routings)
}

/// The experts the next routing may pick from, if restricted.
pub(super) fn allowed() -> Option<Vec<bool>> {
    let guard = RECORDING.lock().unwrap();
    let r = guard.as_ref()?;
    let sets = r.allowed.as_ref()?;
    Some(sets[r.routings.len() % sets.len()].clone())
}

pub(super) fn record(rows: usize, picks: &[Pick]) {
    if let Some(r) = RECORDING.lock().unwrap().as_mut() {
        r.routings.push(Routing {
            rows,
            picks: picks.to_vec(),
        });
    }
}
