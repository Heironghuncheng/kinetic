use std::cell::Cell;
use std::ffi::c_uint;
use std::ptr;
use std::rc::Rc;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::context::Context;
use crate::driver::{CuGraph, CuGraphExec};
use crate::error::Result;
use crate::stream::Stream;

/// CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: only this thread's calls may not
/// interfere with the capture.
const CAPTURE_THREAD_LOCAL: c_uint = 1;

/// Held to record a graph, and shared by calls on the legacy default
/// stream. Such a call joins every blocking stream of its context, the
/// primary context every thread of the process shares, and the driver
/// refuses it while another thread records one of them.
static RECORDING: RwLock<()> = RwLock::new(());

thread_local! {
    /// Whether this thread holds [`RECORDING`] to record.
    static RECORDS: Cell<bool> = const { Cell::new(false) };
}

/// Holds other threads' recordings off while a call on the legacy stream
/// runs. A thread that is recording takes nothing: the driver refuses its
/// own call either way.
pub(crate) fn legacy_call() -> Option<RwLockReadGuard<'static, ()>> {
    (!RECORDS.get()).then(|| RECORDING.read().unwrap_or_else(PoisonError::into_inner))
}

/// [`RECORDING`] taken by this thread while it records.
struct Recording(Option<RwLockWriteGuard<'static, ()>>);

impl Recording {
    fn begin() -> Recording {
        let nested = RECORDS.replace(true);
        Recording((!nested).then(|| RECORDING.write().unwrap_or_else(PoisonError::into_inner)))
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if self.0.is_some() {
            RECORDS.set(false);
        }
    }
}

/// Whether this thread is recording a graph, so that work it queues does
/// not run now.
pub fn capturing() -> bool {
    RECORDS.get()
}

/// Recorded stream work that replays with one launch, cutting the launch
/// cost of many small kernels.
pub struct Graph {
    exec: CuGraphExec,
    ctx: Rc<Context>,
}

impl Stream {
    /// Records the kernels `record` queues on this stream into a graph
    /// instead of running them. Only kernel launches, copies to page-locked
    /// memory and event records and waits, which also bring other streams'
    /// work into the graph, may be queued while recording.
    pub fn capture(&self, record: impl FnOnce() -> Result<()>) -> Result<Graph> {
        let ctx = self.context().clone();
        let api = ctx.enter()?;
        let _recording = Recording::begin();
        // SAFETY: the stream is live and not being captured.
        api.check("cuStreamBeginCapture", unsafe {
            (api.stream_begin_capture)(self.raw(), CAPTURE_THREAD_LOCAL)
        })?;
        let recorded = record();
        let mut graph: CuGraph = ptr::null_mut();
        // SAFETY: ends the capture begun above, whatever `record` did.
        let ended = api.check("cuStreamEndCapture", unsafe {
            (api.stream_end_capture)(self.raw(), &mut graph)
        });
        let graph = OwnedGraph {
            raw: graph,
            ctx: &ctx,
        };
        recorded?;
        ended?;
        let mut exec = ptr::null_mut();
        // SAFETY: `graph` is a complete graph; flags 0 is the default.
        api.check("cuGraphInstantiate", unsafe {
            (api.graph_instantiate)(&mut exec, graph.raw, 0)
        })?;
        Ok(Graph {
            exec,
            ctx: ctx.clone(),
        })
    }
}

impl Graph {
    /// Queues the recorded work on `stream`.
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        let api = self.ctx.enter()?;
        // SAFETY: both handles are live; the buffers the work uses are kept
        // alive by its owner.
        api.check("cuGraphLaunch", unsafe {
            (api.graph_launch)(self.exec, stream.raw())
        })
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Ok(api) = self.ctx.enter() {
            // SAFETY: `exec` is live and destroyed once; launched work still completes.
            unsafe { (api.graph_exec_destroy)(self.exec) };
        }
    }
}

/// The template a capture produces, freed once instantiated.
struct OwnedGraph<'a> {
    raw: CuGraph,
    ctx: &'a Rc<Context>,
}

impl Drop for OwnedGraph<'_> {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        if let Ok(api) = self.ctx.enter() {
            // SAFETY: `raw` came from cuStreamEndCapture and is destroyed once.
            unsafe { (api.graph_destroy)(self.raw) };
        }
    }
}
