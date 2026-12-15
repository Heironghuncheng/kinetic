//! Synchronous copies on one thread while another records graphs.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Barrier;

use kinetic_cuda::DeviceBuffer;

const LEN: usize = 1 << 16;

/// Sets its flag when dropped, also by a panic.
struct Done<'a>(&'a AtomicBool);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Every thread shares the primary context, and a synchronous copy joins
/// its blocking streams; the copy waits for another thread's recording
/// instead of failing with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT.
#[test]
fn copies_wait_for_another_threads_recording() {
    if common::gpu().is_none() {
        return;
    }
    let done = AtomicBool::new(false);
    let start = Barrier::new(2);
    std::thread::scope(|scope| {
        let recorder = scope.spawn(|| {
            let gpu = common::gpu().unwrap();
            let mut buf = DeviceBuffer::<f32>::new(&gpu.ctx, LEN).unwrap();
            start.wait();
            let mut graphs = 0;
            while !done.load(Ordering::Acquire) {
                gpu.stream
                    .capture(|| (0..64).try_for_each(|_| buf.zero_on(&gpu.stream)))
                    .unwrap();
                graphs += 1;
            }
            graphs
        });
        let copying = Done(&done);
        let gpu = common::gpu().unwrap();
        let buf = DeviceBuffer::<f32>::from_slice(&gpu.ctx, &[1.0; LEN]).unwrap();
        let mut out = vec![0.0; LEN];
        start.wait();
        for _ in 0..2000 {
            buf.copy_to(&mut out).unwrap();
        }
        assert!(out.iter().all(|&x| x == 1.0));
        drop(copying);
        assert!(recorder.join().unwrap() > 0);
    });
}
