use std::rc::Rc;

use crate::batch::Batch;
use crate::context::Context;
use crate::error::{Error, Result};
use crate::gemv::GemvInput;
use crate::kernels::{arg, launch_struct, Kernels};
use crate::memory::DeviceBuffer;
use crate::module::LaunchConfig;
use crate::stream::Stream;

/// Threads of the per-stream kernels; must match STREAM_THREADS in
/// streams.cuh.
const STREAM_THREADS: u32 = 256;

/// The shape of a residual of several streams.
#[derive(Clone, Copy, Debug)]
pub struct StreamShape {
    pub count: usize,
    /// Values per stream, a multiple of 32.
    pub d: usize,
    pub eps: f32,
}

impl StreamShape {
    /// Values of all streams of a token.
    pub fn width(&self) -> usize {
        self.count * self.d
    }

    fn check(&self, rows: usize) -> Result<()> {
        if self.count == 0
            || !self.d.is_multiple_of(32)
            || u32::try_from(rows * self.width()).is_err()
        {
            return Err(Error::Shape(format!("{rows} rows of streams {self:?}")));
        }
        Ok(())
    }
}

/// The weights of a hashed n-gram input, its state's convolution ring and
/// its working buffers, as `ngram` reads them.
pub struct NgramIo<'a> {
    /// One key per stream and one value for all, per token.
    pub key: &'a DeviceBuffer<f32>,
    pub value: &'a DeviceBuffer<f32>,
    pub key_norm: &'a DeviceBuffer<f32>,
    pub query_norm: &'a DeviceBuffer<f32>,
    pub conv_norm: &'a DeviceBuffer<f32>,
    /// `taps` weights per channel of all streams, oldest input first.
    pub conv: &'a DeviceBuffer<f32>,
    pub taps: usize,
    /// Positions between two taps.
    pub dilation: usize,
    pub gated: &'a mut DeviceBuffer<f32>,
    pub normed: &'a mut DeviceBuffer<f32>,
}

/// The convolution inputs of an n-gram input at its last positions, row
/// `pos % rows` holding position `pos`.
pub struct NgramRing {
    ring: DeviceBuffer<f32>,
    rows: usize,
}

impl NgramRing {
    /// A zero ring for `width` channels reaching back `reach` positions with
    /// room for `max_tokens` more, those of a pass or run since a checkpoint.
    pub fn new(
        ctx: &Rc<Context>,
        width: usize,
        reach: usize,
        max_tokens: usize,
    ) -> Result<NgramRing> {
        let rows = reach + max_tokens;
        let mut ring = DeviceBuffer::new(ctx, rows * width)?;
        ring.zero()?;
        Ok(NgramRing { ring, rows })
    }

    pub fn size_bytes(&self) -> usize {
        4 * self.ring.len()
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Queues zeroing the ring, as in a new sequence.
    pub fn clear(&mut self, stream: &Stream) -> Result<()> {
        self.ring.zero_on(stream)
    }

    pub fn save(&self) -> Result<Vec<f32>> {
        self.ring.to_vec()
    }

    pub fn load(&mut self, ring: &[f32]) -> Result<()> {
        self.ring.copy_from(ring)
    }
}

#[repr(C)]
struct NgramArgs {
    batch: u64,
    x: u64,
    key: u64,
    value: u64,
    key_norm: u64,
    query_norm: u64,
    conv_norm: u64,
    conv: u64,
    gated: u64,
    normed: u64,
    ring: u64,
    n: u32,
    count: u32,
    d: u32,
    taps: u32,
    dilation: u32,
    ring_len: u32,
    eps: f32,
}

fn linear(n: usize) -> LaunchConfig {
    LaunchConfig::linear((n as u32).div_ceil(STREAM_THREADS), STREAM_THREADS)
}

impl Kernels {
    /// Queues, for `n` tokens of `x`, each stream normalized on its own by
    /// its part of `weight` into the first `n` inputs of `out`.
    pub fn stream_norm(
        &self,
        s: &StreamShape,
        x: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        out: &mut GemvInput,
        n: usize,
        stream: &Stream,
    ) -> Result<()> {
        s.check(n)?;
        x.check_holds(n * s.width(), "streams")?;
        weight.check_holds(s.width(), "stream norm")?;
        if out.width() != s.width() {
            return Err(Error::Shape(
                "stream norm into inputs of another width".into(),
            ));
        }
        out.check_rows(n)?;
        let (xp, wp, act, count, d) = (
            x.device_ptr(),
            weight.device_ptr(),
            out.act(),
            s.count as u32,
            s.d as u32,
        );
        let mut args = [
            arg(&xp),
            arg(&wp),
            arg(&act),
            arg(&count),
            arg(&d),
            arg(&s.eps),
        ];
        let config = LaunchConfig::linear((n * s.count) as u32, STREAM_THREADS);
        // SAFETY: matches `stream_norm(const float*, const float*, Act,
        // unsigned, unsigned, float)`; every buffer holds `n` rows of all
        // streams, as checked.
        unsafe { self.stream_norm.launch(config, stream, &mut args) }
    }

    /// Queues the low rank of `n` tokens' gates, `silu(low / count)`, into
    /// `out`, and with `inject` their streams' output weights
    /// `2 sigmoid(inject / count)` into `weights`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_low(
        &self,
        s: &StreamShape,
        low: &DeviceBuffer<f32>,
        inject: Option<&DeviceBuffer<f32>>,
        out: &mut GemvInput,
        weights: &mut DeviceBuffer<f32>,
        n: usize,
        stream: &Stream,
    ) -> Result<()> {
        let rank = out.width();
        if rank > 1024 || rank < s.count {
            return Err(Error::Shape(format!("a gate of rank {rank}")));
        }
        low.check_holds(n * rank, "stream gate")?;
        out.check_rows(n)?;
        if let Some(inject) = inject {
            inject.check_holds(n * s.count, "stream weights")?;
            weights.check_holds(n * s.count, "stream weights")?;
        }
        let (lp, ip, act, wp, rank, count) = (
            low.device_ptr(),
            inject.map_or(0, DeviceBuffer::device_ptr),
            out.act(),
            weights.device_ptr(),
            rank as u32,
            s.count as u32,
        );
        let mut args = [
            arg(&lp),
            arg(&ip),
            arg(&act),
            arg(&wp),
            arg(&rank),
            arg(&count),
        ];
        let config = LaunchConfig::linear(n as u32, rank);
        // SAFETY: matches `stream_low(const float*, const float*, Act, float*,
        // unsigned, unsigned)`; the buffers hold `n` rows, as checked.
        unsafe { self.stream_low.launch(config, stream, &mut args) }
    }

    /// Queues the block input of `n` tokens, the mean over the streams of
    /// `normed` times the sigmoid of `gate`, into `out`.
    pub fn stream_mix(
        &self,
        s: &StreamShape,
        normed: &GemvInput,
        gate: &DeviceBuffer<f32>,
        out: &mut GemvInput,
        n: usize,
        stream: &Stream,
    ) -> Result<()> {
        s.check(n)?;
        normed.check_rows(n)?;
        gate.check_holds(n * s.width(), "stream gate")?;
        out.check_rows(n)?;
        if normed.width() != s.width() || out.width() != s.d {
            return Err(Error::Shape("stream mix of other widths".into()));
        }
        let threads = (s.d as u32).min(STREAM_THREADS);
        if !s.d.is_multiple_of(threads as usize) {
            return Err(Error::Shape(format!("streams of {}", s.d)));
        }
        let (np, gp, act, count, d) = (
            normed.values().device_ptr(),
            gate.device_ptr(),
            out.act(),
            s.count as u32,
            s.d as u32,
        );
        let mut args = [arg(&np), arg(&gp), arg(&act), arg(&count), arg(&d)];
        let config = LaunchConfig {
            grid: [n as u32, d / threads, 1],
            block: [threads, 1, 1],
            shared_bytes: 0,
        };
        // SAFETY: matches `stream_mix(const float*, const float*, Act,
        // unsigned, unsigned)`; the buffers hold `n` rows, as checked.
        unsafe { self.stream_mix.launch(config, stream, &mut args) }
    }

    /// Queues `x[t, s] += weights[t, s] y[t]` for `n` tokens.
    pub fn stream_add(
        &self,
        s: &StreamShape,
        x: &mut DeviceBuffer<f32>,
        y: &DeviceBuffer<f32>,
        weights: &DeviceBuffer<f32>,
        n: usize,
        stream: &Stream,
    ) -> Result<()> {
        s.check(n)?;
        x.check_holds(n * s.width(), "streams")?;
        y.check_holds(n * s.d, "block output")?;
        weights.check_holds(n * s.count, "stream weights")?;
        let len = n * s.width();
        let (xp, yp, wp, count, d, len32) = (
            x.device_ptr(),
            y.device_ptr(),
            weights.device_ptr(),
            s.count as u32,
            s.d as u32,
            len as u32,
        );
        let mut args = [
            arg(&xp),
            arg(&yp),
            arg(&wp),
            arg(&count),
            arg(&d),
            arg(&len32),
        ];
        // SAFETY: matches `stream_add(float*, const float*, const float*,
        // unsigned, unsigned, unsigned)`; the buffers hold `n` rows.
        unsafe { self.stream_add.launch(linear(len), stream, &mut args) }
    }

    /// Queues copying each of `n` rows of `x` into every stream of `wide`.
    pub fn stream_spread(
        &self,
        s: &StreamShape,
        wide: &mut DeviceBuffer<f32>,
        x: &DeviceBuffer<f32>,
        n: usize,
        stream: &Stream,
    ) -> Result<()> {
        s.check(n)?;
        wide.check_holds(n * s.width(), "streams")?;
        x.check_holds(n * s.d, "embeddings")?;
        let len = n * s.width();
        let (wp, xp, count, d, len32) = (
            wide.device_ptr(),
            x.device_ptr(),
            s.count as u32,
            s.d as u32,
            len as u32,
        );
        let mut args = [arg(&wp), arg(&xp), arg(&count), arg(&d), arg(&len32)];
        // SAFETY: matches `stream_spread(float*, const float*, unsigned,
        // unsigned, unsigned)`; the buffers hold `n` rows.
        unsafe { self.stream_spread.launch(linear(len), stream, &mut args) }
    }

    /// Queues the hashed n-gram input of the tokens of `batch`, whose keys
    /// and values `io` holds, added to the streams `x`.
    pub fn ngram(
        &self,
        s: &StreamShape,
        io: NgramIo,
        ring: &mut NgramRing,
        x: &mut DeviceBuffer<f32>,
        batch: &Batch,
        stream: &Stream,
    ) -> Result<()> {
        let n = batch.len();
        s.check(n)?;
        let width = s.width();
        let reach = (io.taps - 1) * io.dilation;
        if io.taps == 0 || ring.rows < reach + n || ring.ring.len() != ring.rows * width {
            return Err(Error::Shape(format!(
                "an n-gram ring of {} rows for {n} tokens reaching back {reach}",
                ring.rows
            )));
        }
        for (b, len, what) in [
            (&*x, n * width, "streams"),
            (io.key, n * width, "n-gram keys"),
            (io.value, n * s.d, "n-gram values"),
            (io.key_norm, width, "n-gram norm"),
            (io.query_norm, width, "n-gram norm"),
            (io.conv_norm, width, "n-gram norm"),
            (io.conv, width * io.taps, "n-gram convolution"),
            (&*io.gated, n * width, "n-gram gates"),
            (&*io.normed, n * width, "n-gram gates"),
        ] {
            b.check_holds(len, what)?;
        }
        let args = NgramArgs {
            batch: batch.device_ptr(),
            x: x.device_ptr(),
            key: io.key.device_ptr(),
            value: io.value.device_ptr(),
            key_norm: io.key_norm.device_ptr(),
            query_norm: io.query_norm.device_ptr(),
            conv_norm: io.conv_norm.device_ptr(),
            conv: io.conv.device_ptr(),
            gated: io.gated.device_ptr(),
            normed: io.normed.device_ptr(),
            ring: ring.ring.device_ptr(),
            n: n as u32,
            count: s.count as u32,
            d: s.d as u32,
            taps: io.taps as u32,
            dilation: io.dilation as u32,
            ring_len: ring.rows as u32,
            eps: s.eps,
        };
        // SAFETY: the kernels take `NgramArgs`; every buffer holds what `n`
        // tokens of this shape touch, as checked, and ring rows wrap below
        // `ring_len`.
        unsafe {
            let gate = LaunchConfig {
                grid: [n as u32, s.count as u32, 1],
                block: [STREAM_THREADS, 1, 1],
                shared_bytes: 0,
            };
            launch_struct(&self.ngram_gate, gate, stream, &args)?;
            launch_struct(&self.ngram_conv, linear(width), stream, &args)
        }
    }
}
