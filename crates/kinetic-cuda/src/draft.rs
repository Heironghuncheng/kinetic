use std::rc::Rc;

use crate::context::Context;
use crate::error::{Error, Result};
use crate::gemv::GemvInput;
use crate::kernels::{arg, Kernels};
use crate::memory::DeviceBuffer;
use crate::module::LaunchConfig;
use crate::stream::Stream;

/// Threads per block and most values found per row; must match draft.cuh.
const CONV_THREADS: u32 = 256;
const TOP_THREADS: u32 = 256;
pub const TOP_K_MAX: usize = 32;

/// The shape of a grouped dynamic convolution along a draft block: each of
/// `taps` taps has a base weight per channel and a correction per group of
/// `group` channels, for the input and the output side of a sublayer.
#[derive(Clone, Copy)]
pub struct BlockConv<'a> {
    /// Per side, then per tap, one weight per channel.
    pub base: &'a DeviceBuffer<f32>,
    pub taps: usize,
    pub group: usize,
}

impl BlockConv<'_> {
    fn width(&self) -> usize {
        self.base.len() / (2 * self.taps)
    }

    /// Corrections per row: per side, per tap, one per group.
    pub fn coefficients(&self) -> usize {
        2 * self.width() / self.group * self.taps
    }

    fn check(&self, x: &DeviceBuffer<f32>, coef: &DeviceBuffer<f32>, rows: usize) -> Result<()> {
        let d = self.width();
        if self.taps == 0 || self.group == 0 || d == 0 || !d.is_multiple_of(self.group) {
            return Err(Error::Shape(format!(
                "block convolution of {d} channels, {} taps, groups of {}",
                self.taps, self.group
            )));
        }
        x.check_holds(rows * d, "convolution input")?;
        coef.check_holds(rows * self.coefficients(), "convolution coefficients")
    }

    /// Queues the convolution of `rows` rows of `x` with `coef` into
    /// `out`; the output side adds to it.
    fn launch(
        &self,
        kernels: &Kernels,
        out: u64,
        (x, coef): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        rows: usize,
        output_side: bool,
        stream: &Stream,
    ) -> Result<()> {
        let (side, add) = (u32::from(output_side), u32::from(output_side));
        let d = self.width() as u32;
        let (xp, cp, bp) = (x.device_ptr(), coef.device_ptr(), self.base.device_ptr());
        let (taps, group) = (self.taps as u32, self.group as u32);
        let config = LaunchConfig {
            grid: [rows as u32, d.div_ceil(CONV_THREADS), 1],
            block: [CONV_THREADS, 1, 1],
            shared_bytes: 0,
        };
        // SAFETY: matches `block_conv(float*, const float*, const float*,
        // const float*, unsigned x5)`; the input, the output and the
        // coefficients hold `rows` rows each, as checked by the callers, and
        // the base `2 * taps * d` weights.
        unsafe {
            kernels.block_conv.launch(
                config,
                stream,
                &mut [
                    arg(&out),
                    arg(&xp),
                    arg(&cp),
                    arg(&bp),
                    arg(&d),
                    arg(&taps),
                    arg(&group),
                    arg(&side),
                    arg(&add),
                ],
            )
        }
    }
}

/// The results of [`Kernels::top_k`]: per row, `k` indices and values.
pub struct TopK {
    ids: DeviceBuffer<u32>,
    vals: DeviceBuffer<f32>,
    k: usize,
}

impl TopK {
    /// Room for the `k` best of up to `rows` rows; `k` is at most
    /// [`TOP_K_MAX`].
    pub fn new(ctx: &Rc<Context>, rows: usize, k: usize) -> Result<TopK> {
        if k == 0 || k > TOP_K_MAX {
            return Err(Error::Shape(format!("top {k}: at most {TOP_K_MAX}")));
        }
        Ok(TopK {
            ids: DeviceBuffer::new(ctx, rows * k)?,
            vals: DeviceBuffer::new(ctx, rows * k)?,
            k,
        })
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn ids(&self) -> &DeviceBuffer<u32> {
        &self.ids
    }

    pub fn vals(&self) -> &DeviceBuffer<f32> {
        &self.vals
    }
}

impl Kernels {
    /// Queues the convolution of the first `rows` rows of `x` on the input
    /// side with `coef` into `out`, quantized for the products after it.
    pub fn block_conv_input(
        &self,
        conv: BlockConv,
        x: &DeviceBuffer<f32>,
        coef: &DeviceBuffer<f32>,
        out: &mut GemvInput,
        rows: usize,
        stream: &Stream,
    ) -> Result<()> {
        conv.check(x, coef, rows)?;
        if out.width() != conv.width() {
            return Err(Error::Shape(
                "convolution into inputs of another width".into(),
            ));
        }
        out.check_rows(rows)?;
        let ptr = out.values().device_ptr();
        conv.launch(self, ptr, (x, coef), rows, false, stream)?;
        out.quantize(self, rows, stream)
    }

    /// Queues `sum += conv(x)` for the first `rows` rows of `x`, on the
    /// output side with `coef`.
    pub fn block_conv_add(
        &self,
        conv: BlockConv,
        x: &DeviceBuffer<f32>,
        coef: &DeviceBuffer<f32>,
        sum: &mut DeviceBuffer<f32>,
        rows: usize,
        stream: &Stream,
    ) -> Result<()> {
        conv.check(x, coef, rows)?;
        sum.check_holds(rows * conv.width(), "convolution sum")?;
        conv.launch(self, sum.device_ptr(), (x, coef), rows, true, stream)
    }

    /// Queues, for each of the first `rows` rows of `len` values of `x`,
    /// its [`TopK::k`] largest values and their indices into `out`, largest
    /// first, the lower index first among equals.
    pub fn top_k(
        &self,
        x: &DeviceBuffer<f32>,
        len: usize,
        rows: usize,
        out: &mut TopK,
        stream: &Stream,
    ) -> Result<()> {
        let k = out.k;
        if k > len || u32::try_from(len).is_err() {
            return Err(Error::Shape(format!("top {k} of {len} values")));
        }
        x.check_holds(rows * len, "top-k input")?;
        out.ids.check_holds(rows * k, "top-k indices")?;
        let (xp, n, kk) = (x.device_ptr(), len as u32, k as u32);
        let (ip, vp) = (out.ids.device_ptr(), out.vals.device_ptr());
        // SAFETY: matches `row_top_k(const float*, unsigned, unsigned,
        // unsigned*, float*)`; it reads `rows * len` values and writes `rows
        // * k` of each output, all checked, and keeps at most TOP_MAX per
        // thread, which `k` does not pass.
        unsafe {
            self.row_top_k.launch(
                LaunchConfig::linear(rows as u32, TOP_THREADS),
                stream,
                &mut [arg(&xp), arg(&n), arg(&kk), arg(&ip), arg(&vp)],
            )
        }
    }
}
