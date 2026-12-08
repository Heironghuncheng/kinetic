use kinetic_cuda::{Batch, DeviceBuffer, DeviceMatrix, GemvInput, NgramIo, NgramRing, StreamShape};
use kinetic_quant::dequantize_row;

use super::{cuda_error, Gpu};
use crate::blocks::NgramInput;
use crate::LoadError;

/// Hashed n-gram inputs on the device; see [`NgramInput`]. The host hashes
/// each token's n-grams and reads their rows of the table, which stays in
/// the model file; the device runs the rest.
pub(super) struct CudaNgram {
    key: DeviceMatrix,
    value: DeviceMatrix,
    key_norm: DeviceBuffer<f32>,
    query_norm: DeviceBuffer<f32>,
    conv_norm: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    taps: usize,
    dilation: usize,
    /// Tokens an n-gram spans, the token's own counted.
    context: usize,
}

/// A sequence's tokens so far, its convolution ring and the buffers of a
/// pass of up to its rows.
pub(super) struct NgramState {
    /// Every token run, by position.
    pub tokens: Vec<u32>,
    pub ring: NgramRing,
    /// The table rows of a pass's tokens, side by side, as the host read
    /// them, and as the projections' input.
    table: DeviceBuffer<f32>,
    rows: GemvInput,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    normed: DeviceBuffer<f32>,
}

impl NgramState {
    pub fn size_bytes(&self) -> usize {
        let f32s = [
            &self.table,
            &self.key,
            &self.value,
            &self.gated,
            &self.normed,
        ];
        self.ring.size_bytes()
            + 4 * f32s.iter().map(|b| b.len()).sum::<usize>()
            + super::network::gemv_bytes(&self.rows)
    }
}

impl CudaNgram {
    pub fn upload(gpu: &Gpu, g: &NgramInput) -> Result<CudaNgram, LoadError> {
        let vector = |v: &[f32]| gpu.vector(v).map_err(cuda_error);
        Ok(CudaNgram {
            key: gpu.exact_matrix(&g.key).map_err(cuda_error)?,
            value: gpu.exact_matrix(&g.value).map_err(cuda_error)?,
            key_norm: vector(&g.key_norm)?,
            query_norm: vector(&g.query_norm)?,
            conv_norm: vector(&g.conv_norm)?,
            conv: vector(&g.conv)?,
            taps: g.taps,
            dilation: g.dilation,
            context: g.hash.n,
        })
    }

    pub fn size_bytes(&self) -> usize {
        self.key.size_bytes() + self.value.size_bytes() + 4 * self.conv.len()
    }

    pub fn context(&self) -> usize {
        self.context
    }

    /// Past positions the convolution reads.
    pub fn back(&self) -> usize {
        (self.taps - 1) * self.dilation
    }

    /// Channels of the convolution, and its window counting the token.
    pub fn conv(&self) -> (usize, usize) {
        (self.key.rows(), self.back() + 1)
    }

    pub fn new_state(&self, gpu: &Gpu, rows: usize) -> kinetic_cuda::Result<NgramState> {
        let width = self.key.rows();
        let f32s = |len: usize| DeviceBuffer::<f32>::new(&gpu.ctx, rows * len);
        Ok(NgramState {
            tokens: Vec::new(),
            ring: NgramRing::new(&gpu.ctx, width, self.back(), rows)?,
            table: f32s(self.key.cols())?,
            rows: GemvInput::batch(&gpu.ctx, self.key.cols(), rows)?,
            key: f32s(width)?,
            value: f32s(self.value.rows())?,
            gated: f32s(width)?,
            normed: f32s(width)?,
        })
    }

    /// Copies the table rows of `tokens`, the first at `pos`, to the device,
    /// after the work queued so far; `host` hashes them and reads the table.
    pub fn read_table(
        &self,
        host: &NgramInput,
        state: &mut NgramState,
        pos: usize,
        tokens: &[u32],
    ) -> kinetic_cuda::Result<()> {
        state.tokens.truncate(pos);
        state.tokens.extend_from_slice(tokens);
        state
            .table
            .copy_range_from(0, &table_rows(host, &state.tokens, pos))
    }

    /// Queues the input of the tokens of `batch`, whose table rows
    /// [`CudaNgram::read_table`] copied, added to the streams `x`.
    pub fn queue(
        &self,
        gpu: &Gpu,
        shape: &StreamShape,
        state: &mut NgramState,
        x: &mut DeviceBuffer<f32>,
        batch: &Batch,
    ) -> kinetic_cuda::Result<()> {
        let (k, stream) = (&gpu.kernels, &gpu.stream);
        let n = batch.len();
        k.input_rows(&state.table, &mut state.rows, n, stream)?;
        k.gemv_rows(
            &self.key,
            self.key.rows(),
            &state.rows,
            0..n,
            &mut state.key,
            stream,
        )?;
        k.gemv_rows(
            &self.value,
            self.value.rows(),
            &state.rows,
            0..n,
            &mut state.value,
            stream,
        )?;
        let io = NgramIo {
            key: &state.key,
            value: &state.value,
            key_norm: &self.key_norm,
            query_norm: &self.query_norm,
            conv_norm: &self.conv_norm,
            conv: &self.conv,
            taps: self.taps,
            dilation: self.dilation,
            gated: &mut state.gated,
            normed: &mut state.normed,
        };
        k.ngram(shape, io, &mut state.ring, x, batch, stream)
    }
}

/// The table rows the tokens of `all` from position `from` on pick, side by
/// side, as [`NgramInput::forward`] reads them.
fn table_rows(host: &NgramInput, all: &[u32], from: usize) -> Vec<f32> {
    let head_dim = host.table.cols;
    let mut out = Vec::new();
    for pos in from..all.len() {
        let context: Vec<Option<u32>> = (0..host.hash.n)
            .map(|back| pos.checked_sub(back).map(|p| all[p]))
            .collect();
        for row in host.hash.rows(&context) {
            let at = out.len();
            out.resize(at + head_dim, 0.0);
            dequantize_row(host.table.ty, host.table.data, row as usize, &mut out[at..])
                .expect("n-gram table type");
        }
    }
    out
}
