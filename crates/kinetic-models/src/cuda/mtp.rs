use std::cell::RefCell;

use kinetic_cuda::{Argmax, DeviceBuffer, DeviceMatrix, Flow, GemvInput, RmsNorm, MAX_BATCH};

use super::host::clear_layer;
use super::layer::CudaLayer;
use super::scratch::{Spare, Work};
use super::tensor::Part;
use super::{batches, cuda_error, shape, CudaModel, Embeddings, Gpu};
use crate::mtp::Mtp;
use crate::speculative::argmax;
use crate::{LoadError, MtpState};

/// The prediction block on the device; see [`Mtp`].
pub(super) struct CudaMtp {
    eh_proj: DeviceMatrix,
    embd_norm: DeviceBuffer<f32>,
    hidden_norm: DeviceBuffer<f32>,
    layer: CudaLayer,
    head_norm: DeviceBuffer<f32>,
    /// Full prefill buffers shared by every state, unless states keep their
    /// own.
    pub spare: Option<RefCell<Spare>>,
}

impl CudaMtp {
    pub fn upload(gpu: &Gpu, m: &Mtp, eps: f32) -> Result<CudaMtp, LoadError> {
        let vector = |v: &[f32]| gpu.vector(v).map_err(cuda_error);
        Ok(CudaMtp {
            eh_proj: gpu.matrix(&m.eh_proj).map_err(cuda_error)?,
            embd_norm: vector(&m.embd_norm)?,
            hidden_norm: vector(&m.hidden_norm)?,
            layer: CudaLayer::upload(gpu, &m.layer, None, eps, Part::WHOLE)?,
            head_norm: vector(&m.head_norm)?,
            spare: None,
        })
    }

    pub fn size_bytes(&self) -> usize {
        self.eh_proj.size_bytes() + self.layer.size_bytes()
    }
}

/// The cache of a model's prediction block, one entry per position fed: on
/// the device, or on the host for a block the device does not hold.
pub struct CudaMtpState(Block);

enum Block {
    Device(Box<DeviceMtpState>),
    Host(Box<HostMtpState>),
}

/// A block run on the host, whose drafts the device's output head scores
/// when it can.
struct HostMtpState {
    state: MtpState,
    head: Option<DraftHead>,
}

struct DraftHead {
    h: GemvInput,
    logits: DeviceBuffer<f32>,
    greedy: Argmax,
}

struct DeviceMtpState {
    len: usize,
    checkpoint: Option<usize>,
    work: Work,
    hidden: DeviceBuffer<f32>,
}

impl CudaMtpState {
    /// Number of positions fed so far.
    pub fn len(&self) -> usize {
        match &self.0 {
            Block::Device(s) => s.len,
            Block::Host(s) => s.state.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl CudaModel<'_> {
    /// Whether the model has a prediction block.
    pub fn has_mtp(&self) -> bool {
        self.host.has_mtp()
    }

    /// Whether the model's prediction block runs on the host.
    pub fn mtp_on_host(&self) -> bool {
        self.mtp.is_none() && self.host.has_mtp()
    }

    /// A state for feeding the prediction block as many positions as a
    /// sequence holds, or `None` if the model has none. A block the device
    /// does not hold runs on the host.
    pub fn new_mtp_state(&self) -> kinetic_cuda::Result<Option<CudaMtpState>> {
        let Some(mtp) = &self.mtp else {
            let Some(state) = self.host.new_mtp_state() else {
                return Ok(None);
            };
            let head = self.draft_head()?;
            let host = HostMtpState { state, head };
            return Ok(Some(CudaMtpState(Block::Host(Box::new(host)))));
        };
        let rows = match mtp.spare {
            Some(_) => MAX_BATCH,
            None => self.batch_rows(),
        };
        let Some(work) = self.new_mtp_work(rows)? else {
            return Ok(None);
        };
        Ok(Some(CudaMtpState(Block::Device(Box::new(
            DeviceMtpState {
                len: 0,
                checkpoint: None,
                work,
                hidden: DeviceBuffer::new(&self.gpu.ctx, self.batch_rows() * self.n_embd)?,
            },
        )))))
    }

    pub(super) fn new_mtp_work(&self, rows: usize) -> kinetic_cuda::Result<Option<Work>> {
        let Some(mtp) = &self.mtp else {
            return Ok(None);
        };
        let (d, vocab) = (self.n_embd, self.n_vocab());
        let layers = [&mtp.layer];
        Work::new(
            &self.gpu,
            &layers,
            d,
            self.context,
            rows,
            vocab,
            2 * d,
            self.folded,
        )
        .map(Some)
    }

    /// Empties `state` for a new sequence in the same buffers, which saves
    /// the ~10 ms of freeing and allocating them on Windows.
    pub fn clear_mtp_state(&self, state: &mut CudaMtpState) -> kinetic_cuda::Result<()> {
        let state = match &mut state.0 {
            Block::Device(s) => s,
            Block::Host(s) => {
                s.state = self.host.new_mtp_state().expect("a prediction block");
                return Ok(());
            }
        };
        state.len = 0;
        state.checkpoint = None;
        let stream = &self.gpu.stream;
        state
            .work
            .layers
            .iter_mut()
            .try_for_each(|s| clear_layer(s, stream))
    }

    /// Feeds the prediction block one entry per row: the hidden row at a
    /// position and the token that followed it. Returns the block's row
    /// after the last one, starting with its output normalized for the
    /// output head. See [`Model::mtp_forward`](crate::Model::mtp_forward).
    ///
    /// Panics if the model has no prediction block.
    pub fn mtp_forward(
        &self,
        state: &mut CudaMtpState,
        hidden: &[f32],
        tokens: &[u32],
    ) -> kinetic_cuda::Result<Vec<f32>> {
        let state = match &mut state.0 {
            Block::Device(s) => s,
            Block::Host(s) => return Ok(self.host.mtp_forward(&mut s.state, hidden, tokens)),
        };
        let mtp = self.mtp.as_ref().expect("model has no prediction block");
        let Some(spare) = mtp.spare.as_ref().filter(|_| tokens.len() > MAX_BATCH) else {
            return self.mtp_rows(state, hidden, tokens);
        };
        let mut spare = spare.borrow_mut();
        spare.swap(&mut state.work);
        let out = self.mtp_rows(state, hidden, tokens);
        spare.swap(&mut state.work);
        out
    }

    fn mtp_rows(
        &self,
        state: &mut DeviceMtpState,
        hidden: &[f32],
        tokens: &[u32],
    ) -> kinetic_cuda::Result<Vec<f32>> {
        let mtp = self.mtp.as_ref().expect("model has no prediction block");
        let d = self.n_embd;
        assert_eq!(hidden.len(), tokens.len() * d);
        self.check_tokens(tokens)?;
        let (k, stream) = (&self.gpu.kernels, &self.gpu.stream);
        let mut last = vec![0.0; d];
        let mut done = 0;
        for tokens in batches(
            tokens,
            state.len,
            state.checkpoint.is_none(),
            self.batch_rows(),
        ) {
            let n = tokens.len();
            let hidden = &hidden[done * d..][..n * d];
            done += n;
            let flow = match state.checkpoint {
                None => Flow::Commit,
                Some(start) => Flow::Record {
                    first: state.len - start,
                },
            };
            let w = &mut state.work;
            w.batch.set(state.len, tokens, stream)?;
            state.hidden.copy_range_from(0, hidden)?;
            self.embed_rows(&w.batch, tokens, &mut w.scratch.x)?;
            let s = &mut w.scratch;
            let joined = s
                .joined
                .as_mut()
                .expect("prediction scratch has a joined input");
            let norm = |weight| RmsNorm {
                weight,
                eps: self.eps,
            };
            k.rms_norm(&s.x, norm(&mtp.embd_norm), joined, 0, n, stream)?;
            k.rms_norm(&state.hidden, norm(&mtp.hidden_norm), joined, d, n, stream)?;
            k.gemv_rows(&mtp.eh_proj, d, joined, 0..n, &mut s.x, stream)?;
            mtp.layer.input(&self.gpu, &s.x, &mut s.h, n)?;
            mtp.layer.forward(
                &self.gpu,
                s,
                &mut w.layers[0],
                flow,
                &w.batch,
                Some(&mtp.head_norm),
                None,
            )?;
            state.len += n;
            s.h.values().copy_range_to((n - 1) * d, &mut last)?;
        }
        Ok(last)
    }

    /// The greedy token of the output head restricted to its first `vocab`
    /// rows, for a row from [`CudaModel::mtp_forward`].
    pub fn draft_token(
        &self,
        state: &mut CudaMtpState,
        hidden: &[f32],
        vocab: usize,
    ) -> kinetic_cuda::Result<u32> {
        let hidden = &hidden[..self.n_embd];
        let (k, stream) = (&self.gpu.kernels, &self.gpu.stream);
        let rows = vocab.min(self.n_vocab());
        let (h, logits, greedy) = match &mut state.0 {
            Block::Device(s) => {
                let s = &mut s.work.scratch;
                s.h.upload(k, hidden, stream)?;
                let h = match &self.head_folding {
                    Some(f) => f.fold(&self.gpu, &s.h, &mut s.folded, 1)?,
                    None => &s.h,
                };
                (h, &mut s.logits, &mut s.greedy)
            }
            Block::Host(s) => match &mut s.head {
                Some(head) => {
                    head.h.upload(k, hidden, stream)?;
                    (&head.h, &mut head.logits, &mut head.greedy)
                }
                None => return Ok(argmax(&self.host.draft_logits(hidden, vocab))),
            },
        };
        k.gemv_rows(self.head(), rows, h, 0..1, logits, stream)?;
        k.argmax(logits, rows, 1, greedy, stream)?;
        let mut token = [0];
        greedy.best().copy_range_to(0, &mut token)?;
        Ok(token[0])
    }

    /// Buffers for scoring drafts with the output head on the device, or
    /// `None` where it is folded or shares a table left on the host.
    fn draft_head(&self) -> kinetic_cuda::Result<Option<DraftHead>> {
        let on_device = self.output.is_some() || matches!(self.embd, Embeddings::Device(_));
        if self.head_folding.is_some() || !on_device {
            return Ok(None);
        }
        let (ctx, vocab) = (&self.gpu.ctx, self.n_vocab());
        Ok(Some(DraftHead {
            h: GemvInput::batch(ctx, self.n_embd, 1)?,
            logits: DeviceBuffer::new(ctx, vocab)?,
            greedy: Argmax::new(ctx, 1, vocab)?,
        }))
    }

    pub fn mtp_checkpoint(&self, state: &mut CudaMtpState) -> kinetic_cuda::Result<()> {
        match &mut state.0 {
            Block::Host(s) => self.host.mtp_checkpoint(&mut s.state),
            Block::Device(s) => {
                if let Some(start) = s.checkpoint {
                    let fed = s.len - start;
                    self.device_rollback(s, fed, fed)?;
                }
                s.checkpoint = Some(s.len);
            }
        }
        Ok(())
    }

    /// Drops every entry fed since the last [`CudaModel::mtp_checkpoint`]
    /// after the first `keep`; `fed` entries were fed since.
    pub fn mtp_rollback(
        &self,
        state: &mut CudaMtpState,
        fed: usize,
        keep: usize,
    ) -> kinetic_cuda::Result<()> {
        match &mut state.0 {
            Block::Host(s) => {
                self.host.mtp_rollback(&mut s.state, fed, keep);
                Ok(())
            }
            Block::Device(s) => self.device_rollback(s, fed, keep),
        }
    }

    fn device_rollback(
        &self,
        state: &mut DeviceMtpState,
        fed: usize,
        keep: usize,
    ) -> kinetic_cuda::Result<()> {
        let mtp = self.mtp.as_ref().expect("model has no prediction block");
        let start = state
            .checkpoint
            .take()
            .expect("rollback without a checkpoint");
        if start + fed != state.len || keep > fed {
            return Err(shape(format!(
                "rollback of {fed} entries keeping {keep} after feeding {}",
                state.len - start
            )));
        }
        mtp.layer
            .replay(&self.gpu, &mut state.work.layers[0], keep)?;
        state.len = start + keep;
        Ok(())
    }
}
