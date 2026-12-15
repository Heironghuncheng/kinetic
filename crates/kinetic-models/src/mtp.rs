//! The multi-token prediction block some models ship beside their layers,
//! which speculative decoding drafts with.

use kinetic_cpu::{matmul, pool, rms_norm};
use kinetic_quant::Matrix;

use crate::blocks::{MixerState, StreamMix, Streams};
use crate::model::{Layer, Model};

/// A multi-token prediction block: from the final hidden state at one
/// position and the token after it, it predicts the token after that.
pub(crate) struct Mtp<'a> {
    /// Projects the normalized token embedding followed by the normalized
    /// hidden state down to one hidden state.
    pub eh_proj: Matrix<'a>,
    pub embd_norm: Vec<f32>,
    /// With [`Mtp::streams`], the weights of every stream, each normalized
    /// on its own.
    pub hidden_norm: Vec<f32>,
    pub layer: Layer<'a>,
    /// Empty with [`Mtp::streams`], whose head mix is the norm.
    pub head_norm: Vec<f32>,
    pub streams: Option<MtpStreams<'a>>,
}

/// A block over the residual of several streams its model keeps: it reads
/// the streams after the model's last layer, projects each, beside the
/// token's embedding, to a stream of its own, and runs its layer on those
/// the way the model runs one of its own.
pub(crate) struct MtpStreams<'a> {
    pub mixes: [StreamMix<'a>; 2],
    pub head: StreamMix<'a>,
}

/// The cache of a model's prediction block, one entry per position fed.
pub struct MtpState {
    len: usize,
    cache: MixerState,
}

impl MtpState {
    /// Number of positions fed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Model<'_> {
    /// Whether the model has a prediction block.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Values at the end of every row of [`crate::Forward::hidden`] that
    /// only the prediction block reads: the model's streams after its last
    /// layer, when the block reads them, or else none.
    pub fn mtp_streams_width(&self) -> usize {
        match (&self.mtp, &self.streams) {
            (
                Some(Mtp {
                    streams: Some(_), ..
                }),
                Some(s),
            ) => s.count * self.n_embd,
            _ => 0,
        }
    }

    pub fn new_mtp_state(&self) -> Option<MtpState> {
        let mtp = self.mtp.as_ref()?;
        Some(MtpState {
            len: 0,
            cache: mtp.layer.mixer.new_state(),
        })
    }

    /// Feeds the prediction block one entry per token: a row of hidden
    /// states at a position, as [`crate::Forward::hidden`] holds them, and
    /// the token that followed it. Returns the block's row after the last
    /// token, laid out the same way and starting with its output normalized
    /// for the output head; pass that to [`Model::draft_logits`] for a
    /// prediction or the whole row back in here to chain the block.
    ///
    /// Panics if the model has no prediction block.
    pub fn mtp_forward(&self, state: &mut MtpState, hidden: &[f32], tokens: &[u32]) -> Vec<f32> {
        let mtp = self.mtp.as_ref().expect("model has no prediction block");
        let (d, n) = (self.n_embd, tokens.len());
        let row = hidden.len() / n;
        assert!(
            row >= d && hidden.len() == n * row,
            "a hidden row per token"
        );
        let mut e = self.embed(tokens);
        self.norm_rows(&mut e, &mtp.embd_norm);
        if let (Some(own), Some(streams)) = (&mtp.streams, &self.streams) {
            return self.mtp_streams(mtp, own, streams, state, hidden, &e);
        }
        let mut h: Vec<f32> = hidden
            .chunks_exact(row)
            .flat_map(|r| &r[..d])
            .copied()
            .collect();
        self.norm_rows(&mut h, &mtp.hidden_norm);
        let joined: Vec<f32> = e
            .chunks_exact(d)
            .zip(h.chunks_exact(d))
            .flat_map(|(e, h)| e.iter().chain(h))
            .copied()
            .collect();
        let mut x = vec![0.0; n * d];
        matmul(&mtp.eh_proj, &joined, &mut x);

        mtp.layer
            .forward(&mut x, self.eps, state.len, None, None, &mut state.cache);
        state.len += n;

        let mut last = x.split_off((n - 1) * d);
        rms_norm(&mut last, &mtp.head_norm, self.eps);
        last
    }

    /// [`Model::mtp_forward`] for a block over the model's `streams`, with
    /// the normalized embeddings `e` of the tokens.
    fn mtp_streams(
        &self,
        mtp: &Mtp,
        own: &MtpStreams,
        streams: &Streams,
        state: &mut MtpState,
        hidden: &[f32],
        e: &[f32],
    ) -> Vec<f32> {
        let (d, count) = (self.n_embd, streams.count);
        let (width, n) = (count * d, e.len() / d);
        let row = hidden.len() / n;
        let mut h: Vec<f32> = hidden
            .chunks_exact(row)
            .flat_map(|r| &r[row - width..])
            .copied()
            .collect();
        pool::for_each_chunk(&mut h, d, |i, s| {
            rms_norm(s, &mtp.hidden_norm[i % count * d..][..d], self.eps)
        });
        let joined: Vec<f32> = h
            .chunks_exact(d)
            .enumerate()
            .flat_map(|(i, h)| e[i / count * d..][..d].iter().chain(h))
            .copied()
            .collect();
        let mut wide = vec![0.0; n * width];
        matmul(&mtp.eh_proj, &joined, &mut wide);
        streams.layer(
            &own.mixes,
            &mtp.layer,
            &mut wide,
            state.len,
            None,
            None,
            &mut state.cache,
        );
        state.len += n;

        let last = &wide[(n - 1) * width..];
        let mut out = streams.head_with(&own.head, last);
        out.extend_from_slice(last);
        out
    }

    /// Output-head logits for only the first `vocab` tokens. Byte-pair
    /// vocabularies put their most frequent merges first, so this is a
    /// cheap, approximate head for drafts, which never need to be exact.
    pub fn draft_logits(&self, hidden: &[f32], vocab: usize) -> Vec<f32> {
        let head = self.output.top_rows(vocab);
        let hidden = self.head_input(hidden);
        let mut logits = vec![0.0; hidden.len() / self.n_embd * head.rows];
        matmul(&head, &hidden, &mut logits);
        logits
    }

    pub fn mtp_checkpoint(&self, state: &mut MtpState) {
        state.cache.checkpoint();
    }

    /// Drops every entry fed since the last [`Model::mtp_checkpoint`] after
    /// the first `keep`.
    pub fn mtp_rollback(&self, state: &mut MtpState, fed: usize, keep: usize) {
        let mtp = self.mtp.as_ref().expect("model has no prediction block");
        mtp.layer
            .mixer
            .rollback(&mut state.cache, &Vec::from_iter(0..keep));
        state.len -= fed - keep;
    }
}
