//! DFlash2, the block drafter of RadixArk's Qwen4 drafts (method and
//! reference implementation: SGLang and SpecForge). A few causal layers
//! read hidden states of the target after some of its layers and propose
//! the tokens after an anchor in one pass: the anchor's embedding followed
//! by mask embeddings. Each layer wraps its attention and its feed-forward
//! in short convolutions along the block. The target's own head gives each
//! row its best few tokens and a selector walks a path through them.
//!
//! Every committed position leaves, in each layer, keys and values projected
//! from a fused projection of the target's hidden states there; the block's
//! rows attend to the latest window of those and to the rows before them.

pub(crate) mod conv;
mod selector;

use kinetic_cpu::{matmul, matmul_many, pool, rms_norm};
use kinetic_gguf::TensorSource;
use kinetic_quant::Matrix;

use crate::blocks::{Attention, Gate, KvCache, Rope, RopeLayout, SharedKv, SwiGlu};
use crate::loader::Loader;
use crate::LoadError;
use conv::Conv;
use selector::Selector;

const ARCH: &str = "dflash2";

/// A DFlash2 drafter with weights borrowed from its file.
pub struct Dflash2<'a> {
    pub(crate) d: usize,
    pub(crate) eps: f32,
    pub(crate) layers: Vec<DraftLayer<'a>>,
    pub(crate) fc: Matrix<'a>,
    pub(crate) fc_norm: Vec<f32>,
    pub(crate) output_norm: Vec<f32>,
    selector: Selector<'a>,
    /// The target's layers after which the drafter reads hidden states.
    target_layers: Vec<usize>,
    /// Rows of a draft block: the anchor and the masks after it.
    block: usize,
    mask_token: u32,
    vocab: usize,
}

pub(crate) struct DraftLayer<'a> {
    pub attn_norm: Vec<f32>,
    pub attention: Attention<'a>,
    pub attn_conv: Conv<'a>,
    pub ffn_norm: Vec<f32>,
    pub ffn: SwiGlu<'a>,
    pub ffn_conv: Conv<'a>,
}

impl<'a> Dflash2<'a> {
    /// Reads the drafter in `file`. Fails on any tensor or key of the file
    /// it does not use.
    pub fn load(file: &'a dyn TensorSource) -> Result<Self, LoadError> {
        let arch = file.header().architecture().unwrap_or_default();
        if arch != ARCH {
            return Err(LoadError(format!("{arch} is not a DFlash2 drafter")));
        }
        let l = Loader::new(file);
        let d = l.usize("embedding_length")?;
        let eps = l.f32("attention.layer_norm_rms_epsilon")?;
        let n_layers = l.usize("block_count")?;
        let (nh, kv, hd) = (
            l.usize("attention.head_count")?,
            l.usize("attention.head_count_kv")?,
            l.usize("attention.key_length")?,
        );
        let n_ff = l.usize("feed_forward_length")?;
        let window = l.usize("attention.sliding_window")?;
        let causal = l.hparam("attention.causal")?.as_bool() == Some(true);
        let (rope_dims, rope_base) = (l.usize("rope.dimension_count")?, l.f32("rope.freq_base")?);
        let vocab = l.usize("vocab_size")?;
        let block = l.usize("block_size")?;
        let mask_token = l.usize("mask_token_id")?;
        let (taps, group) = (l.usize("conv_kernel")?, l.usize("conv_group_size")?);
        let (rank, top_k) = (l.usize("selector.rank")?, l.usize("selector.top_k")?);
        let n_targets = l.hparam("target_layers")?.as_array().map_or(0, <[_]>::len);
        let target_layers = l.array("target_layers", n_targets, |v| {
            v.as_u64().map(|v| v as usize)
        })?;
        if !(eps.is_finite() && eps > 0.0 && causal)
            || n_layers == 0
            || kv == 0
            || !nh.is_multiple_of(kv)
            || l.usize("attention.value_length")? != hd
            || rope_dims != hd
            || block < 2
            || taps == 0
            || taps > block
            || group == 0
            || !d.is_multiple_of(group)
            || rank == 0
            || top_k == 0
            || top_k > vocab
            || mask_token >= vocab
            || target_layers.is_empty()
            || target_layers.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(LoadError("DFlash2 hyperparameters are out of range".into()));
        }

        let conv = |name: String| -> Result<Conv<'a>, LoadError> {
            Ok(Conv {
                base: l.vector(&format!("{name}_base.weight"), 2 * taps * d)?,
                proj: l.matrix(&format!("{name}_proj.weight"), d, 2 * taps * (d / group))?,
                taps,
                group,
            })
        };
        let layers = (0..n_layers)
            .map(|i| {
                let t = |s: &str| format!("blk.{i}.{s}");
                Ok(DraftLayer {
                    attn_norm: l.vector(&t("attn_norm.weight"), d)?,
                    attention: Attention {
                        q: l.matrix(&t("attn_q.weight"), d, nh * hd)?,
                        k: l.matrix(&t("attn_k.weight"), d, kv * hd)?,
                        v: l.matrix(&t("attn_v.weight"), d, kv * hd)?,
                        o: l.matrix(&t("attn_output.weight"), nh * hd, d)?,
                        gate: Gate::None,
                        q_bias: None,
                        k_bias: None,
                        v_bias: None,
                        q_norm: Some(l.vector(&t("attn_q_norm.weight"), hd)?),
                        k_norm: Some(l.vector(&t("attn_k_norm.weight"), hd)?),
                        norm_after_rope: false,
                        n_head: nh,
                        n_head_kv: kv,
                        head_dim: hd,
                        rope: Rope {
                            dims: rope_dims,
                            base: rope_base,
                            factors: None,
                            layout: RopeLayout::Neox,
                            mscale: 1.0,
                        },
                        window: (window > 0).then_some(window),
                        scale: None,
                        v_norm: None,
                        shared_kv: SharedKv::No,
                        eps,
                        folding: None,
                    },
                    attn_conv: conv(t("attn_conv"))?,
                    ffn_norm: l.vector(&t("ffn_norm.weight"), d)?,
                    ffn: l.swiglu(i, d, n_ff)?,
                    ffn_conv: conv(t("ffn_conv"))?,
                })
            })
            .collect::<Result<Vec<_>, LoadError>>()?;
        let drafter = Dflash2 {
            d,
            eps,
            layers,
            fc: l.matrix("fc.weight", target_layers.len() * d, d)?,
            fc_norm: l.vector("fc_norm.weight", d)?,
            output_norm: l.vector("output_norm.weight", d)?,
            selector: Selector {
                proj: l.matrix("selector_proj.weight", d, rank)?,
                pred: l.matrix("selector_pred.weight", rank, vocab)?,
                succ: l.matrix("selector_succ.weight", rank, vocab)?,
                top_k,
            },
            target_layers,
            block,
            mask_token: mask_token as u32,
            vocab,
        };
        l.check_all_read(&[])?;
        l.refuse_weight_scales()?;
        Ok(drafter)
    }

    /// The target's layers after which the drafter reads hidden states,
    /// counted from zero over the layers that have blocks of their own.
    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    /// Committed positions a draft attends to, back from the newest; `None`
    /// for all of them.
    pub fn window(&self) -> Option<usize> {
        self.layers.first().and_then(|l| l.attention.window)
    }

    /// Most tokens one draft proposes.
    pub fn max_draft(&self) -> usize {
        self.block - 1
    }

    /// The width of the target's hidden states the drafter reads.
    pub fn n_embd(&self) -> usize {
        self.d
    }

    /// Tokens of the target's vocabulary the drafter scores.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// The token whose embedding fills the block after the anchor.
    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }

    pub fn new_state(&self) -> Dflash2State {
        Dflash2State {
            caches: vec![KvCache::default(); self.layers.len()],
            len: 0,
        }
    }

    /// Commits the positions after those `state` holds. `features` holds,
    /// for each position, the target's hidden states after
    /// [`Dflash2::target_layers`], in that order.
    pub fn commit(&self, state: &mut Dflash2State, features: &[f32]) {
        let width = self.fc.cols;
        assert!(
            !features.is_empty() && features.len().is_multiple_of(width),
            "features are not whole positions"
        );
        let rows = features.len() / width;
        let mut x = vec![0.0; rows * self.d];
        matmul(&self.fc, features, &mut x);
        self.norm_rows(&mut x, &self.fc_norm);
        for (layer, cache) in self.layers.iter().zip(&mut state.caches) {
            let a = &layer.attention;
            let kv_dim = a.k.rows;
            let (mut k, mut v) = (vec![0.0; rows * kv_dim], vec![0.0; rows * kv_dim]);
            matmul_many(&[&a.k, &a.v], &x, &mut [&mut k, &mut v]);
            let norm = a.k_norm.as_deref().expect("DFlash2 keys are normalized");
            a.store_keys(k, &v, norm, state.len, cache);
        }
        state.len += rows;
    }

    /// The drafter's normalized output for the rows of a block that starts
    /// at the position after those `state` holds, whose input embeddings
    /// are `x`: the anchor's, then masks. Nothing of the block is kept.
    pub fn backbone(&self, state: &mut Dflash2State, mut x: Vec<f32>) -> Vec<f32> {
        for (layer, cache) in self.layers.iter().zip(&mut state.caches) {
            cache.checkpoint();
            layer.forward(&mut x, self.eps, state.len, cache);
            cache.rollback(&[], layer.attention.window);
        }
        self.norm_rows(&mut x, &self.output_norm);
        x
    }

    /// Up to `n` tokens after `anchor`, the token at the position after
    /// those `state` holds, each with the chance the selector gives it.
    /// `embed` gives the target's input embedding of a token and `head` the
    /// target's logits for rows of hidden states.
    pub fn draft(
        &self,
        state: &mut Dflash2State,
        anchor: u32,
        n: usize,
        embed: impl Fn(u32) -> Vec<f32>,
        head: impl Fn(&[f32]) -> Vec<f32>,
    ) -> Vec<(u32, f32)> {
        assert!(state.len > 0, "nothing committed");
        let n = n.min(self.max_draft());
        if n == 0 {
            return Vec::new();
        }
        let mask = embed(self.mask_token);
        let mut x = embed(anchor);
        (0..n).for_each(|_| x.extend_from_slice(&mask));
        let hidden = self.backbone(state, x);
        let rows = &hidden[self.d..];
        let logits = head(rows);
        let k = self.selector.top_k;
        let candidates: Vec<(u32, f32)> = logits
            .chunks_exact(logits.len() / n)
            .flat_map(|row| selector::top(row, k))
            .collect();
        self.select(anchor, rows, &candidates)
    }

    /// Candidates the target's head gives each block row, best first: the
    /// number [`Dflash2::select`] takes.
    pub fn candidates(&self) -> usize {
        self.selector.top_k
    }

    /// The path the selector walks after `anchor` through the rows of the
    /// drafter's normalized output `hidden`, whose candidates under the
    /// target's head, [`Dflash2::candidates`] a row, are `candidates`.
    pub fn select(
        &self,
        anchor: u32,
        hidden: &[f32],
        candidates: &[(u32, f32)],
    ) -> Vec<(u32, f32)> {
        self.selector.walk(anchor, hidden, candidates)
    }

    fn norm_rows(&self, x: &mut [f32], w: &[f32]) {
        pool::for_each_chunk(x, self.d, |_, row| rms_norm(row, w, self.eps));
    }
}

impl DraftLayer<'_> {
    fn forward(&self, x: &mut [f32], eps: f32, pos0: usize, cache: &mut KvCache) {
        let d = self.attn_norm.len();
        let normed = |x: &[f32], w: &[f32]| {
            let mut h = x.to_vec();
            pool::for_each_chunk(&mut h, d, |_, row| rms_norm(row, w, eps));
            h
        };
        let h = normed(x, &self.attn_norm);
        let c = self.attn_conv.coefficients(&h);
        let a = self
            .attention
            .forward(&self.attn_conv.apply(&h, &c, 0), pos0, None, None, cache);
        add(x, &self.attn_conv.apply(&a, &c, 1));

        let h = normed(x, &self.ffn_norm);
        let c = self.ffn_conv.coefficients(&h);
        let m = self.ffn.forward(&self.ffn_conv.apply(&h, &c, 0));
        add(x, &self.ffn_conv.apply(&m, &c, 1));
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// What a drafter keeps of one sequence: per layer the keys and values of
/// the committed positions, only the window's latest in windowed layers.
#[derive(Clone)]
pub struct Dflash2State {
    caches: Vec<KvCache>,
    len: usize,
}

impl Dflash2State {
    /// Positions committed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
