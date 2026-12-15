//! Qwen4 (`qwen4exp`): Qwen3.5's gated delta rule in three of every four
//! layers and attention over the positions an indexer picks in the fourth,
//! experts in every layer, a residual of several streams mixed by
//! hyper-connections instead of norms, and hashed n-gram inputs.

use kinetic_gguf::Value;

use super::{moe, Basics, Family, Stack};
use crate::blocks::{
    Attention, DeltaNet, Gate, Mixer, NgramHash, NgramInput, OutGate, Rope, RopeLayout, SharedKv,
    SparseAttention, StreamMix, Streams,
};
use crate::loader::Loader;
use crate::model::Layer;
use crate::mtp::{Mtp, MtpStreams};
use crate::LoadError;

pub(crate) const FAMILY: Family = Family::decoder(&["qwen4exp"], build);

/// Keys and tensors the layers leave to the embedding and head, or do not
/// need: the context length.
const SKIPPED: &[&str] = &["context_length", "token_embd.weight", "output.weight"];

/// What every layer shares.
struct Dims {
    d: usize,
    eps: f32,
    streams: usize,
    rank: usize,
}

fn build<'a>(l: &Loader<'a>, b: &Basics) -> Result<Stack<'a>, LoadError> {
    let n_mtp = l.usize_or("nextn_predict_layers", 0)?;
    let n_layer = l.usize("block_count")? - n_mtp;
    let all = n_layer + n_mtp;
    let dims = Dims {
        d: b.d,
        eps: b.eps,
        streams: l.usize("hyper_connection.count")?,
        rank: l.usize("hyper_connection.low_rank")?,
    };
    if dims.streams < 2 {
        return Err(LoadError(
            "hyper_connection.count must be at least 2".into(),
        ));
    }
    let interval = l.usize_or("full_attention_interval", 4)?.max(1);
    let recurrent = match l.header().arch_key("attention.recurrent_layers") {
        Some(_) => l.array("attention.recurrent_layers", all, Value::as_bool)?,
        None => (0..all)
            .map(|i| !(i + 1).is_multiple_of(interval))
            .collect(),
    };
    let ratios = l.usizes("attention.compress_ratios", all)?;
    let ple_layers = match l.header().arch_key("ple.layers") {
        Some(v) => {
            let len = v.as_array().map_or(0, <[Value]>::len);
            l.array("ple.layers", len, |v| v.as_u64().map(|n| n as usize))?
        }
        None => Vec::new(),
    };
    // files written before the image token hash image rows as the end of text
    let image_token = match ple_layers.is_empty() {
        true => None,
        false => Some(l.usize_or("ple.image_token_id", l.usize("ple.eos_token_id")?)? as u32),
    };
    let mut layers = Vec::new();
    let mut mixes = Vec::new();
    for i in 0..n_layer {
        if ple_layers.contains(&i) {
            layers.push(ngram_layer(l, i, &dims)?);
            mixes.push(None);
        }
        let mixer = match (recurrent[i], ratios[i]) {
            (true, _) => Mixer::DeltaNet(delta_net(l, i, &dims)?),
            (false, 0) => Mixer::Attention(attention(l, i, &dims)?),
            (false, ratio) => Mixer::Sparse(Box::new(sparse(l, i, &dims, ratio)?)),
        };
        layers.push(layer(l, i, mixer, &dims)?);
        mixes.push(Some([
            mix(l, &format!("blk.{i}.hc_attn"), &dims, true)?,
            mix(l, &format!("blk.{i}.hc_ffn"), &dims, true)?,
        ]));
    }
    let head = mix(l, "output_hc", &dims, false)?;
    let mtp = match n_mtp {
        0 => None,
        1 => Some(prediction(l, n_layer, ratios[n_layer], &dims)?),
        n => {
            return Err(LoadError(format!(
                "{n} prediction blocks are not supported"
            )))
        }
    };
    l.check_all_read(SKIPPED)?;
    Ok(Stack {
        mtp,
        streams: Some(Streams {
            count: dims.streams,
            mixes,
            head,
            eps: dims.eps,
        }),
        image_token,
        ..layers.into()
    })
}

/// The prediction block `i`: a layer like the model's, fed by every stream
/// after the last layer projected beside the next token's embedding.
fn prediction<'a>(l: &Loader<'a>, i: usize, ratio: usize, c: &Dims) -> Result<Mtp<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.nextn.{s}");
    let wide = c.streams * c.d;
    let mixer = match ratio {
        0 => Mixer::Attention(attention(l, i, c)?),
        ratio => Mixer::Sparse(Box::new(sparse(l, i, c, ratio)?)),
    };
    Ok(Mtp {
        eh_proj: l.matrix(&t("eh_proj.weight"), 2 * c.d, c.d)?,
        embd_norm: l.vector(&t("enorm.weight"), c.d)?,
        hidden_norm: l.vector(&t("hnorm.weight"), wide)?,
        layer: layer(l, i, mixer, c)?,
        head_norm: Vec::new(),
        streams: Some(MtpStreams {
            mixes: [
                mix(l, &format!("blk.{i}.hc_attn"), c, true)?,
                mix(l, &format!("blk.{i}.hc_ffn"), c, true)?,
            ],
            head: mix(l, &format!("blk.{i}.nextn.hc_head"), c, false)?,
        }),
    })
}

/// A mix of the streams into a block's input, under the tensor names
/// starting with `name`; one with `inject` also weighs the block's output
/// per stream.
fn mix<'a>(l: &Loader<'a>, name: &str, c: &Dims, inject: bool) -> Result<StreamMix<'a>, LoadError> {
    let wide = c.streams * c.d;
    let (down, inject) = match inject {
        true => {
            let [down, inject] = l.split_rows(
                &format!("{name}_down_inject.weight"),
                wide,
                [c.rank, c.streams],
            )?;
            (down, Some(inject))
        }
        false => (
            l.matrix(&format!("{name}_down.weight"), wide, c.rank)?,
            None,
        ),
    };
    Ok(StreamMix {
        norm: l.vector(&format!("{name}_norm.weight"), wide)?,
        down,
        up: l.matrix(&format!("{name}_up.weight"), c.rank, wide)?,
        inject,
    })
}

fn layer<'a>(l: &Loader<'a>, i: usize, mixer: Mixer<'a>, c: &Dims) -> Result<Layer<'a>, LoadError> {
    let n_ff = l.usize("expert_feed_forward_length")?;
    Ok(Layer {
        mixer_norm: None,
        mixer,
        mixer_out_norm: None,
        ffn_norm: None,
        ffn: moe::shared(l, i, c.d, n_ff)?,
        experts: Some(moe::routed(l, i, c.d, n_ff)?),
        ffn_out_norm: None,
        residual_scale: None,
        output_scale: None,
    })
}

fn delta_net<'a>(l: &Loader<'a>, i: usize, c: &Dims) -> Result<DeltaNet<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.{s}");
    let n_v_heads = l.usize("ssm.time_step_rank")?;
    let n_k_heads = l.usize("ssm.group_count")?;
    let head_dim = l.usize("ssm.state_size")?;
    if l.usize("ssm.inner_size")? != n_v_heads * head_dim {
        return Err(LoadError(
            "ssm.inner_size must be the value heads' width".into(),
        ));
    }
    let conv_taps = l.usize("ssm.conv_kernel")?;
    let (key_dim, value_dim) = (n_k_heads * head_dim, n_v_heads * head_dim);
    let channels = 2 * key_dim + value_dim;
    let [qkv, z] = l.split_rows(&t("attn_qkv_gate.weight"), c.d, [channels, value_dim])?;
    let [beta, alpha] = l.split_rows(&t("ssm_beta_alpha.weight"), c.d, [n_v_heads; 2])?;
    Ok(DeltaNet {
        qkv,
        z,
        beta,
        alpha,
        dt_bias: l.vector(&t("ssm_dt.bias"), n_v_heads)?,
        a: l.vector(&t("ssm_a"), n_v_heads)?,
        conv: l.vector(&t("ssm_conv1d.weight"), conv_taps * channels)?,
        conv_taps,
        norm: l.vector(&t("ssm_norm.weight"), head_dim)?,
        out_gate: OutGate::Sigmoid,
        out: l.matrix(&t("ssm_out.weight"), value_dim, c.d)?,
        n_k_heads,
        n_v_heads,
        head_k_dim: head_dim,
        head_v_dim: head_dim,
        eps: c.eps,
        folding: None,
    })
}

fn attention<'a>(l: &Loader<'a>, i: usize, c: &Dims) -> Result<Attention<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.{s}");
    let (n_head, n_head_kv) = (
        l.usize("attention.head_count")?,
        l.usize("attention.head_count_kv")?,
    );
    let hd = l.usize("attention.key_length")?;
    if l.usize("attention.value_length")? != hd {
        return Err(LoadError(
            "attention.value_length must equal key_length".into(),
        ));
    }
    // image rows turn the pairs by time, row and column in turn
    l.hparam("rope.dimension_sections")?;
    Ok(Attention {
        q: l.matrix(&t("attn_q.weight"), c.d, 2 * n_head * hd)?,
        k: l.matrix(&t("attn_k.weight"), c.d, n_head_kv * hd)?,
        v: l.matrix(&t("attn_v.weight"), c.d, n_head_kv * hd)?,
        o: l.matrix(&t("attn_output.weight"), n_head * hd, c.d)?,
        gate: Gate::Interleaved,
        q_bias: None,
        k_bias: None,
        v_bias: None,
        q_norm: Some(l.vector(&t("attn_q_norm.weight"), hd)?),
        k_norm: Some(l.vector(&t("attn_k_norm.weight"), hd)?),
        norm_after_rope: false,
        n_head,
        n_head_kv,
        head_dim: hd,
        rope: Rope {
            dims: l.usize("rope.dimension_count")?,
            base: l.f32("rope.freq_base")?,
            factors: None,
            layout: RopeLayout::Neox,
            mscale: 1.0,
        },
        window: None,
        scale: None,
        v_norm: None,
        shared_kv: SharedKv::No,
        eps: c.eps,
        folding: None,
    })
}

fn sparse<'a>(
    l: &Loader<'a>,
    i: usize,
    c: &Dims,
    ratio: usize,
) -> Result<SparseAttention<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.indexer.{s}");
    let n_head = l.usize("attention.indexer.head_count")?;
    let head_dim = l.usize("attention.indexer.key_length")?;
    let top_k = l.usize("attention.indexer.top_k")?;
    if ratio < 2 || !top_k.is_multiple_of(ratio) {
        return Err(LoadError(format!(
            "sparse attention needs a compress ratio above 1 that divides top_k {top_k}, got {ratio}"
        )));
    }
    Ok(SparseAttention {
        attention: attention(l, i, c)?,
        q: l.matrix(&t("q_proj.weight"), c.d, n_head * head_dim)?,
        k: l.matrix(&t("k_proj.weight"), c.d, head_dim)?,
        q_norm: l.vector(&t("q_norm.weight"), head_dim)?,
        k_norm: l.vector(&t("k_norm.weight"), head_dim)?,
        head_dim,
        ratio,
        top: top_k / ratio,
    })
}

/// The hashed n-gram input added to the streams before layer `i`, as a
/// layer of its own that holds its state.
fn ngram_layer<'a>(l: &Loader<'a>, i: usize, c: &Dims) -> Result<Layer<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.{s}");
    let n = l.usize("ple.ngram_size")?;
    let heads_per_ngram = l.usize("ple.heads_per_ngram")?;
    if n < 2 || heads_per_ngram == 0 {
        return Err(LoadError("ple.ngram_size must be at least 2".into()));
    }
    let heads = (n - 1) * heads_per_ngram;
    let u64s = |key: &str, len: usize| {
        l.array(key, len, |v| {
            v.as_u64().or_else(|| v.as_i64().map(|v| v as u64))
        })
    };
    let hash = NgramHash {
        n,
        heads_per_ngram,
        multipliers: u64s("ple.layer_multipliers", n)?,
        head_offsets: u64s("ple.head_offsets", heads)?,
        head_rows: u64s("ple.head_vocab_sizes", heads)?,
        eos: l.usize("ple.eos_token_id")? as u32,
    };
    let head_dim = l.usize("embedding_length_per_layer_input")?;
    let name = "per_layer_token_embd.weight";
    let rows = l
        .header()
        .tensor(name)
        .map_or(0, |t| t.dims.get(1).copied().unwrap_or(0));
    let needed = (0..heads)
        .map(|h| hash.head_offsets[h] + hash.head_rows[h])
        .max()
        .unwrap_or(0);
    if hash.head_rows.contains(&0) || rows < needed {
        return Err(LoadError(format!(
            "{name} has {rows} rows, too few for the n-gram heads ({needed})"
        )));
    }
    let (wide, taps) = (c.streams * c.d, l.usize("ple.conv_kernel")?);
    let input = NgramInput {
        table: l.matrix(name, head_dim, rows as usize)?,
        key: l.matrix(&t("ple_key.weight"), heads * head_dim, wide)?,
        value: l.matrix(&t("ple_value.weight"), heads * head_dim, c.d)?,
        key_norm: l.vector(&t("ple_norm_key.weight"), wide)?,
        query_norm: l.vector(&t("ple_norm_query.weight"), wide)?,
        conv_norm: l.vector(&t("ple_norm_conv.weight"), wide)?,
        conv: l.vector(&t("ple_conv1d.weight"), taps * wide)?,
        taps,
        dilation: n,
        streams: c.streams,
        eps: c.eps,
        hash,
    };
    Ok(Layer {
        mixer_norm: None,
        mixer: Mixer::Ngram(Box::new(input)),
        mixer_out_norm: None,
        ffn_norm: None,
        ffn: None,
        experts: None,
        ffn_out_norm: None,
        residual_scale: None,
        output_scale: None,
    })
}
