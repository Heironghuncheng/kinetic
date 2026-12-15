//! Qwen4 (`qwen4exp`): a tiny model against reference logits, and an
//! ignored test against a real file.
//!
//! KINETIC_TEST_QWEN4=model-00001-of-00002.gguf cargo test --release -p kinetic-models --test qwen4 -- --ignored

mod inkling_tiny;

use kinetic_gguf::{GgufFile, TensorType, Value};
use kinetic_models::speculative::{
    argmax, Companion, CompanionDrafter, Costs, Decoder, Dflash2Companion, Greedy, Policy,
};
use kinetic_models::{Dflash2, Input};

use inkling_tiny::{write, Memory, Tensor};

const D: u64 = 8;
const STREAMS: u64 = 2;
const RANK: u64 = 3;
const VOCAB: u64 = 12;
const LAYERS: usize = 4;
const PLE_LAYER: usize = 1;
const ATTENTION: usize = 3;
const MTP: usize = LAYERS;
const MULTIPLIERS: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];
const TOKENS: [u32; 12] = [3, 7, 1, 9, 11, 4, 4, 2, 8, 5, 0, 6];

/// Names and dimensions of the tiny model's tensors, in the order of the
/// NumPy reference: two streams of 8, three delta-rule layers, the second
/// with the n-gram input, one sparse attention layer that keeps two blocks
/// of two positions, and last a prediction block with sparse attention.
fn tensors() -> Vec<(String, Vec<u64>)> {
    let w = STREAMS * D;
    let mut t: Vec<(String, Vec<u64>)> = [
        ("token_embd.weight", vec![D, VOCAB]),
        ("output.weight", vec![D, VOCAB]),
        ("output_hc_norm.weight", vec![w]),
        ("output_hc_down.weight", vec![w, RANK]),
        ("output_hc_up.weight", vec![RANK, w]),
    ]
    .into_iter()
    .map(|(n, d)| (n.to_string(), d))
    .collect();
    for i in 0..LAYERS {
        layer_tensors(i, &mut t);
    }
    t.push(("per_layer_token_embd.weight".into(), vec![2, 28]));
    layer_tensors(MTP, &mut t);
    for (name, dims) in [
        ("eh_proj.weight", vec![2 * D, D]),
        ("enorm.weight", vec![D]),
        ("hnorm.weight", vec![w]),
        ("hc_head_norm.weight", vec![w]),
        ("hc_head_down.weight", vec![w, RANK]),
        ("hc_head_up.weight", vec![RANK, w]),
    ] {
        t.push((format!("blk.{MTP}.nextn.{name}"), dims));
    }
    t
}

fn layer_tensors(i: usize, t: &mut Vec<(String, Vec<u64>)>) {
    let w = STREAMS * D;
    let (ch, z) = (2 * 2 * 4 + 4 * 4, 4 * 4);
    let mut add = |name: &str, dims: Vec<u64>| t.push((format!("blk.{i}.{name}"), dims));
    for m in ["attn", "ffn"] {
        add(&format!("hc_{m}_norm.weight"), vec![w]);
        add(
            &format!("hc_{m}_down_inject.weight"),
            vec![w, RANK + STREAMS],
        );
        add(&format!("hc_{m}_up.weight"), vec![RANK, w]);
    }
    if i == PLE_LAYER {
        add("ple_key.weight", vec![8, w]);
        add("ple_value.weight", vec![8, D]);
        add("ple_norm_key.weight", vec![w]);
        add("ple_norm_query.weight", vec![w]);
        add("ple_norm_conv.weight", vec![w]);
        add("ple_conv1d.weight", vec![4, w]);
    }
    if i == ATTENTION || i == MTP {
        add("attn_q.weight", vec![D, 16]);
        add("attn_k.weight", vec![D, 4]);
        add("attn_v.weight", vec![D, 4]);
        add("attn_output.weight", vec![8, D]);
        add("attn_q_norm.weight", vec![4]);
        add("attn_k_norm.weight", vec![4]);
        add("indexer.q_proj.weight", vec![D, 8]);
        add("indexer.k_proj.weight", vec![D, 4]);
        add("indexer.q_norm.weight", vec![4]);
        add("indexer.k_norm.weight", vec![4]);
    } else {
        add("attn_qkv_gate.weight", vec![D, ch + z]);
        add("ssm_beta_alpha.weight", vec![D, 8]);
        add("ssm_conv1d.weight", vec![4, ch]);
        add("ssm_dt.bias", vec![4]);
        add("ssm_a", vec![4]);
        add("ssm_norm.weight", vec![4]);
        add("ssm_out.weight", vec![z, D]);
    }
    add("ffn_gate_inp.weight", vec![D, 4]);
    add("ffn_gate_inp_shexp.weight", vec![D]);
    add("ffn_gate_exps.weight", vec![D, 4, 4]);
    add("ffn_up_exps.weight", vec![D, 4, 4]);
    add("ffn_down_exps.weight", vec![4, D, 4]);
    add("ffn_gate_shexp.weight", vec![D, 4]);
    add("ffn_up_shexp.weight", vec![D, 4]);
    add("ffn_down_shexp.weight", vec![4, D]);
}

fn tiny() -> Memory {
    let tensors: Vec<Tensor> = tensors()
        .into_iter()
        .enumerate()
        .map(|(k, (name, dims))| {
            let n: u64 = dims.iter().product();
            let shift = match () {
                _ if name.contains("norm") => 1.0,
                _ if name.ends_with("ssm_a") => -1.0,
                _ => 0.0,
            };
            let bytes = (0..n as usize)
                .flat_map(|i| {
                    let v = (((i * (2 * k + 3)) % 17) as f32 - 8.0) * 0.07 + shift;
                    v.to_le_bytes()
                })
                .collect();
            (name, dims, TensorType::F32, bytes)
        })
        .collect();
    let u32s = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
    let keys = vec![
        ("block_count", Value::U32(LAYERS as u32 + 1)),
        ("context_length", Value::U32(64)),
        ("embedding_length", Value::U32(D as u32)),
        ("attention.head_count", Value::U32(2)),
        ("attention.head_count_kv", Value::U32(1)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("attention.key_length", Value::U32(4)),
        ("attention.value_length", Value::U32(4)),
        ("expert_count", Value::U32(4)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(4)),
        ("expert_shared_feed_forward_length", Value::U32(4)),
        ("nextn_predict_layers", Value::U32(1)),
        ("ssm.conv_kernel", Value::U32(4)),
        ("ssm.state_size", Value::U32(4)),
        ("ssm.group_count", Value::U32(2)),
        ("ssm.time_step_rank", Value::U32(4)),
        ("ssm.inner_size", Value::U32(16)),
        (
            "attention.recurrent_layers",
            Value::Array(
                (0..=MTP)
                    .map(|i| Value::Bool(i != ATTENTION && i != MTP))
                    .collect(),
            ),
        ),
        ("full_attention_interval", Value::U32(4)),
        ("rope.dimension_count", Value::U32(4)),
        ("rope.freq_base", Value::F32(10000.0)),
        ("rope.dimension_sections", u32s(&[1, 1, 0, 0])),
        ("hyper_connection.count", Value::U32(STREAMS as u32)),
        ("hyper_connection.low_rank", Value::U32(RANK as u32)),
        ("attention.indexer.head_count", Value::U32(2)),
        ("attention.indexer.key_length", Value::U32(4)),
        ("attention.indexer.top_k", Value::U32(4)),
        ("attention.compress_ratios", u32s(&[0, 0, 0, 2, 2])),
        ("ple.layers", u32s(&[PLE_LAYER as u32])),
        ("ple.ngram_size", Value::U32(3)),
        ("ple.heads_per_ngram", Value::U32(2)),
        ("ple.conv_kernel", Value::U32(4)),
        ("ple.eos_token_id", Value::U32(11)),
        ("ple.image_token_id", Value::U32(10)),
        ("embedding_length_per_layer_input", Value::U32(2)),
        (
            "ple.layer_multipliers",
            Value::Array(MULTIPLIERS.iter().map(|&m| Value::U64(m)).collect()),
        ),
        ("ple.head_offsets", u32s(&[0, 7, 14, 21])),
        ("ple.head_vocab_sizes", u32s(&[7, 7, 7, 7])),
    ];
    write("qwen4exp", keys, &tensors)
}

fn logits(model: &kinetic_models::Model, batches: &[usize]) -> Vec<f32> {
    let mut state = model.new_state();
    let mut logits = Vec::new();
    let mut at = 0;
    for &n in batches {
        logits.extend(model.run(&mut state, &TOKENS[at..at + n], true).logits);
        at += n;
    }
    logits
}

/// Logits after each token, whichever way the tokens are batched, against
/// values computed in NumPy (float64) from the graph of llama.cpp's
/// src/models/qwen4exp.cpp on the same weights; the sparse layer drops
/// blocks from the sixth token on.
#[test]
fn tiny_model_matches_the_reference() {
    let file = tiny();
    let model = kinetic_models::load(&file).unwrap();
    assert_eq!(model.n_vocab(), VOCAB as usize);
    let mut first: Option<Vec<f32>> = None;
    for batches in [&[12][..], &[5, 4, 3], &[1; 12]] {
        let logits = logits(&model, batches);
        for (i, (got, want)) in logits.iter().zip(LOGITS).enumerate() {
            assert!(
                (got - want).abs() < 1e-4,
                "{batches:?}, logit {i}: {got} against {want}"
            );
        }
        match &first {
            Some(f) => assert_eq!(f, &logits, "{batches:?} differs from one batch"),
            None => first = Some(logits),
        }
    }
}

/// Rolling back part of a batch, and truncating to a mark, leave the state
/// that running only the kept tokens leaves.
#[test]
fn rollback_and_truncation_match_running_less() {
    let file = tiny();
    let model = kinetic_models::load(&file).unwrap();
    let want = logits(&model, &[12]);
    let vocab = VOCAB as usize;

    let mut state = model.new_state();
    model.forward_batch(&mut state, &TOKENS[..6]);
    model.checkpoint(&mut state);
    model.forward_batch(&mut state, &[5, 5, 5]);
    model.rollback(&mut state, 0);
    let got = model.run(&mut state, &TOKENS[6..], true).logits;
    assert_eq!(got, want[6 * vocab..]);

    let mut state = model.new_state();
    model.forward_batch(&mut state, &TOKENS[..7]);
    model.mark(&mut state);
    model.forward_batch(&mut state, &[1, 2, 3]);
    assert_eq!(model.truncate(&mut state, 7), 7);
    let got = model.run(&mut state, &TOKENS[7..], true).logits;
    assert_eq!(got, want[7 * vocab..]);
}

/// The prediction block, fed every position's streams and the token after
/// it, then chained twice on its own rows and greedy tokens, against the
/// NumPy reference of llama.cpp's graph_mtp; a batch of entries and a
/// rolled-back chain leave what feeding them one at a time leaves.
#[test]
fn prediction_block_matches_the_reference() {
    let file = tiny();
    let model = kinetic_models::load(&file).unwrap();
    let (d, vocab, n) = (D as usize, VOCAB as usize, TOKENS.len());
    let hidden = model.run(&mut model.new_state(), &TOKENS, true).hidden;
    let row = hidden.len() / n;
    assert_eq!(row, d + model.mtp_streams_width());
    assert_eq!(row, (1 + STREAMS as usize) * d);

    let mut state = model.new_mtp_state().unwrap();
    let mut got = Vec::new();
    let mut fed = Vec::new();
    for p in 0..n - 1 {
        fed = model.mtp_forward(&mut state, &hidden[p * row..][..row], &TOKENS[p + 1..p + 2]);
        got.extend(model.draft_logits(&fed[..d], vocab));
    }
    let chain = |state: &mut _, got: &mut Vec<f32>| {
        let mut out = fed.clone();
        for _ in 0..2 {
            let next = argmax(&got[got.len() - vocab..]);
            out = model.mtp_forward(state, &out, &[next]);
            got.extend(model.draft_logits(&out[..d], vocab));
        }
    };
    model.mtp_checkpoint(&mut state);
    chain(&mut state, &mut got);
    for (i, (got, want)) in got.iter().zip(MTP_LOGITS).enumerate() {
        assert!((got - want).abs() < 1e-4, "logit {i}: {got} against {want}");
    }
    assert_eq!(got.len(), MTP_LOGITS.len());

    model.mtp_rollback(&mut state, 2, 0);
    let mut again = got[..(n - 1) * vocab].to_vec();
    chain(&mut state, &mut again);
    assert_eq!(again, got, "a rolled-back chain differs");

    let mut batch = model.new_mtp_state().unwrap();
    let last = model.mtp_forward(&mut batch, &hidden[..(n - 1) * row], &TOKENS[1..]);
    assert_eq!(last, fed, "a batch of entries differs");
}

/// Rows of the tiny model's embedding table, as image rows.
fn embeddings(tokens: &[u32]) -> Vec<f32> {
    let d = D as usize;
    tokens
        .iter()
        .flat_map(|&t| {
            (t as usize * d..(t as usize + 1) * d).map(|i| ((i * 3 % 17) as f32 - 8.0) * 0.07)
        })
        .collect()
}

/// An image of one row is its token where the n-gram input hashes it: the
/// image token, at the position a token would take.
#[test]
fn an_image_of_one_row_runs_as_the_image_token() {
    let file = tiny();
    let model = kinetic_models::load(&file).unwrap();
    let want = model
        .run(&mut model.new_state(), &[3, 7, 1, 10, 9, 11], false)
        .logits;
    let row = embeddings(&[10]);
    let inputs = [
        Input::Tokens(&[3, 7, 1]),
        Input::Image {
            rows: &row,
            width: 1,
            height: 1,
        },
        Input::Tokens(&[9, 11]),
    ];
    let got = model
        .run_inputs(&mut model.new_state(), &inputs, false)
        .logits;
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-5, "{got:?} against {want:?}");
    }
}

/// A prompt with an image gives the same logits in one batch and in one
/// batch per input, where the sparse layer finds the image's positions
/// among those it stored, and after rolling a draft back.
#[test]
fn an_image_runs_the_same_in_any_batches() {
    let file = tiny();
    let model = kinetic_models::load(&file).unwrap();
    let rows = embeddings(&[4, 8, 2, 6, 1, 3]);
    let image = Input::Image {
        rows: &rows,
        width: 3,
        height: 2,
    };
    let inputs = [Input::Tokens(&[3, 7]), image, Input::Tokens(&[9, 4, 4, 2])];
    let mut whole = model.new_state();
    model.run_inputs(&mut whole, &inputs, false);
    let want = model.run(&mut whole, &[5, 0], true).logits;

    let mut split = model.new_state();
    for input in inputs {
        model.run_inputs(&mut split, &[input], false);
    }
    model.checkpoint(&mut split);
    let mut got = model.run(&mut split, &[5, 1, 1], true).logits;
    got.truncate(VOCAB as usize);
    model.rollback(&mut split, 1);
    got.extend(model.run(&mut split, &[0], true).logits);
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-5, "{got:?} against {want:?}");
    }
}

/// A DFlash2 drafter of the tiny model's width, weights made like the
/// model's, reading the streams after layers 0 and 2.
fn tiny_drafter() -> Memory {
    let (d, ff, kv, groups) = (D, 4, 4, D / 2);
    let mut t: Vec<(String, Vec<u64>)> = [
        ("fc.weight", vec![2 * d, d]),
        ("fc_norm.weight", vec![d]),
        ("output_norm.weight", vec![d]),
        ("selector_proj.weight", vec![d, 3]),
        ("selector_pred.weight", vec![3, VOCAB]),
        ("selector_succ.weight", vec![3, VOCAB]),
    ]
    .into_iter()
    .map(|(n, d)| (n.to_string(), d))
    .collect();
    for i in 0..2 {
        let mut add = |name: &str, dims: Vec<u64>| t.push((format!("blk.{i}.{name}"), dims));
        add("attn_norm.weight", vec![d]);
        add("attn_q.weight", vec![d, 8]);
        add("attn_k.weight", vec![d, kv]);
        add("attn_v.weight", vec![d, kv]);
        add("attn_output.weight", vec![8, d]);
        add("attn_q_norm.weight", vec![4]);
        add("attn_k_norm.weight", vec![4]);
        add("ffn_norm.weight", vec![d]);
        add("ffn_gate.weight", vec![d, ff]);
        add("ffn_up.weight", vec![d, ff]);
        add("ffn_down.weight", vec![ff, d]);
        for conv in ["attn_conv", "ffn_conv"] {
            add(&format!("{conv}_base.weight"), vec![d, 2, 2]);
            add(&format!("{conv}_proj.weight"), vec![d, 2 * 2 * groups]);
        }
    }
    let tensors: Vec<Tensor> = t
        .into_iter()
        .enumerate()
        .map(|(k, (name, dims))| {
            let n: u64 = dims.iter().product();
            let shift = if name.contains("norm") || name.contains("base") {
                1.0
            } else {
                0.0
            };
            let bytes = (0..n as usize)
                .flat_map(|i| {
                    let v = (((i * (2 * k + 5)) % 13) as f32 - 6.0) * 0.09 + shift;
                    v.to_le_bytes()
                })
                .collect();
            (name, dims, TensorType::F32, bytes)
        })
        .collect();
    let keys = vec![
        ("embedding_length", Value::U32(D as u32)),
        ("block_count", Value::U32(2)),
        ("feed_forward_length", Value::U32(ff as u32)),
        ("attention.head_count", Value::U32(2)),
        ("attention.head_count_kv", Value::U32(1)),
        ("attention.key_length", Value::U32(4)),
        ("attention.value_length", Value::U32(4)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("attention.sliding_window", Value::U32(5)),
        ("attention.causal", Value::Bool(true)),
        ("rope.freq_base", Value::F32(10000.0)),
        ("rope.dimension_count", Value::U32(4)),
        ("vocab_size", Value::U32(VOCAB as u32)),
        ("block_size", Value::U32(4)),
        (
            "target_layers",
            Value::Array(vec![Value::U32(0), Value::U32(2)]),
        ),
        ("mask_token_id", Value::U32(10)),
        ("conv_kernel", Value::U32(2)),
        ("conv_group_size", Value::U32(2)),
        ("selector.rank", Value::U32(3)),
        ("selector.top_k", Value::U32(3)),
    ];
    write("dflash2", keys, &tensors)
}

/// The visit after a layer skips the n-gram input, a drafter committed in
/// pieces drafts what one committed at once drafts, and speculative greedy
/// decoding with it gives plain greedy decoding's tokens.
#[test]
fn a_dflash2_drafter_drafts_and_changes_no_token() {
    let (target, drafter) = (tiny(), tiny_drafter());
    let mut model = kinetic_models::load(&target).unwrap();
    assert_eq!(
        (0..4).map(|l| model.visit_after(l)).collect::<Vec<_>>(),
        [Some(1), Some(3), Some(4), None]
    );

    let flash = Dflash2::load(&drafter).unwrap();
    let width = 2 * D as usize;
    let features: Vec<f32> = (0..9 * width).map(|i| (i % 7) as f32 * 0.3 - 1.0).collect();
    let embed = |t: u32| model.first_layer_input(&[t]);
    let head = |h: &[f32]| model.draft_logits(h, VOCAB as usize);
    let (mut whole, mut pieces) = (flash.new_state(), flash.new_state());
    flash.commit(&mut whole, &features);
    flash.commit(&mut pieces, &features[..4 * width]);
    flash.commit(&mut pieces, &features[4 * width..]);
    let draft = flash.draft(&mut whole, 3, 3, embed, head);
    assert_eq!(draft.len(), 3);
    assert_eq!(flash.draft(&mut pieces, 3, 3, embed, head), draft);
    assert_eq!(flash.draft(&mut whole, 3, 3, embed, head), draft);

    let plain = {
        let mut state = model.new_state();
        let mut context = TOKENS[..5].to_vec();
        let (mut scores, _) = Greedy.score(&model, &mut state, &context, false);
        while context.len() < 30 {
            let t = Greedy.choose(&model, &scores, 0, &context);
            context.push(t);
            scores = Greedy.score(&model, &mut state, &[t], false).0;
        }
        context
    };
    let companion: Box<dyn Companion> = Box::new(Dflash2Companion::new(flash));
    let mut drafter = CompanionDrafter::new(companion, &mut model).unwrap();
    drafter.lookup = None;
    let mut decoder = Decoder::new(drafter);
    decoder.max_pause = 0;
    decoder.costs = Costs::fixed(&[0.5]);
    let mut state = model.new_state();
    let mut context = TOKENS[..5].to_vec();
    decoder.prefill(&model, &mut Greedy, &mut state, &context, 0);
    let mut drafted = 0;
    while context.len() < 30 {
        let limit = 30 - context.len();
        drafted += decoder
            .step(&model, &mut Greedy, &mut state, &mut context, limit, |_| {
                false
            })
            .drafted;
    }
    assert_eq!(context, plain);
    assert!(drafted > 0);
}

/// Loads a real file, every tensor and key read, and runs two tokens.
#[test]
#[ignore]
fn loads_and_runs_a_real_file() {
    let path = std::env::var("KINETIC_TEST_QWEN4").expect("set KINETIC_TEST_QWEN4");
    let file = GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    let mut state = model.new_state();
    let logits = model.forward_batch(&mut state, &[9707, 11]);
    assert_eq!(logits.len(), model.n_vocab());
    assert!(logits.iter().all(|l| l.is_finite()));
}

#[rustfmt::skip]
const LOGITS: [f32; 144] = [
    0.85307, 0.102223, -0.0727132, 0.830532, -0.657156, -0.0952516, 0.0416255, -0.679694, -0.0533388, 0.0190871, -0.461002, -0.0758771,
    -0.996767, -0.394141, 0.440539, -0.969378, 0.884779, 0.467928, -0.640263, 0.912168, -0.193764, -0.612874, 1.05921, -0.166376,
    -0.351199, 0.0653267, -0.119483, -0.29232, -0.0788032, -0.0606033, -0.520647, -0.0199241, 1.11014, -0.461768, -0.132733, 1.16902,
    0.819681, 0.00710114, -0.420901, 0.763825, -0.634888, -0.476758, 0.326657, -0.690745, 1.09167, 0.270801, -1.02871, 1.03581,
    -0.935477, 0.411666, -0.0612827, -0.875302, 0.566878, -0.00110823, 0.337362, 0.627053, -0.579077, 0.397537, 0.25793, -0.518903,
    -0.0915422, 0.0332188, -0.784506, 0.00675263, -0.00653712, -0.686211, 0.115688, 0.0917578, 0.076151, 0.213983, 0.440849, 0.174446,
    -0.559236, 0.0926029, -0.619057, -0.451669, 0.536884, -0.511489, 0.342592, 0.644451, -0.402032, 0.45016, 0.388206, -0.294464,
    -0.40625, 0.539921, 0.666655, -0.417947, 0.011778, 0.654958, -0.00790092, 8.15448e-05, -0.608503, -0.0195974, -0.215467, -0.6202,
    0.525591, 0.374168, 0.0742301, 0.500525, -0.414638, 0.0491646, 0.46113, -0.439704, -0.635742, 0.436064, -0.407219, -0.660808,
    0.268981, -0.717149, -0.1435, 0.339397, -0.0289233, -0.0730837, 0.364007, 0.0414927, 0.475862, 0.434423, -0.254866, 0.546278,
    0.610851, 0.148203, 0.0907161, 0.534239, 0.167597, 0.0141047, 0.270255, 0.0909859, -0.577283, 0.193644, -0.478162, -0.653895,
    0.805084, 0.36199, -0.370419, 0.817087, -0.710623, -0.358416, -0.0115068, -0.698619, 0.261059, 0.000496247, -0.615019, 0.273062,
];

#[rustfmt::skip]
const MTP_LOGITS: [f32; 156] = [
    -0.317138, 0.424771, -0.0715139, -0.299574, 0.161655, -0.0539494, -0.0575616, 0.179219, -0.240098, -0.0399972, 0.0745752, -0.222534,
    0.242716, -0.160726, 0.0294948, 0.217777, -0.147012, 0.00455594, 0.0681093, -0.171951, 0.270528, 0.0431704, -0.307665, 0.245589,
    0.371924, 0.039663, -0.078422, 0.38488, -0.157573, -0.0654658, -0.00895759, -0.144617, -0.101299, 0.00399857, -0.208641, -0.0883428,
    -0.252667, -0.0032056, 0.10396, -0.263334, 0.250946, 0.0932924, -0.138662, 0.240278, -0.294495, -0.149329, 0.427581, -0.305163,
    0.31282, -0.354451, 0.118701, 0.326083, -0.250201, 0.131964, -0.0936694, -0.236938, 0.272674, -0.0804063, -0.11082, 0.285937,
    0.405527, -0.130149, -0.0346427, 0.423386, -0.253844, -0.0167844, 0.0477439, -0.235986, 0.198378, 0.0656022, -0.346686, 0.216236,
    0.167956, 0.0735482, 0.0154625, 0.213653, -0.294662, 0.0611597, -0.136985, -0.248964, 0.349841, -0.0912875, -0.350556, 0.395538,
    -0.43648, -0.233087, 0.306031, -0.437188, 0.284502, 0.305323, -0.282406, 0.283794, -0.0418595, -0.283114, 0.438215, -0.0425676,
    -0.303257, 0.056804, 0.0558436, -0.287264, 0.0210477, 0.0718369, -0.0494949, 0.037041, -0.19572, -0.0335015, 0.391827, -0.179726,
    -0.154105, 0.388476, -0.175947, -0.156391, 0.0228401, -0.178233, 0.283703, 0.0205546, -0.300499, 0.281417, 0.00116323, -0.302785,
    -0.118924, -0.219231, 0.192221, -0.138442, 0.18924, 0.172703, -0.171664, 0.169721, -0.203143, -0.191183, 0.453945, -0.222661,
    0.31562, -0.107767, -0.154499, 0.307079, -0.0893523, -0.163041, 0.162062, -0.0978942, 0.202664, 0.15352, -0.361685, 0.194123,
    -0.292054, 0.29179, -0.0795896, -0.290652, 0.13808, -0.0781871, 0.0833792, 0.139482, -0.324056, 0.0847817, 0.22297, -0.322653,
];
