//! Qwen4 (`qwen4exp`) on CUDA: a tiny model of the widths the device
//! kernels take, held in memory, against the CPU, and the GPU path's
//! exactness: batches, rollbacks, host copies, prompt cuts and truncation
//! change no bit, with every expert on the device and with most on the host.
//!
//! cargo test --release -p kinetic-models --features cuda --test qwen4_cuda -- --ignored

#![cfg(feature = "cuda")]

mod inkling_tiny;

use std::cell::Cell;

use kinetic_gguf::{TensorType, Value};
use kinetic_models::cuda::{CudaModel, CudaRunner, Placement};
use kinetic_models::Input;

use inkling_tiny::{write, Memory, Tensor};

const D: u64 = 512;
const STREAMS: u64 = 4;
const RANK: u64 = 32;
const VOCAB: u64 = 64;
const LAYERS: usize = 4;
const PLE_LAYER: usize = 1;
const ATTENTION: usize = 3;
const MTP: usize = LAYERS;
/// Heads as Qwen4's: attention heads of 256 sharing key heads in pairs,
/// delta-rule value heads reading key heads of 128 in turn.
const HEADS: u64 = 4;
const KV_HEADS: u64 = 2;
const HEAD: u64 = 256;
const K_HEADS: u64 = 2;
const V_HEADS: u64 = 4;
const STATE: u64 = 128;
const INDEX: u64 = 128;
const EXPERTS: u64 = 8;
const N_FF: u64 = 64;
const PLE_DIM: u64 = 32;
/// Table heads per n-gram length; two lengths.
const PLE_HEADS: u64 = 8;
/// Blocks of four positions, two kept: tokens from the twelfth on attend
/// to part of their past.
const RATIO: u32 = 4;
const TOP_K: u32 = 8;
const MULTIPLIERS: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];

const PROMPT: [u32; 12] = [1, 40, 10, 23, 50, 7, 31, 12, 33, 6, 45, 24];
const NEXT: [u32; 6] = [30, 3, 59, 7, 17, 9];
const CONTEXT: usize = 128;

fn tensors() -> Vec<(String, Vec<u64>, TensorType)> {
    let w = STREAMS * D;
    let f32 = TensorType::F32;
    let mut t: Vec<(String, Vec<u64>, TensorType)> = vec![
        ("token_embd.weight".into(), vec![D, VOCAB], f32),
        ("output.weight".into(), vec![D, VOCAB], f32),
        ("output_hc_norm.weight".into(), vec![w], f32),
        ("output_hc_down.weight".into(), vec![w, RANK], f32),
        ("output_hc_up.weight".into(), vec![RANK, w], f32),
    ];
    for i in 0..LAYERS {
        layer_tensors(i, &mut t);
    }
    let rows = 2 * PLE_HEADS * 7;
    t.push((
        "per_layer_token_embd.weight".into(),
        vec![PLE_DIM, rows],
        f32,
    ));
    layer_tensors(MTP, &mut t);
    for (name, dims) in [
        ("eh_proj.weight", vec![2 * D, D]),
        ("enorm.weight", vec![D]),
        ("hnorm.weight", vec![w]),
        ("hc_head_norm.weight", vec![w]),
        ("hc_head_down.weight", vec![w, RANK]),
        ("hc_head_up.weight", vec![RANK, w]),
    ] {
        t.push((format!("blk.{MTP}.nextn.{name}"), dims, f32));
    }
    t
}

fn layer_tensors(i: usize, t: &mut Vec<(String, Vec<u64>, TensorType)>) {
    let w = STREAMS * D;
    let (key, value) = (K_HEADS * STATE, V_HEADS * STATE);
    let (ch, z) = (2 * key + value, value);
    let f32 = TensorType::F32;
    let mut add =
        |name: &str, dims: Vec<u64>, ty: TensorType| t.push((format!("blk.{i}.{name}"), dims, ty));
    for m in ["attn", "ffn"] {
        add(&format!("hc_{m}_norm.weight"), vec![w], f32);
        add(
            &format!("hc_{m}_down_inject.weight"),
            vec![w, RANK + STREAMS],
            f32,
        );
        add(&format!("hc_{m}_up.weight"), vec![RANK, w], f32);
    }
    if i == PLE_LAYER {
        let e = 2 * PLE_HEADS * PLE_DIM;
        add("ple_key.weight", vec![e, w], TensorType::BF16);
        add("ple_value.weight", vec![e, D], TensorType::BF16);
        add("ple_norm_key.weight", vec![w], f32);
        add("ple_norm_query.weight", vec![w], f32);
        add("ple_norm_conv.weight", vec![w], f32);
        add("ple_conv1d.weight", vec![4, w], f32);
    }
    if i == ATTENTION || i == MTP {
        add("attn_q.weight", vec![D, 2 * HEADS * HEAD], f32);
        add("attn_k.weight", vec![D, KV_HEADS * HEAD], f32);
        add("attn_v.weight", vec![D, KV_HEADS * HEAD], f32);
        add("attn_output.weight", vec![HEADS * HEAD, D], f32);
        add("attn_q_norm.weight", vec![HEAD], f32);
        add("attn_k_norm.weight", vec![HEAD], f32);
        add(
            "indexer.q_proj.weight",
            vec![D, 4 * INDEX],
            TensorType::BF16,
        );
        add("indexer.k_proj.weight", vec![D, INDEX], TensorType::BF16);
        add("indexer.q_norm.weight", vec![INDEX], f32);
        add("indexer.k_norm.weight", vec![INDEX], f32);
    } else {
        add("attn_qkv_gate.weight", vec![D, ch + z], f32);
        add("ssm_beta_alpha.weight", vec![D, 2 * V_HEADS], f32);
        add("ssm_conv1d.weight", vec![4, ch], f32);
        add("ssm_dt.bias", vec![V_HEADS], f32);
        add("ssm_a", vec![V_HEADS], f32);
        add("ssm_norm.weight", vec![STATE], f32);
        add("ssm_out.weight", vec![z, D], f32);
    }
    add("ffn_gate_inp.weight", vec![D, EXPERTS], f32);
    add("ffn_gate_inp_shexp.weight", vec![D], f32);
    add(
        "ffn_gate_exps.weight",
        vec![D, N_FF, EXPERTS],
        TensorType::Q8_0,
    );
    add(
        "ffn_up_exps.weight",
        vec![D, N_FF, EXPERTS],
        TensorType::Q8_0,
    );
    add(
        "ffn_down_exps.weight",
        vec![N_FF, D, EXPERTS],
        TensorType::Q8_0,
    );
    add("ffn_gate_shexp.weight", vec![D, N_FF], f32);
    add("ffn_up_shexp.weight", vec![D, N_FF], f32);
    add("ffn_down_shexp.weight", vec![N_FF, D], f32);
}

/// Values in -1..1 from tensor `k` and position `i`, scattered so that no
/// two rows repeat each other.
fn noise(k: usize, i: usize) -> f32 {
    let mut x = (k as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (i as u64).wrapping_mul(0xD1B54A32D192ED03);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 29;
    (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// Weights of the size a layer of their width would have: products keep
/// about the root mean square of their inputs; norms near one, decays
/// negative.
fn values(k: usize, name: &str, dims: &[u64]) -> Vec<f32> {
    let n: usize = dims.iter().product::<u64>() as usize;
    let cols = dims[0] as f32;
    (0..n)
        .map(|i| {
            let v = noise(k, i);
            if name.contains("norm") {
                1.0 + 0.2 * v
            } else if name.ends_with("ssm_a") {
                -0.5 - 0.4 * v.abs()
            } else if name.ends_with("ssm_dt.bias") || name.contains("conv1d") {
                0.3 * v
            } else if name.starts_with("per_layer") || name.starts_with("token_embd") {
                v
            } else {
                1.7 * v / cols.sqrt()
            }
        })
        .collect()
}

fn tiny() -> Memory {
    let tensors: Vec<Tensor> = tensors()
        .into_iter()
        .enumerate()
        .map(|(k, (name, dims, ty))| {
            let x = values(k, &name, &dims);
            let bytes = match ty {
                TensorType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
                TensorType::BF16 => x
                    .iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                    .collect(),
                _ => {
                    let mut out = vec![0; x.len() / ty.block_len() * ty.block_bytes()];
                    assert!(kinetic_quant::quantize(ty, &x, &mut out));
                    out
                }
            };
            (name, dims, ty, bytes)
        })
        .collect();
    let u32s = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
    let offsets: Vec<u32> = (0..2 * PLE_HEADS as u32).map(|h| 7 * h).collect();
    let keys = vec![
        ("block_count", Value::U32(LAYERS as u32 + 1)),
        ("context_length", Value::U32(CONTEXT as u32)),
        ("embedding_length", Value::U32(D as u32)),
        ("attention.head_count", Value::U32(HEADS as u32)),
        ("attention.head_count_kv", Value::U32(KV_HEADS as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("attention.key_length", Value::U32(HEAD as u32)),
        ("attention.value_length", Value::U32(HEAD as u32)),
        ("expert_count", Value::U32(EXPERTS as u32)),
        ("expert_used_count", Value::U32(2)),
        ("expert_feed_forward_length", Value::U32(N_FF as u32)),
        ("expert_shared_feed_forward_length", Value::U32(N_FF as u32)),
        ("nextn_predict_layers", Value::U32(1)),
        ("ssm.conv_kernel", Value::U32(4)),
        ("ssm.state_size", Value::U32(STATE as u32)),
        ("ssm.group_count", Value::U32(K_HEADS as u32)),
        ("ssm.time_step_rank", Value::U32(V_HEADS as u32)),
        ("ssm.inner_size", Value::U32((V_HEADS * STATE) as u32)),
        (
            "attention.recurrent_layers",
            Value::Array(
                (0..=MTP)
                    .map(|i| Value::Bool(i != ATTENTION && i != MTP))
                    .collect(),
            ),
        ),
        ("full_attention_interval", Value::U32(4)),
        ("rope.dimension_count", Value::U32(64)),
        ("rope.freq_base", Value::F32(10000.0)),
        ("rope.dimension_sections", u32s(&[11, 11, 10, 0])),
        ("hyper_connection.count", Value::U32(STREAMS as u32)),
        ("hyper_connection.low_rank", Value::U32(RANK as u32)),
        ("attention.indexer.head_count", Value::U32(4)),
        ("attention.indexer.key_length", Value::U32(INDEX as u32)),
        ("attention.indexer.top_k", Value::U32(TOP_K)),
        ("attention.compress_ratios", u32s(&[0, 0, 0, RATIO, RATIO])),
        ("ple.layers", u32s(&[PLE_LAYER as u32])),
        ("ple.ngram_size", Value::U32(3)),
        ("ple.heads_per_ngram", Value::U32(PLE_HEADS as u32)),
        ("ple.conv_kernel", Value::U32(4)),
        ("ple.eos_token_id", Value::U32(11)),
        ("ple.image_token_id", Value::U32(10)),
        (
            "embedding_length_per_layer_input",
            Value::U32(PLE_DIM as u32),
        ),
        (
            "ple.layer_multipliers",
            Value::Array(MULTIPLIERS.iter().map(|&m| Value::U64(m)).collect()),
        ),
        ("ple.head_offsets", u32s(&offsets)),
        ("ple.head_vocab_sizes", u32s(&[7; 2 * PLE_HEADS as usize])),
    ];
    write("qwen4exp", keys, &tensors)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Device bytes of one routed expert of the tiny model, Q8_0.
fn slot_bytes() -> usize {
    3 * (D * N_FF) as usize / 32 * 34
}

/// One test, so one model on the device at a time: capturing graphs on one
/// thread forbids other threads' synchronous copies in the same context.
#[test]
#[ignore = "needs a CUDA device"]
fn qwen4_on_cuda_matches_the_cpu_and_changes_no_bit() {
    let file = tiny();
    let model = kinetic_models::load(&file).unwrap();

    let gpu = CudaModel::load(&model, CONTEXT).unwrap();
    assert!(
        gpu.plan().is_some_and(|p| p
            .pools
            .iter()
            .all(|p| p.slots == p.layers * EXPERTS as usize)),
        "every expert on the device"
    );
    logits_match_the_cpu(&gpu, &model);
    greedy_tokens_match_the_cpu(&gpu, &model);
    images_match_the_cpu(&gpu, &model);
    exactness(&gpu, &model);
    drafts_change_no_token(&gpu, &model);
    drop(gpu);

    // Three slots for all 32 experts: most picks run on the host or come
    // over for a batch, and the result must not depend on where they ran.
    let placement = Placement {
        expert_cache: Some(3 * slot_bytes()),
        ..Placement::default()
    };
    let gpu = CudaModel::load_with(&model, CONTEXT, placement).unwrap();
    assert_eq!(
        gpu.plan()
            .unwrap()
            .pools
            .iter()
            .map(|p| p.slots)
            .sum::<usize>(),
        3
    );
    logits_match_the_cpu(&gpu, &model);
    images_match_the_cpu(&gpu, &model);
    exactness(&gpu, &model);
    drafts_change_no_token(&gpu, &model);
    let stats = gpu.stats().unwrap();
    assert!(stats.host_experts > 0 && stats.loaded > 0, "{stats:?}");
}

/// The same checks of exactness on a real file, whose experts mostly live
/// off the device: KINETIC_TEST_QWEN4=model-00001-of-00002.gguf. The device
/// needs room for two sequences beside a gigabyte of experts.
#[test]
#[ignore = "needs KINETIC_TEST_QWEN4 and a CUDA device"]
fn a_real_file_changes_no_bit() {
    let path = std::env::var("KINETIC_TEST_QWEN4").expect("set KINETIC_TEST_QWEN4");
    let file = kinetic_gguf::GgufFile::open(&path).unwrap();
    let model = kinetic_models::load(&file).unwrap();
    // a smaller expert cache leaves room for the second sequence the checks run
    let placement = Placement {
        expert_cache: Some(1 << 30),
        ..Placement::default()
    };
    let gpu = CudaModel::load_with(&model, CONTEXT, placement).unwrap();
    if let Some(plan) = gpu.plan() {
        eprintln!("{plan}");
    }
    exactness(&gpu, &model);
    let stats = gpu.stats().unwrap();
    eprintln!("{stats}");
}

/// The GPU's logits after every token of a prompt and of single steps are
/// the CPU's within the device's rounding: its f16 cache and the int8
/// inputs of the experts' products, which both take but round in another
/// order. The first token within two parts in a thousand of the largest
/// logit; later ones, after the rounding of every earlier one has gone
/// through the recurrences and the indexer's choice of blocks, within three
/// parts in a hundred, which still catches any wiring error.
fn logits_match_the_cpu(gpu: &CudaModel, model: &kinetic_models::Model) {
    let mut cpu = model.new_state();
    let mut want = model.run(&mut cpu, &PROMPT, true).logits;
    let mut state = gpu.new_state().unwrap();
    let mut got = gpu.run(&mut state, &PROMPT, true).unwrap().logits;
    for &t in &NEXT {
        want.extend(model.run(&mut cpu, &[t], true).logits);
        got.extend(gpu.run(&mut state, &[t], true).unwrap().logits);
    }
    assert_eq!(got.len(), want.len());
    let vocab = gpu.n_vocab();
    let rows: Vec<f32> = got
        .chunks_exact(vocab)
        .zip(want.chunks_exact(vocab))
        .map(|(g, w)| {
            g.iter()
                .zip(w)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0, f32::max)
        })
        .collect();
    let worst = rows.iter().fold(0.0f32, |m, &r| m.max(r));
    let scale = want.iter().fold(0.0f32, |m, w| m.max(w.abs()));
    eprintln!("largest logit difference from the CPU per token: {rows:?} (logits up to {scale})");
    assert!(rows[0] <= 2e-3 * scale.max(1.0), "first token: {rows:?}");
    assert!(
        worst <= 0.03 * scale.max(1.0),
        "{worst} against logits up to {scale}"
    );
}

/// A prompt with an image of 4x3 rows between text, then single steps,
/// gives the CPU's logits within the rounding [`logits_match_the_cpu`]
/// allows: the image's grid positions reach attention and the indexer, its
/// rows the n-gram input as the image token, on any expert placement.
fn images_match_the_cpu(gpu: &CudaModel, model: &kinetic_models::Model) {
    let (w, h) = (4, 3);
    let mut seed = 7u32;
    let rows: Vec<f32> = (0..w * h * D as usize)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 0.1
        })
        .collect();
    let inputs = [
        Input::Tokens(&PROMPT[..4]),
        Input::Image {
            rows: &rows,
            width: w,
            height: h,
        },
        Input::Tokens(&PROMPT[4..]),
    ];
    let mut cpu = model.new_state();
    model.run_inputs(&mut cpu, &inputs, false);
    let mut dev = gpu.new_state().unwrap();
    gpu.run_inputs(&mut dev, &inputs).unwrap();
    let (mut want, mut got) = (Vec::new(), Vec::new());
    for &t in &NEXT {
        want.extend(model.run(&mut cpu, &[t], true).logits);
        got.extend(gpu.run(&mut dev, &[t], true).unwrap().logits);
    }
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max);
    let scale = want.iter().fold(0.0f32, |m, w| m.max(w.abs()));
    eprintln!(
        "largest logit difference from the CPU after an image: {worst} (logits up to {scale})"
    );
    assert!(
        worst <= 0.03 * scale.max(1.0),
        "{worst} against logits up to {scale}"
    );
}

/// Greedy decoding from the prompt picks the same tokens on both.
fn greedy_tokens_match_the_cpu(gpu: &CudaModel, model: &kinetic_models::Model) {
    let argmax = kinetic_models::speculative::argmax;
    let mut cpu = model.new_state();
    let mut dev = gpu.new_state().unwrap();
    let mut want = vec![argmax(&model.run(&mut cpu, &PROMPT, false).logits)];
    let mut got = vec![argmax(&gpu.run(&mut dev, &PROMPT, false).unwrap().logits)];
    for _ in 0..16 {
        want.push(argmax(
            &model.run(&mut cpu, &want[want.len() - 1..], false).logits,
        ));
        got.push(argmax(
            &gpu.run(&mut dev, &got[got.len() - 1..], false)
                .unwrap()
                .logits,
        ));
    }
    assert_eq!(got, want);
}

/// The device's hidden rows carry the streams the prediction block reads,
/// and verifying drafts of the block, which runs on the host, changes no
/// token of greedy decoding.
fn drafts_change_no_token(gpu: &CudaModel, model: &kinetic_models::Model) {
    use kinetic_models::speculative::{Costs, Decoder, Greedy, MtpDrafter, Target};
    let n = 24;
    let width = (1 + STREAMS as usize) * D as usize;
    let mut state = gpu.new_state().unwrap();
    let (mut scores, hidden) = Target::score(gpu, &mut state, &PROMPT, false);
    assert_eq!(hidden.len(), PROMPT.len() * width);
    let cpu = model.run(&mut model.new_state(), &PROMPT, false).hidden;
    let close = hidden
        .iter()
        .zip(&cpu)
        .all(|(g, c)| (g - c).abs() <= 0.05 * c.abs().max(1.0));
    assert!(close, "the device's hidden rows are not the CPU's");
    let mut plain = Vec::new();
    for _ in 0..n {
        plain.push(scores[0]);
        scores = Target::score(gpu, &mut state, &plain[plain.len() - 1..], false).0;
    }

    let mut decoder = Decoder::new(MtpDrafter::new(gpu).expect("a prediction block"));
    // drafts of a model of noise never come true; these are verified anyway
    decoder.max_pause = 0;
    decoder.costs = Costs::fixed(&[1.0]);
    decoder.reach.guess(0, &[0; 4], false);
    decoder.reach.judge(&[0; 4]);
    let mut state = gpu.new_state().unwrap();
    let mut context = PROMPT.to_vec();
    decoder.prefill(gpu, &mut Greedy, &mut state, &context, 0);
    let (mut drafted, mut passes) = (0, 0);
    while context.len() < PROMPT.len() + n {
        let left = PROMPT.len() + n - context.len();
        let step = decoder.step(gpu, &mut Greedy, &mut state, &mut context, left, |_| false);
        drafted += step.drafted;
        passes += 1;
    }
    eprintln!("{n} tokens in {passes} passes, {drafted} drafted");
    assert_eq!(context[PROMPT.len()..], plain[..]);
    assert!(drafted > 0, "nothing drafted");
}

fn exactness<'m>(gpu: &CudaModel<'m>, model: &kinetic_models::Model<'m>) {
    a_batch_matches_token_by_token(gpu);
    rollback_leaves_the_state_as_if_never_run(gpu);
    a_host_copy_restores_the_state(gpu, model);
    a_reset_state_is_a_fresh_one(gpu);
    prompt_cuts_change_no_bit(gpu);
    truncating_to_a_mark_matches_stopping_there(gpu, model);
}

fn a_batch_matches_token_by_token(gpu: &CudaModel) {
    let vocab = gpu.n_vocab();
    let mut batched = gpu.new_state().unwrap();
    gpu.run(&mut batched, &PROMPT, false).unwrap();
    let all = gpu.run(&mut batched, &NEXT, true).unwrap().logits;

    let mut single = gpu.new_state().unwrap();
    gpu.run(&mut single, &PROMPT, false).unwrap();
    for (i, &t) in NEXT.iter().enumerate() {
        let logits = gpu.run(&mut single, &[t], false).unwrap().logits;
        assert_eq!(bits(&logits), bits(&all[i * vocab..][..vocab]), "row {i}");
    }
}

fn rollback_leaves_the_state_as_if_never_run(gpu: &CudaModel) {
    let mut rolled = gpu.new_state().unwrap();
    gpu.run(&mut rolled, &PROMPT, false).unwrap();
    gpu.checkpoint(&mut rolled).unwrap();
    gpu.run(&mut rolled, &NEXT, true).unwrap();
    gpu.rollback(&mut rolled, 2).unwrap();
    let after_rollback = gpu.run(&mut rolled, &[42], false).unwrap().logits;

    let mut plain = gpu.new_state().unwrap();
    gpu.run(&mut plain, &PROMPT, false).unwrap();
    gpu.run(&mut plain, &NEXT[..2], false).unwrap();
    let expected = gpu.run(&mut plain, &[42], false).unwrap().logits;
    assert_eq!(rolled.len(), plain.len());
    assert_eq!(bits(&after_rollback), bits(&expected));
}

fn a_host_copy_restores_the_state(gpu: &CudaModel, model: &kinetic_models::Model) {
    let mut state = gpu.new_state().unwrap();
    gpu.run(&mut state, &PROMPT, false).unwrap();
    let host = gpu.host_state(model, &state).unwrap();
    let mut restored = gpu.device_state(&host).unwrap();
    let expected = gpu.run(&mut state, &NEXT, true).unwrap().logits;
    let logits = gpu.run(&mut restored, &NEXT, true).unwrap().logits;
    assert_eq!(bits(&logits), bits(&expected));
}

fn a_reset_state_is_a_fresh_one(gpu: &CudaModel) {
    let mut fresh = gpu.new_state().unwrap();
    let expected = gpu.run(&mut fresh, &NEXT, true).unwrap().logits;
    let mut reused = gpu.new_state().unwrap();
    gpu.run(&mut reused, &PROMPT, false).unwrap();
    gpu.reset_state(&mut reused).unwrap();
    let logits = gpu.run(&mut reused, &NEXT, true).unwrap().logits;
    assert_eq!(bits(&logits), bits(&expected));
}

/// A prompt long enough to run in prefill passes gives the same bits cut
/// anywhere on the prefill grid.
fn prompt_cuts_change_no_bit(gpu: &CudaModel) {
    let prompt: Vec<u32> = (0..120).map(|i| (i * 7 % 59) as u32).collect();
    let run = |cuts: &[usize]| {
        let mut state = gpu.new_state().unwrap();
        let (mut hidden, mut logits) = (Vec::new(), Vec::new());
        for part in cuts.windows(2) {
            let out = gpu
                .run(&mut state, &prompt[part[0]..part[1]], false)
                .unwrap();
            hidden.extend(bits(&out.hidden));
            logits = bits(&out.logits);
        }
        (hidden, logits)
    };
    assert!(run(&[0, 96]) == run(&[0, 32, 64, 96]));
    // a prompt of several batches, which run layer by layer with experts
    // off the device, gives the bits of its batches run one by one
    assert!(run(&[0, 120]) == run(&[0, 96, 112, 120]));
}

/// A state cut back to a mark, as the server cuts a conversation it
/// continues differently, gives what a state that stopped there gives.
fn truncating_to_a_mark_matches_stopping_there<'m>(
    gpu: &CudaModel<'m>,
    model: &kinetic_models::Model<'m>,
) {
    use kinetic_models::warm::Runner;
    let runner = CudaRunner {
        gpu,
        model,
        spare: Cell::new(None),
    };
    let mut state = gpu.new_state().unwrap();
    gpu.run(&mut state, &PROMPT[..8], false).unwrap();
    runner.mark(&mut state);
    gpu.run(&mut state, &PROMPT[8..], false).unwrap();
    assert_eq!(gpu.truncate(model, &mut state, 8).unwrap(), 8);
    let got = gpu.run(&mut state, &NEXT, true).unwrap().logits;

    let mut plain = gpu.new_state().unwrap();
    gpu.run(&mut plain, &PROMPT[..8], false).unwrap();
    let want = gpu.run(&mut plain, &NEXT, true).unwrap().logits;
    assert_eq!(bits(&got), bits(&want));
}
