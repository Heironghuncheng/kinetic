//! Records which experts the routers of a mixture-of-experts model choose
//! for a text and a chat answer, for studies of expert placement.
//!
//! cargo run --release -p kinetic-models --features trace --example expert_trace -- model.gguf text.txt out-dir [tokens] [--restrict 20,40]
//!
//! Writes to `out-dir`: `tokens.npy` (int32 [T]), `ids.npy` (int16
//! [T, L, k], best first), `scores.npy` (float32 [T, L, k], the weights the
//! picks get, normalized over the k) and `meta.json`. The first `tokens`
//! tokens of the text are run in batches, then a chat answer is generated
//! greedily after them in a new sequence. With `--restrict`, the first
//! batches run again with each layer's router choosing only among its most
//! used experts in the recording (the given percentages), and the run prints
//! how often the routers and the next token agree with the exact run.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use kinetic_gguf::GgufFile;
use kinetic_models::trace::{self, Routing};
use kinetic_models::Model;
use kinetic_tokenizer::Tokenizer;

const BATCH: usize = 64;
const ANSWER: usize = 200;
const RESTRICTED: usize = 512;
const CHAT: &str = "<|im_start|>user\nI am planning a week-long trip to Japan in spring. Suggest a day-by-day plan with a mix of cities and nature, and tell me what to pack.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: expert_trace <model.gguf> <text.txt> <out-dir> [tokens] [--restrict 20,40]";
    let restrict: Vec<f64> = match args.iter().position(|a| a == "--restrict") {
        Some(i) => args
            .get(i + 1)
            .ok_or(usage)?
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let [model_path, text_path, out, rest @ ..] = &args[..] else {
        return Err(usage.into());
    };
    let wanted: usize = match rest.first().filter(|a| !a.starts_with("--")) {
        Some(n) => n.parse()?,
        None => 2048,
    };
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;

    let file = GgufFile::open(model_path)?;
    let model = kinetic_models::load(&file)?;
    let tokenizer = Tokenizer::from_gguf(file.header())?;
    let text: String = std::fs::read_to_string(text_path)?
        .chars()
        .take(wanted * 8)
        .collect();
    let mut text_tokens = tokenizer.encode(&text, false);
    text_tokens.truncate(wanted);

    // one token from an empty state routes once in every expert layer
    trace::start(None);
    model.forward(&mut model.new_state(), text_tokens[0]);
    let layers = trace::stop().len();

    trace::start(None);
    let start = Instant::now();
    let exact_next = run_text(&model, &text_tokens);
    let text_secs = start.elapsed().as_secs_f64();
    let mut routings = trace::stop();
    println!(
        "text: {} tokens in {text_secs:.0} s ({:.1} tok/s), {layers} expert layers",
        text_tokens.len(),
        text_tokens.len() as f64 / text_secs
    );

    trace::start(None);
    let start = Instant::now();
    let (answer, prompt_len) = chat(&model, &tokenizer);
    let chat_secs = start.elapsed().as_secs_f64();
    routings.extend(trace::stop());
    println!(
        "chat: {prompt_len} prompt and {} answer tokens in {chat_secs:.0} s",
        answer.len() - prompt_len
    );
    println!("answer: {}", tokenizer.decode(&answer[prompt_len..]));

    let tokens: Vec<u32> = text_tokens.iter().chain(&answer).copied().collect();
    let k = routings[0].picks.len() / routings[0].rows;
    let (ids, scores) = per_token(&routings, layers, k, tokens.len());
    write_npy(
        &out.join("tokens.npy"),
        "<i4",
        &[tokens.len()],
        &as_bytes_i32(&tokens),
    )?;
    write_npy(
        &out.join("ids.npy"),
        "<i2",
        &[tokens.len(), layers, k],
        &ids,
    )?;
    write_npy(
        &out.join("scores.npy"),
        "<f4",
        &[tokens.len(), layers, k],
        &scores,
    )?;
    let n_experts = file
        .header()
        .arch_key("expert_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    std::fs::write(
        out.join("meta.json"),
        format!(
            "{{\"model\": {:?}, \"expert_count\": {n_experts}, \"expert_used_count\": {k}, \
             \"layers\": {layers}, \"text_tokens\": {}, \"chat_prompt_tokens\": {prompt_len}, \
             \"chat_answer_tokens\": {}, \"scores\": \"weights of the picks normalized over the k\"}}\n",
            Path::new(model_path).file_name().unwrap_or_default(),
            text_tokens.len(),
            answer.len() - prompt_len
        ),
    )?;

    for percent in restrict {
        let n = RESTRICTED.min(text_tokens.len());
        let allowed = most_used(&routings, layers, n_experts as usize, percent);
        trace::start(Some(allowed));
        let restricted_next = run_text(&model, &text_tokens[..n]);
        let restricted = trace::stop();
        report(
            percent,
            &routings,
            &restricted,
            layers,
            k,
            &exact_next[..n],
            &restricted_next,
        );
    }
    Ok(())
}

/// Runs `tokens` from an empty state in batches and returns the most
/// likely next token after each.
fn run_text(model: &Model, tokens: &[u32]) -> Vec<u32> {
    let mut state = model.new_state();
    let mut next = Vec::with_capacity(tokens.len());
    for batch in tokens.chunks(BATCH) {
        let logits = model.run_top(&mut state, batch, true, 1).logits;
        next.extend(logits.chunks_exact(model.n_vocab()).map(argmax));
    }
    next
}

/// The chat prompt and a greedy answer to it, and the prompt's length.
fn chat(model: &Model, tokenizer: &Tokenizer) -> (Vec<u32>, usize) {
    let mut tokens = tokenizer.encode(CHAT, false);
    let prompt_len = tokens.len();
    let mut state = model.new_state();
    let mut logits = model.forward_batch(&mut state, &tokens);
    let im_end = tokenizer.encode("<|im_end|>", false);
    for _ in 0..ANSWER {
        let best = argmax(&logits);
        if Some(best) == tokenizer.eos() || im_end == [best] {
            break;
        }
        tokens.push(best);
        logits = model.forward(&mut state, best);
    }
    (tokens, prompt_len)
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// The routings laid out by token, layer and pick, as the bytes of int16
/// ids and float32 scores.
fn per_token(routings: &[Routing], layers: usize, k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
    let mut ids = vec![0i16; n * layers * k];
    let mut scores = vec![0f32; n * layers * k];
    let mut token = 0;
    for batch in routings.chunks(layers) {
        let rows = batch[0].rows;
        for (l, r) in batch.iter().enumerate() {
            for (row, picks) in r.picks.chunks_exact(k).enumerate() {
                for (j, p) in picks.iter().enumerate() {
                    let at = ((token + row) * layers + l) * k + j;
                    ids[at] = p.expert as i16;
                    scores[at] = p.weight;
                }
            }
        }
        token += rows;
    }
    assert_eq!(token, n, "routings cover every token");
    let ids = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scores = scores.iter().flat_map(|v| v.to_le_bytes()).collect();
    (ids, scores)
}

/// For each layer, its `percent` most used experts in `routings`.
fn most_used(
    routings: &[Routing],
    layers: usize,
    n_experts: usize,
    percent: f64,
) -> Vec<Vec<bool>> {
    let mut counts = vec![vec![0usize; n_experts]; layers];
    for (i, r) in routings.iter().enumerate() {
        for p in &r.picks {
            counts[i % layers][p.expert as usize] += 1;
        }
    }
    let keep = ((n_experts as f64 * percent / 100.0).round() as usize).max(1);
    counts
        .iter()
        .map(|c| {
            let mut order: Vec<usize> = (0..n_experts).collect();
            order.sort_by(|&a, &b| c[b].cmp(&c[a]).then(a.cmp(&b)));
            let mut allowed = vec![false; n_experts];
            order[..keep].iter().for_each(|&e| allowed[e] = true);
            allowed
        })
        .collect()
}

/// Prints how the restricted run's routers and next tokens agree with the
/// exact run on the same tokens.
fn report(
    percent: f64,
    exact: &[Routing],
    restricted: &[Routing],
    layers: usize,
    k: usize,
    exact_next: &[u32],
    restricted_next: &[u32],
) {
    let mut shared = vec![0usize; layers];
    let mut total = vec![0usize; layers];
    for (i, (e, r)) in exact.iter().zip(restricted).enumerate() {
        for (pe, pr) in e.picks.chunks_exact(k).zip(r.picks.chunks_exact(k)) {
            shared[i % layers] += pe
                .iter()
                .filter(|p| pr.iter().any(|q| q.expert == p.expert))
                .count();
            total[i % layers] += k;
        }
    }
    let same = exact_next
        .iter()
        .zip(restricted_next)
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "restricted to the {percent}% most used experts per layer, {} tokens: next token agrees {:.1}%",
        exact_next.len(),
        100.0 * same as f64 / exact_next.len() as f64
    );
    let per_layer: Vec<String> = shared
        .iter()
        .zip(&total)
        .map(|(s, t)| format!("{:.0}", 100.0 * *s as f64 / *t as f64))
        .collect();
    println!(
        "  picks shared with the exact run, % per layer: {}",
        per_layer.join(" ")
    );
    let all: usize = shared.iter().sum();
    let of: usize = total.iter().sum();
    println!("  overall {:.1}%", 100.0 * all as f64 / of as f64);
}

fn as_bytes_i32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect()
}

/// Writes `data` as a NumPy array of `dtype` and `shape`.
fn write_npy(path: &Path, dtype: &str, shape: &[usize], data: &[u8]) -> std::io::Result<()> {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    let shape = match dims.len() {
        1 => format!("({},)", dims[0]),
        _ => format!("({})", dims.join(", ")),
    };
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(data)
}
