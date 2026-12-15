//! Greedy answers to questions about one long text, with the keys and
//! values of attention that picks blocks on the device or in tiers (host
//! memory and a file, with a device cache of the blocks in use), and how
//! the tiers did. Both modes print the same answers token for token; run
//! each and compare.
//!
//! cargo run --release -p kinetic-models --features cuda --example cuda_kv_tiers -- model.gguf text.txt questions.txt tokens answer device|tiers [host_mib device_blocks [ROUNDING or K/V, of q8, kvarn2, ternary]]
//!
//! The text is cut to `tokens` tokens and read once; each question then
//! starts from that state, cut back to the end of the text. With
//! `KINETIC_REFERENCE` naming the output of another run, each answer of
//! that run is also read back here, and the margin of its tokens up to the
//! end of the turn printed: their logit over the best other one. With
//! `KINETIC_SPARSE_TIMES` set, each piece also prints the device time of
//! the sparse layers' indexer, attention and projections.

use std::cell::Cell;
use std::time::Instant;

use kinetic_gguf::GgufFile;
use kinetic_models::cuda::{
    take_sparse_times, CudaModel, CudaRunner, KvTiers, Placement, SparseTimes, TierStats,
};
use kinetic_models::kv_blocks::{KvRounding, Rounding};
use kinetic_models::warm::Runner;
use kinetic_tokenizer::Tokenizer;

/// Tokens of the text per call: a call returns a hidden row for each of
/// its tokens, and cuts on the prefill grid change no bit.
const PIECE: usize = 8192;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: cuda_kv_tiers <model.gguf> <text.txt> <questions.txt> <tokens> <answer> device|tiers [host_mib device_blocks [ROUNDING or K/V, of q8, kvarn2, ternary]]";
    let [path, text, questions, tokens, answer, mode] = &args.get(..6).ok_or(usage)? else {
        return Err(usage.into());
    };
    let text = std::fs::read_to_string(text)?;
    let questions = std::fs::read_to_string(questions)?;
    let (tokens, answer): (usize, usize) = (tokens.parse()?, answer.parse()?);
    let tiers = mode == "tiers";
    let rounding = args.get(8).map(|r| rounding(r)).transpose()?;
    let sizes = match (args.get(6), args.get(7)) {
        (Some(mib), Some(blocks)) => Some(KvTiers {
            device_blocks: blocks.parse()?,
            host_bytes: mib.parse::<usize>()? << 20,
            dir: std::env::temp_dir(),
            rounding,
        }),
        _ => None,
    };

    let file = GgufFile::open(path)?;
    let tok = Tokenizer::from_gguf(file.header())?;
    let model = kinetic_models::load(&file)?;
    let mut ids = tok.encode(&format!("<|im_start|>user\n{text}"), true);
    ids.truncate(tokens);
    let context = tokens + 256 + answer;
    let placement = Placement {
        kv_offload: Some(tiers),
        kv_tiers: sizes,
        ..Placement::default()
    };
    let start = Instant::now();
    let gpu = CudaModel::load_with(&model, context, placement)?;
    println!(
        "loaded in {:.1}s; host: {}",
        start.elapsed().as_secs_f64(),
        host_memory()
    );
    if let Some(t) = gpu.kv_tiers() {
        println!(
            "tiers: {} device blocks, {} MiB host per layer, file in {}",
            t.device_blocks,
            t.host_bytes >> 20,
            t.dir.display()
        );
    }
    let runner = CudaRunner {
        gpu: &gpu,
        model: &model,
        spare: Cell::new(None),
    };
    let mut state = gpu.new_state()?;
    let (free, total) = gpu.memory_info()?;
    println!(
        "device: {} MiB used, state {} MiB; host: {}",
        (total - free) >> 20,
        gpu.state_bytes(&state) >> 20,
        host_memory()
    );
    let start = Instant::now();
    let mut prompt = TierStats::default();
    for (i, piece) in ids.chunks(PIECE).enumerate() {
        let at = Instant::now();
        gpu.run_greedy(&mut state, piece, false)?;
        let secs = at.elapsed().as_secs_f64();
        let parts = take_sparse_times();
        let mut line = format!(
            "piece {i}: to {} tokens, {secs:.1}s, {:.1} tok/s",
            i * PIECE + piece.len(),
            piece.len() as f64 / secs
        );
        if parts != SparseTimes::default() {
            line += &format!(
                "; sparse layers: indexer {:.1}s, attention {:.1}s, projections {:.1}s",
                parts.index, parts.attention, parts.projections
            );
        }
        match gpu.tier_stats(&mut state, true) {
            Some(s) => {
                println!(
                    "{line}; {:.1}% on the device, {} copied, {:.2}s staging",
                    100.0 * s.device_hits as f64 / s.asked.max(1) as f64,
                    s.copied,
                    s.staging_seconds
                );
                prompt.add(&s);
                prompt.store = s.store;
            }
            None => println!("{line}"),
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "prompt: {} tokens in {secs:.1}s, {:.1} tok/s, cpu {}",
        ids.len(),
        ids.len() as f64 / secs,
        cpu_load()
    );
    if gpu.kv_tiers().is_some() {
        report(&prompt);
    }
    runner.mark(&mut state);
    let reference = std::env::var_os("KINETIC_REFERENCE")
        .map(std::fs::read_to_string)
        .transpose()?;
    let im_end = *tok
        .encode("<|im_end|>", true)
        .last()
        .ok_or("no end-of-turn token")?;
    for (q, question) in questions.lines().enumerate() {
        let asked = tok.encode(
            &format!("\n\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            true,
        );
        if let Some(answer) = reference.as_deref().and_then(|r| answer_of(r, q)) {
            gpu.truncate(&model, &mut state, ids.len())?;
            let mut input = asked.clone();
            input.extend_from_slice(&answer[..answer.len() - 1]);
            let logits = gpu.run(&mut state, &input, true)?.logits;
            let vocab = gpu.n_vocab();
            let margins: Vec<f32> = answer
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    let row = &logits[(asked.len() - 1 + i) * vocab..][..vocab];
                    let best_other = row
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| j != t as usize)
                        .map(|(_, &x)| x)
                        .fold(f32::NEG_INFINITY, f32::max);
                    row[t as usize] - best_other
                })
                .collect();
            let end = answer
                .iter()
                .position(|&t| t == im_end)
                .map_or(answer.len(), |p| p + 1);
            let margins = &margins[..end];
            let least = margins.iter().copied().fold(f32::INFINITY, f32::min);
            let mean = margins.iter().sum::<f32>() / margins.len() as f32;
            let flipped = margins.iter().filter(|&&m| m < 0.0).count();
            println!(
                "q{q} margins over the reference answer to its end of turn: least {least:.3}, mean {mean:.3}, {flipped} of {} tokens below 0",
                margins.len()
            );
        }
        gpu.truncate(&model, &mut state, ids.len())?;
        let (greedy, _) = gpu.run_greedy(&mut state, &asked, false)?;
        let mut out = vec![greedy[0]];
        let start = Instant::now();
        while out.len() < answer {
            let (greedy, _) = gpu.run_greedy(&mut state, &out[out.len() - 1..], false)?;
            out.push(greedy[0]);
        }
        let secs = start.elapsed().as_secs_f64();
        println!(
            "q{q}: {:.2} tok/s, cpu {}: {}",
            (answer - 1) as f64 / secs,
            cpu_load(),
            tok.decode(&out).replace('\n', " ")
        );
        println!(
            "q{q} ids: {}",
            out.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
        );
        if let Some(s) = gpu.tier_stats(&mut state, true) {
            report(&s);
        }
    }
    Ok(())
}

fn report(s: &TierStats) {
    let rate = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
    println!(
        "  tiers: {} blocks asked, {:.1}% on the device, {} copied; host memory {:.1}% of {} fetches, {} file reads, {} file writes; {} positions rounded; {:.2}s staging",
        s.asked,
        rate(s.device_hits, s.asked),
        s.copied,
        rate(s.store.hits, s.store.hits + s.store.reads),
        s.store.hits + s.store.reads,
        s.store.reads,
        s.store.writes,
        s.rounded,
        s.staging_seconds
    );
}

/// This process's committed and resident memory, as Windows reports it,
/// or "?".
fn host_memory() -> String {
    let script = format!(
        "$p = Get-Process -Id {}; '{{0}} MiB committed, {{1}} MiB resident' -f [int]($p.PrivateMemorySize64 / 1MB), [int]($p.WorkingSet64 / 1MB)",
        std::process::id()
    );
    std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or("?".into(), |s| s.trim().to_string())
}

/// The average load of the processors, as Windows reports it, or "?".
fn cpu_load() -> String {
    std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
        ])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or("?".into(), |s| format!("{}%", s.trim()))
}

/// Rounding for keys and values, as `ternary` or `q8/ternary`.
fn rounding(arg: &str) -> Result<KvRounding, String> {
    let one = |name: &str| match name {
        "q8" => Ok(Rounding::Q8),
        "kvarn2" => Ok(Rounding::TwoBit),
        "ternary" => Ok(Rounding::Ternary),
        _ => Err(format!("unknown rounding {name}")),
    };
    let (k, v) = arg.split_once('/').unwrap_or((arg, arg));
    Ok(KvRounding {
        k: one(k)?,
        v: one(v)?,
    })
}

/// The answer ids of question `q` in the output of a run.
fn answer_of(output: &str, q: usize) -> Option<Vec<u32>> {
    let line = output
        .lines()
        .find_map(|l| l.strip_prefix(&format!("q{q} ids: ")))?;
    line.split(',').map(|t| t.trim().parse().ok()).collect()
}
