//! A DFlash2 drafter on the GPU against the same drafter on the CPU: both
//! commit the hidden states the GPU model returns for a prompt, then a
//! token at a time, and draft after every token. Prints how many draft
//! tokens agree, how many of each came true in the model's own greedy
//! continuation, and what a draft takes on each. A third drafter on the
//! CPU reads the inputs of the target layers named instead of the outputs,
//! to show which the drafter was trained on.
//!
//! cargo run --release -p kinetic-models --features cuda --example cuda_dflash2 -- model.gguf drafter.gguf [tokens]

use std::sync::Arc;
use std::time::{Duration, Instant};

use kinetic_gguf::GgufFile;
use kinetic_models::cuda::{CudaDflash2, CudaModel, Placement};
use kinetic_models::speculative::{companion_taps, Companion, Dflash2Companion, Host, Target};
use kinetic_models::Dflash2;
use kinetic_tokenizer::Tokenizer;

const PROMPT: &str = "<|im_start|>user\nWrite a Python function that merges two sorted lists into one sorted list, with a short docstring.<|im_end|>\n<|im_start|>assistant\n<think></think>";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: cuda_dflash2 <model.gguf> <drafter.gguf> [tokens]";
    let path = args.next().ok_or(usage)?;
    let drafter_path = args.next().ok_or(usage)?;
    let n: usize = args.next().map_or(Ok(64), |s| s.parse())?;

    let file = GgufFile::open(&path)?;
    let tokenizer = Tokenizer::from_gguf(file.header())?;
    let model = kinetic_models::load(&file)?;
    let drafter_file = GgufFile::open(&drafter_path)?;
    let host = Dflash2::load(&drafter_file)?;
    let mut cpu = Dflash2Companion::new(Dflash2::load(&drafter_file)?);
    let mut inputs = Dflash2Companion::new(Dflash2::load(&drafter_file)?);

    let prompt = tokenizer.encode(PROMPT, true);
    let placement = Placement {
        drafter_bytes: CudaDflash2::device_bytes(&host),
        ..Placement::default()
    };
    let mut gpu = CudaModel::load_with(&model, prompt.len() + n + 16, placement)?;
    let outputs = companion_taps(&cpu, &gpu)?;
    let mut taps: Vec<usize> = outputs.iter().flat_map(|&v| [v - 1, v]).collect();
    taps.sort_unstable();
    taps.dedup();
    Host::set_taps(&mut gpu, taps.clone())?;
    #[allow(clippy::arc_with_non_send_sync)]
    let gpu = Arc::new(gpu);
    let mut device = CudaDflash2::new(Arc::clone(&gpu), &host)?;

    let d = gpu.n_embd();
    let slots = |back: usize| -> Vec<usize> {
        outputs
            .iter()
            .map(|&v| 1 + taps.iter().position(|&t| t == v - back).expect("a tap"))
            .collect()
    };
    let (after, before) = (slots(0), slots(1));
    let features = |hidden: &[f32], rows: usize, slots: &[usize]| -> Vec<f32> {
        let width = hidden.len() / rows;
        hidden
            .chunks_exact(width)
            .flat_map(|row| slots.iter().flat_map(move |&s| &row[s * d..][..d]))
            .copied()
            .collect()
    };

    let mut state = gpu.new_state()?;
    let (scores, hidden) = gpu.score(&mut state, &prompt, false);
    let mut next = gpu.greedy(&scores, 0);
    let rows = features(&hidden, prompt.len(), &after);
    cpu.commit(&rows);
    device.commit(&rows);
    inputs.commit(&features(&hidden, prompt.len(), &before));

    let embed = |t: u32| model.first_layer_input(&[t]);
    let head = |h: &[f32]| model.draft_logits(h, model.n_vocab());
    let mut drafts = Vec::new();
    let mut continuation = Vec::new();
    let (mut cpu_time, mut gpu_time) = (Duration::ZERO, Duration::ZERO);
    for _ in 0..n {
        let started = Instant::now();
        let on_cpu: Vec<u32> = cpu
            .draft(next, 7, &embed, &head)
            .iter()
            .map(|d| d.0)
            .collect();
        cpu_time += started.elapsed();
        let started = Instant::now();
        let on_gpu: Vec<u32> = device
            .draft(next, 7, &embed, &head)
            .iter()
            .map(|d| d.0)
            .collect();
        gpu_time += started.elapsed();
        let on_inputs: Vec<u32> = inputs
            .draft(next, 7, &embed, &head)
            .iter()
            .map(|d| d.0)
            .collect();
        drafts.push((on_cpu, on_gpu, on_inputs));
        continuation.push(next);
        let (scores, hidden) = gpu.score(&mut state, &[next], false);
        let rows = features(&hidden, 1, &after);
        cpu.commit(&rows);
        device.commit(&rows);
        inputs.commit(&features(&hidden, 1, &before));
        next = gpu.greedy(&scores, 0);
    }
    continuation.push(next);

    let (mut agree, mut hits) = (0, [0; 3]);
    for (i, (on_cpu, on_gpu, on_inputs)) in drafts.iter().enumerate() {
        agree += on_cpu.iter().zip(on_gpu).filter(|(a, b)| a == b).count();
        let truth = &continuation[i + 1..];
        let came_true = |d: &[u32]| d.iter().zip(truth).take_while(|(a, b)| a == b).count();
        for (h, d) in hits.iter_mut().zip([on_cpu, on_gpu, on_inputs]) {
            *h += came_true(d);
        }
    }
    let total = drafts.len() * 7;
    let per = |h: usize| h as f64 / drafts.len() as f64;
    println!("{}", tokenizer.decode(&continuation));
    println!(
        "draft tokens: {agree}/{total} agree; accepted per draft: cpu {:.2}, gpu {:.2}, reading layer inputs {:.2}",
        per(hits[0]),
        per(hits[1]),
        per(hits[2])
    );
    println!(
        "per draft: cpu {:.1} ms, gpu {:.1} ms",
        cpu_time.as_secs_f64() * 1e3 / n as f64,
        gpu_time.as_secs_f64() * 1e3 / n as f64
    );
    Ok(())
}
