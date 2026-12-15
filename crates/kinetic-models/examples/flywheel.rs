//! Greedy decoding of a mixture-of-experts model on CUDA with its routed
//! experts offloaded, reporting the placement plan, speeds and how the
//! expert cache did.
//!
//! cargo run --release -p kinetic-models --features cuda --example flywheel -- model.gguf 1,2,3|@ids.txt [n] [context]

use std::time::Instant;

use kinetic_gguf::GgufFile;
use kinetic_models::cuda::CudaModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: flywheel <model.gguf> <ids> [n] [context]")?;
    let ids = args.next().ok_or("missing ids")?;
    // a long prompt's ids come from a file, past what a command line holds
    let ids = match ids.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path)?,
        None => ids,
    };
    let ids: Vec<u32> = ids
        .trim()
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let n: usize = args.next().map_or(Ok(64), |s| s.parse())?;
    let context: usize = args.next().map_or(Ok(4096), |s| s.parse())?;

    let file = GgufFile::open(&path)?;
    let model = kinetic_models::load(&file)?;
    let start = Instant::now();
    let gpu = CudaModel::load(&model, context)?;
    println!("loaded in {:.1}s", start.elapsed().as_secs_f64());
    if let Some(plan) = gpu.plan() {
        println!("{plan}");
    }
    let mut state = gpu.new_state()?;

    let start = Instant::now();
    let (greedy, _) = gpu.run_greedy(&mut state, &ids, false)?;
    let prefill = start.elapsed().as_secs_f64();
    println!(
        "prefill {} tokens in {prefill:.2}s ({:.1} tok/s)",
        ids.len(),
        ids.len() as f64 / prefill
    );
    report(&gpu, prefill);

    let mut out = vec![greedy[0]];
    let start = Instant::now();
    while out.len() < n {
        let (greedy, _) = gpu.run_greedy(&mut state, &out[out.len() - 1..], false)?;
        out.push(greedy[0]);
    }
    let decode = start.elapsed().as_secs_f64();
    println!(
        "decode {} tokens in {decode:.2}s ({:.2} tok/s)",
        n - 1,
        (n - 1) as f64 / decode
    );
    report(&gpu, decode);
    println!(
        "generated: {}",
        out.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
    );
    Ok(())
}

/// What the expert cache did over a phase that took `seconds`.
fn report(gpu: &CudaModel, seconds: f64) {
    if let Some(stats) = gpu.stats() {
        println!("{stats}");
        let tokens = stats.tokens.max(1) as f64;
        let per_token = |s: f64| 1e3 * s / tokens;
        let timed = stats.wait_seconds + stats.host_seconds + stats.load_seconds;
        println!(
            "per token: {:.1} ms in all: {:.1} ms waiting for the device's routing, \
             {:.1} ms running {:.1} experts on the host, {:.1} ms staging {:.1} copies, \
             {:.1} ms else",
            per_token(seconds),
            per_token(stats.wait_seconds),
            per_token(stats.host_seconds),
            stats.host_experts as f64 / tokens,
            per_token(stats.load_seconds),
            stats.loaded as f64 / tokens,
            per_token(seconds - timed),
        );
    }
    gpu.reset_stats();
}
