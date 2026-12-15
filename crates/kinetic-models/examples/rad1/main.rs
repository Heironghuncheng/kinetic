//! RAD-1 by workload and source: free chat, code edits and a coding agent's
//! session (see `workloads.rs`), each three prompts, run plainly and with
//! each drafter given. Prints tokens per pass, speed, whether every output
//! equals plain decoding's, and where drafts were lost: steps that did not
//! ask for one, drafters with nothing to propose, draft tokens cut before
//! verification and draft tokens rejected. A name ending in `+free` verifies
//! every draft whole, whatever it costs, which shows what the cost rule
//! leaves on the table; one ending in `+offload` prices passes as on a
//! model whose experts mostly live on the host, half a pass a row, and
//! prints the speed that would give, free of the noise of timing. One
//! decoder serves a workload's prompts in turn, as a server's does. Plain
//! decoding runs again after the drafters, since a model whose experts are
//! cached gets faster as it runs.
//!
//! cargo run --release -p kinetic-models --example rad1 -- model.gguf [cpu|gpu] [n] [drafters] [temperature] [workloads]
//!
//! `drafters` is a comma-separated list of `lookup|session|mtp|all|server`,
//! by default `server,server+free`; `server` is what the server drafts
//! with. With a temperature, prompt `i` is sampled with seed `i` both ways,
//! or with `RAD1_SAMPLING=top_k,top_p,seed` with those settings and no
//! repeat penalty. `gpu` needs `--features cuda`.
//!
//! A drafter that belongs to the model, given in `RAD1_COMPANION` or found
//! beside the model file, adds `companion`, drafting alone, and
//! `companion-server`, competing with the server's drafters.

#[path = "../common/mod.rs"]
mod common;
mod workloads;

use std::time::Instant;

use kinetic_gguf::GgufFile;
use kinetic_models::speculative::{
    companion_taps, find_companion, Companion, CompanionDrafter, Costs, Decoder, Dflash2Companion,
    Drafter, Ensemble, Greedy, Host, Lookup, MtpDrafter, Policy, Predictor, Sampler, Sampling,
    SessionIndex, Tally, Target,
};
use kinetic_models::Dflash2;
use kinetic_tokenizer::Tokenizer;

use common::{plain, sampling, Run};

struct Args {
    n: usize,
    drafters: Vec<String>,
    temperature: f32,
    /// Top-k, top-p and seed of every sampled run, in place of the defaults.
    sampling: Option<(usize, f32, u64)>,
    show: bool,
}

impl Args {
    fn sampling(&self, prompt: usize) -> Sampling {
        match self.sampling {
            Some((top_k, top_p, seed)) => Sampling {
                temperature: self.temperature,
                top_k,
                top_p,
                seed: Some(seed),
                ..Sampling::default()
            },
            None => sampling(self.temperature, prompt as u64),
        }
    }
}

/// Makes a fresh companion drafter for each decoder.
type Companions<'a> = Option<&'a dyn Fn() -> Box<dyn Companion + 'a>>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: rad1 <model.gguf> [cpu|gpu] [n] [drafters] [temperature]")?;
    let device = args.next().unwrap_or_else(|| "cpu".into());
    let n: usize = args.next().map_or(Ok(256), |s| s.parse())?;
    let drafters = args
        .next()
        .unwrap_or_else(|| "server,server+free".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let temperature: f32 = args.next().map_or(Ok(0.0), |s| s.parse())?;
    let chosen = args.next().unwrap_or_else(|| "chat,edit,agent".into());
    let sampling = match std::env::var("RAD1_SAMPLING") {
        Ok(s) => {
            let parts: Vec<&str> = s.split(',').collect();
            let [k, p, seed] = parts[..] else {
                return Err("RAD1_SAMPLING is top_k,top_p,seed".into());
            };
            Some((k.parse()?, p.parse()?, seed.parse()?))
        }
        Err(_) => None,
    };
    let args = Args {
        n,
        drafters,
        temperature,
        sampling,
        show: std::env::var_os("RAD1_SHOW").is_some(),
    };

    let file = GgufFile::open(&path)?;
    let tokenizer = Tokenizer::from_gguf(file.header())?;
    let mut model = kinetic_models::load(&file)?;
    let explicit = std::env::var_os("RAD1_COMPANION").map(std::path::PathBuf::from);
    let companion_path = find_companion(path.as_ref(), file.header(), explicit.as_deref())?;
    let companion_file = companion_path.as_ref().map(GgufFile::open).transpose()?;
    let drafter = companion_file
        .as_ref()
        .map(|f| Dflash2::load(f))
        .transpose()?;
    if let Some(path) = &companion_path {
        println!("companion {}", path.display());
    }
    let workloads: Vec<(&str, Vec<Vec<u32>>)> = workloads::all()
        .into_iter()
        .filter(|w| chosen.split(',').any(|c| c == w.name))
        .map(|w| {
            let ids = w.prompts.iter().map(|p| tokenizer.encode(p, true));
            (w.name, ids.collect())
        })
        .collect();
    let eos = tokenizer.eos();
    let end_of_turn: Vec<u32> = tokenizer
        .encode("<|im_end|>", true)
        .into_iter()
        .filter(|&t| Some(t) != tokenizer.bos())
        .collect();
    let stop = |t: u32| Some(t) == eos || end_of_turn == [t];
    let decode = |t: &[u32]| tokenizer.decode(t);

    match device.as_str() {
        "cpu" => {
            if let Some(file) = &companion_file {
                let probe = Dflash2Companion::new(Dflash2::load(file)?);
                model.set_taps(companion_taps(&probe, &model)?);
            }
            let file = companion_file.as_ref();
            let make = || -> Box<dyn Companion + '_> {
                let d = Dflash2::load(file.expect("a companion file")).expect("the drafter loads");
                Box::new(Dflash2Companion::new(d))
            };
            let companions: Companions = drafter.is_some().then_some(&make);
            run(
                &model,
                || model.new_state(),
                &workloads,
                &args,
                (stop, decode),
                companions,
            )
        }
        #[cfg(feature = "cuda")]
        "gpu" => {
            let longest = workloads
                .iter()
                .flat_map(|(_, p)| p.iter().map(Vec::len))
                .max()
                .unwrap_or(0);
            use kinetic_models::cuda::{CudaDflash2, CudaModel, Placement};
            let placement = Placement {
                drafter_bytes: drafter.as_ref().map_or(0, CudaDflash2::device_bytes),
                ..Placement::default()
            };
            let mut gpu = CudaModel::load_with(&model, longest + args.n + 16, placement)?;
            if let Some(file) = &companion_file {
                let probe = Dflash2Companion::new(Dflash2::load(file)?);
                let taps = companion_taps(&probe, &gpu)?;
                Host::set_taps(&mut gpu, taps)?;
            }
            // drafters share it as the server's slots do
            #[allow(clippy::arc_with_non_send_sync)]
            let gpu = std::sync::Arc::new(gpu);
            let make = || -> Box<dyn Companion + '_> {
                let d = drafter.as_ref().expect("a drafter");
                let shared = std::sync::Arc::clone(&gpu);
                Box::new(CudaDflash2::new(shared, d).expect("the drafter fits the GPU"))
            };
            let companions: Companions = drafter.is_some().then_some(&make);
            let state = || gpu.new_state().expect("GPU state");
            // untimed, so that the experts' pages and cache are warm for both
            plain(
                &*gpu,
                &mut Greedy,
                &mut state(),
                &workloads[0].1[0],
                32,
                stop,
            );
            run(&*gpu, state, &workloads, &args, (stop, decode), companions);
            if let Some(stats) = gpu.stats() {
                println!("experts: {stats}");
            }
        }
        other => return Err(format!("unknown device {other}").into()),
    }
    Ok(())
}

fn run<'a, M: Predictor + Host + 'a>(
    model: &M,
    new_state: impl Fn() -> M::State,
    workloads: &[(&str, Vec<Vec<u32>>)],
    args: &Args,
    (stop, decode): (impl Fn(u32) -> bool + Copy, impl Fn(&[u32]) -> String),
    companions: Companions<'a>,
) {
    let generate = |prompt: usize,
                    ids: &[u32],
                    decoder: Option<&mut Decoder<Box<dyn Drafter<M> + '_>>>|
     -> Run {
        let mut state = new_state();
        match (args.temperature > 0.0, decoder) {
            (false, None) => plain(model, &mut Greedy, &mut state, ids, args.n, stop),
            (false, Some(d)) => speculative(model, &mut Greedy, d, &mut state, ids, args.n, stop),
            (true, decoder) => {
                let mut sampler = Sampler::new(args.sampling(prompt));
                match decoder {
                    None => plain(model, &mut sampler, &mut state, ids, args.n, stop),
                    Some(d) => speculative(model, &mut sampler, d, &mut state, ids, args.n, stop),
                }
            }
        }
    };
    for (name, prompts) in workloads {
        let plain_runs: Vec<Run> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| generate(i, p, None))
            .collect();
        let (tokens, _, seconds) = total(&plain_runs);
        println!(
            "{name}: prompts {:?} tokens; plain {tokens} tokens, {:.2} tok/s",
            prompts.iter().map(Vec::len).collect::<Vec<_>>(),
            tokens as f64 / seconds
        );
        if args.show {
            plain_runs
                .iter()
                .for_each(|r| println!("---\n{}\n---", decode(&r.tokens)));
        }
        for drafter in &args.drafters {
            let Some(mut decoder) = decoder(model, drafter, companions) else {
                println!("{drafter:>12}: not available");
                continue;
            };
            let runs: Vec<Run> = prompts
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    decoder.reset(model);
                    generate(i, p, Some(&mut decoder))
                })
                .collect();
            let identical = runs
                .iter()
                .zip(&plain_runs)
                .filter(|(a, b)| a.tokens == b.tokens)
                .count();
            let (tokens, passes, fast) = total(&runs);
            println!(
                "{drafter:>12}: identical {identical}/{}, {:.2} tokens/pass, {:.2} tok/s, speedup {:.2}x; {}",
                runs.len(),
                tokens as f64 / passes as f64,
                tokens as f64 / fast,
                seconds / fast,
                losses(&decoder.tally)
            );
            if drafter.ends_with("+offload") {
                let speedup = offload_speedup(&decoder.tally);
                println!("{:>12}  speedup at offloaded costs {speedup:.2}x", "");
            }
            let ratios: Vec<String> = decoder
                .costs
                .ratios()
                .iter()
                .map(|(rows, r)| format!("{rows}:{r:.2}"))
                .collect();
            println!("{:>12}  step cost by rows: {}", "", ratios.join(" "));
        }
        let again: Vec<Run> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| generate(i, p, None))
            .collect();
        let (tokens, _, seconds) = total(&again);
        println!("plain again {:.2} tok/s", tokens as f64 / seconds);
    }
}

/// Runs `prompt` and generates at most `n` tokens speculatively.
fn speculative<M: Target, P: Policy<M>, D: Drafter<M>>(
    model: &M,
    policy: &mut P,
    decoder: &mut Decoder<D>,
    state: &mut M::State,
    prompt: &[u32],
    n: usize,
    stop: impl Fn(u32) -> bool + Copy,
) -> Run {
    use std::io::Write;
    let mut trace = std::env::var_os("RAD1_TRACE").map(|path| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("trace file")
    });
    let mut context = prompt.to_vec();
    decoder.prefill(model, policy, state, &context, 0);
    let (mut passes, mut drafted) = (0, 0);
    let start = Instant::now();
    while context.len() - prompt.len() < n {
        let limit = n - (context.len() - prompt.len());
        let (before, began) = (model.expert_use().unwrap_or_default(), Instant::now());
        let step = decoder.step(model, policy, state, &mut context, limit, stop);
        if let Some(file) = &mut trace {
            let after = model.expert_use().unwrap_or_default();
            let line = format!(
                "{} {} {:.6} {} {}",
                step.drafted + 1,
                step.tokens,
                began.elapsed().as_secs_f64(),
                after.used - before.used,
                after.missed - before.missed
            );
            writeln!(file, "{line}").expect("trace");
        }
        passes += 1;
        drafted += step.drafted;
        if context.last().copied().is_some_and(stop) {
            break;
        }
    }
    Run {
        tokens: context.split_off(prompt.len()),
        passes,
        drafted,
        seconds: start.elapsed().as_secs_f64(),
    }
}

fn total(runs: &[Run]) -> (usize, usize, f64) {
    let tokens = runs.iter().map(|r| r.tokens.len()).sum();
    let passes = runs.iter().map(|r| r.passes).sum();
    let seconds = runs.iter().map(|r| r.seconds).sum();
    (tokens, passes, seconds)
}

fn losses(t: &Tally) -> String {
    format!(
        "{} steps: {} unasked, {} empty; drafted {}, cut {}, verified {}, accepted {}",
        t.steps,
        t.unasked,
        t.empty,
        t.proposed,
        t.cut(),
        t.verified,
        t.accepted
    )
}

/// A decoder drafting with `name`; see the module documentation.
fn decoder<'a, M: Predictor + Host + 'a>(
    model: &M,
    name: &str,
    companions: Companions<'a>,
) -> Option<Decoder<Box<dyn Drafter<M> + 'a>>> {
    let (base, verify) = match name.split_once('+') {
        Some((base, verify)) => (base, Some(verify)),
        None => (name, None),
    };
    let companion = || -> Option<CompanionDrafter<Box<dyn Companion + 'a>>> {
        let mut c = CompanionDrafter::tapped(companions?(), model).ok()?;
        c.lookup = None;
        Some(c)
    };
    let mut decoder = match base {
        "companion" => {
            let drafter: Box<dyn Drafter<M> + 'a> = Box::new(companion()?);
            let mut decoder = Decoder::new(drafter);
            decoder.max_pause = 0;
            decoder
        }
        "server" | "companion-server" => {
            let mut sources: Vec<Box<dyn Drafter<M> + 'a>> = vec![
                Box::new(Lookup::default()),
                Box::new(SessionIndex::default()),
            ];
            if base == "companion-server" {
                sources.push(Box::new(companion()?));
            }
            let block = (!model.mtp_on_host()).then(|| MtpDrafter::new(model));
            let has_mtp = block.as_ref().is_some_and(Option::is_some);
            if let Some(mut mtp) = block.flatten() {
                mtp.lookup = None;
                sources.push(Box::new(mtp));
            }
            let drafter: Box<dyn Drafter<M> + 'a> = Box::new(Ensemble::new(sources));
            let mut decoder = Decoder::new(drafter);
            if has_mtp {
                decoder.max_pause = 0;
            }
            decoder
        }
        _ => common::decoder(model, base).ok()?,
    };
    match verify {
        Some("free") => {
            decoder.costs = Costs::fixed(&[1.0]);
            decoder.max_pause = 0;
        }
        Some("offload") => decoder.costs = Costs::fixed(&offload_costs()),
        Some(_) => return None,
        None => {}
    }
    Some(decoder)
}

/// What one more row adds to a pass, in one-row passes, on a model whose
/// experts mostly live on the host: each row brings experts of its own,
/// which the host runs.
const OFFLOAD_ROW: f64 = 0.5;

/// Costs of passes of two rows on at [`OFFLOAD_ROW`] a row.
fn offload_costs() -> Vec<f32> {
    (1..128)
        .map(|r| (1.0 + OFFLOAD_ROW * r as f64) as f32)
        .collect()
}

/// Speed over plain decoding of what `t` tallies, had its passes cost what
/// [`offload_costs`] says.
fn offload_speedup(t: &Tally) -> f64 {
    t.tokens as f64 / (t.steps as f64 + OFFLOAD_ROW * t.verified as f64)
}
