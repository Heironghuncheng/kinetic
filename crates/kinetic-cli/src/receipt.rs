//! Receipts from the command line: what each run records about its device,
//! and `kinetic verify-receipt`, which checks one.

use std::path::{Path, PathBuf};

use clap::ValueEnum;
use kinetic_server::receipt::{self, Check, Device as ReceiptDevice, ModelFile, Verdict};
use kinetic_server::{Engine, Prompt, Receipt, Receipts, Request};
use serde_json::{Map, Value};

use crate::tech::Tech;
use crate::{
    library, with_engine, CacheType, Device, KvStore, OffArg, Result, RopeArgs, RopeKind,
    RuntimeArgs, SplitMode,
};

/// What receipts made with this engine record: the model at `path`, run on
/// `kind` (described as `name`) with `runtime` and `context`, its prompts
/// on the device's matrix units if `matrix`.
pub fn receipts(
    path: &Path,
    kind: Device,
    name: &str,
    matrix: bool,
    runtime: &RuntimeArgs,
    context: usize,
) -> Result<Receipts> {
    let mut device = match kind {
        Device::Cuda => ReceiptDevice::new(cuda_class(), name),
        Device::Vulkan => ReceiptDevice::new(format!("vulkan-{name}"), name),
        _ => ReceiptDevice::cpu(),
    };
    device.settings = settings(kind, runtime, context);
    if matrix {
        device.settings.insert(COOPMAT.into(), true.into());
    }
    let receipts = Receipts::new(path, device);
    Ok(match &runtime.sign_key {
        Some(key) => receipts.signed_with(receipt::read_key(key)?),
        None => receipts,
    })
}

#[cfg(feature = "cuda")]
fn cuda_class() -> String {
    kinetic_cuda::Device::get(0)
        .and_then(|d| d.info())
        .map_or("cuda".into(), |i| {
            let (major, minor) = i.compute_capability;
            format!("cuda-sm{major}{minor}")
        })
}

#[cfg(not(feature = "cuda"))]
fn cuda_class() -> String {
    "cuda".into()
}

/// The setting that says prompts ran on the device's matrix units, which
/// give them their own bits; see [`Tech::Coopmat`].
const COOPMAT: &str = "coopmat";

/// Load settings that change the bits, named as their flags.
fn settings(kind: Device, runtime: &RuntimeArgs, context: usize) -> Map<String, Value> {
    let mut s = Map::new();
    s.insert("ctx-size".into(), context.into());
    if kind == Device::Cuda {
        for (flag, t) in [
            ("cache-type-k", runtime.cache_type_k),
            ("cache-type-v", runtime.cache_type_v),
        ] {
            if t != CacheType::F16 {
                s.insert(flag.into(), flag_value(t));
            }
        }
        if runtime.kv_store != KvStore::F16 {
            s.insert("kv-store".into(), flag_value(runtime.kv_store));
        }
    }
    if let Some(n) = runtime.gpu_layers {
        s.insert("gpu-layers".into(), n.into());
    }
    // a split of every layer adds its partial outputs in its own order
    if kind == Device::Cuda && runtime.split_mode == SplitMode::Row {
        s.insert("split-mode".into(), flag_value(SplitMode::Row));
    }
    let rope = &runtime.rope;
    if let Some(k) = rope.rope_scaling {
        s.insert("rope-scaling".into(), flag_value(k));
    }
    let floats = [
        ("rope-scale", rope.rope_scale),
        ("rope-freq-scale", rope.rope_freq_scale),
        ("rope-freq-base", rope.rope_freq_base),
    ];
    for (flag, v) in floats.into_iter().filter_map(|(f, v)| Some((f, v?))) {
        s.insert(flag.into(), v.into());
    }
    if let Some(n) = rope.yarn_orig_ctx {
        s.insert("yarn-orig-ctx".into(), n.into());
    }
    let lora = runtime.lora.iter().map(|p| p.display().to_string());
    let lora: Vec<Value> = lora
        .chain(runtime.lora_scaled.iter().cloned())
        .map(Value::from)
        .collect();
    if !lora.is_empty() {
        s.insert("lora".into(), lora.into());
    }
    s
}

fn flag_value(v: impl ValueEnum) -> Value {
    v.to_possible_value()
        .map_or(Value::Null, |p| p.get_name().into())
}

/// The runtime that checks a receipt alone: one request at a time, no
/// prompt cache, with the load settings it records; drafts only when they
/// carry the receipt's output.
fn check_runtime(
    r: &Receipt,
    device: Option<Device>,
    threads: Option<usize>,
    drafts: bool,
) -> Result<RuntimeArgs> {
    let s = &r.device.settings;
    if s.contains_key("lora") {
        return Err(
            "this answer was made with LoRA adapters, which verify-receipt cannot rerun yet".into(),
        );
    }
    let int = |flag: &str| s.get(flag).and_then(Value::as_u64).map(|n| n as usize);
    let float = |flag: &str| s.get(flag).and_then(Value::as_f64).map(|v| v as f32);
    let parse = |flag: &str| s.get(flag).and_then(Value::as_str).map(str::to_owned);
    let cache = |flag: &str| -> Result<CacheType> {
        parse(flag).map_or(Ok(CacheType::F16), |v| {
            CacheType::from_str(&v, true).map_err(|e| format!("{flag}: {e}").into())
        })
    };
    let row = parse("split-mode").is_some_and(|v| v == "row");
    let class = &r.device.class;
    let device = device.unwrap_or(if class.starts_with("cuda") {
        Device::Cuda
    } else if class.starts_with("vulkan") {
        Device::Vulkan
    } else {
        Device::Cpu
    });
    let mut off = vec![Tech::WarmStart, Tech::ZeroWait, Tech::Convoy];
    if !drafts {
        off.push(Tech::Rad1);
    }
    // prompts on a device's matrix units give their own bits
    if s.get(COOPMAT).and_then(Value::as_bool) != Some(true) {
        off.push(Tech::Coopmat);
    }
    Ok(RuntimeArgs {
        context: int("ctx-size"),
        threads,
        device,
        gpu_layers: int("gpu-layers"),
        // which GPUs hold the layers does not change the bits, nor does the
        // memory left free beside them, but splitting every layer over two
        // does
        gpus: match row {
            true => vec![0, 1],
            false => Vec::new(),
        },
        gpu_reserve: None,
        split_mode: match row {
            true => SplitMode::Row,
            false => SplitMode::Layer,
        },
        cache_dir: None,
        no_prompt_cache: true,
        cache_spacing: 256,
        cache_memory: None,
        cache_disk: None,
        cache_type_k: cache("cache-type-k")?,
        cache_type_v: cache("cache-type-v")?,
        kv_dir: None,
        kv_store: parse("kv-store")
            .map(|v| KvStore::from_str(&v, true))
            .transpose()?
            .unwrap_or(KvStore::F16),
        sign_key: None,
        mlock: false,
        no_mmap: false,
        chat_template_file: None,
        lora: Vec::new(),
        lora_scaled: Vec::new(),
        // RAD-1 is off, so no drafter takes part
        model_draft: None,
        off: OffArg { off },
        rope: RopeArgs {
            rope_scaling: parse("rope-scaling")
                .map(|v| RopeKind::from_str(&v, true))
                .transpose()?,
            rope_scale: float("rope-scale"),
            rope_freq_scale: float("rope-freq-scale"),
            rope_freq_base: float("rope-freq-base"),
            yarn_orig_ctx: int("yarn-orig-ctx"),
        },
    })
}

/// Writes the receipt for the last answer, `c` to `request` from `input`,
/// to `file`, or prints it.
pub fn save(
    engine: &Engine,
    input: Value,
    request: &Request,
    c: &kinetic_server::Completion,
    file: Option<&Path>,
) -> Result<()> {
    let receipts = engine.receipts().ok_or("this engine makes no receipts")?;
    let json = receipts.make(input, None, request, c)?.to_json();
    match file {
        Some(f) => std::fs::write(f, json).map_err(|e| format!("{}: {e}", f.display()).into()),
        None => {
            print!("{json}");
            Ok(())
        }
    }
}

/// How `kinetic verify-receipt` checks a receipt.
pub enum How {
    /// Reruns the request token by token, drafting off.
    Rerun,
    /// Feeds the receipt's output as drafts, as many a pass as drafts go.
    Check(Check),
}

/// `kinetic verify-receipt`: checks the receipt in `file` alone, with the
/// model at `model` or where the receipt says, and reports whether every
/// output token matches.
pub fn verify(
    file: &Path,
    model: Option<PathBuf>,
    device: Option<Device>,
    threads: Option<usize>,
    how: How,
) -> Result<()> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let r = Receipt::parse(&text)?;
    println!(
        "receipt:   {}, {} prompt and {} output tokens, seed {}, made on {} by Kinetic {} (build {})",
        r.model.file,
        r.prompt.count,
        r.output.tokens.count,
        r.sampling.seed,
        r.device.class,
        r.kinetic.version,
        r.kinetic.build
    );
    match r.check()? {
        Some(key) => println!("signature: valid, public key {key}"),
        None => println!("signature: none; token hashes match"),
    }
    let path = model.unwrap_or_else(|| PathBuf::from(&r.model.path));
    let local = library::locate(&path)?;
    let here = ModelFile::read(&local.path)?;
    if here.blake3 != r.model.blake3 {
        return Err(format!(
            "{} is not the receipt's model file: BLAKE3 {} here, {} in the receipt",
            local.path.display(),
            here.blake3,
            r.model.blake3
        )
        .into());
    }
    println!(
        "model:     {} matches (BLAKE3 {})",
        local.path.display(),
        &here.blake3[..16]
    );
    let check = match how {
        How::Rerun => None,
        How::Check(check) => Some(check),
    };
    let runtime = check_runtime(&r, device, threads, check.is_some())?;
    with_engine(&local, None, &runtime, Some(1), |engine, _, _| {
        let Some(check) = check else {
            return rerun(engine, &r);
        };
        let verdicts = receipt::check(engine, &r, check)?;
        for v in &verdicts {
            print_verdict(engine, &r, v);
        }
        let last = verdicts.last().ok_or("no verdict")?;
        let label = if last.holds() { "note:" } else { "why:" };
        for reason in &last.reasons {
            println!("{label:<11}{reason}");
        }
        match last.holds() {
            true => Ok(()),
            false => Err("the output does not match the receipt".into()),
        }
    })
}

/// Reruns the receipt's request token by token and reports how it compares.
fn rerun(engine: &Engine, r: &Receipt) -> Result<()> {
    let request = r.request()?;
    let c = engine.complete_tokens(
        r.prompt.ids.clone(),
        &Prompt::raw(""),
        &request,
        None,
        &mut |_, _| true,
    )?;
    let receipts = engine.receipts().ok_or("this engine makes no receipts")?;
    let rerun = receipts.make(r.input.clone(), r.sampling.constraint.clone(), &request, &c)?;
    report(engine, r, &rerun)
}

fn print_verdict(engine: &Engine, r: &Receipt, v: &Verdict) {
    let token = |t| piece(engine, t);
    let tolerance = v.tolerance.unwrap_or_default();
    match (v.check, v.difference) {
        ("exact", None) => println!(
            "one pass:  identical, {} of {} output tokens on {} (BLAKE3 {})",
            v.matched,
            v.tokens,
            v.device,
            v.blake3.as_deref().map_or("", |h| &h[..16])
        ),
        ("exact", Some(d)) => println!(
            "one pass:  differs at output token {}: the receipt has {}, here {}",
            d.position,
            token(d.receipt),
            token(d.here)
        ),
        (_, None) => {
            let ties = match v.near_ties.as_slice() {
                [] => "no near ties".to_owned(),
                ties => {
                    let at: Vec<String> = ties.iter().map(|t| t.position.to_string()).collect();
                    let widest = ties.iter().map(|t| t.margin).fold(0.0, f32::max);
                    let s = if ties.len() == 1 { "" } else { "s" };
                    format!(
                        "{} near tie{s} at position{s} {} (margin {widest:.3} nat)",
                        ties.len(),
                        at.join(", ")
                    )
                }
            };
            println!(
                "across:    consistent, {} of {} output tokens chosen as recorded on {}, {ties}, tolerance {tolerance} nat",
                v.matched, v.tokens, v.device
            );
        }
        (_, Some(d)) => match d.margin {
            Some(m) if m.is_finite() => println!(
                "across:    inconsistent at output token {}: the receipt has {}, here {} is chosen, and the receipt's token needs logits {m:.3} nat apart to be chosen, past the tolerance of {tolerance} nat",
                d.position,
                token(d.receipt),
                token(d.here)
            ),
            Some(_) => println!(
                "across:    inconsistent at output token {}: the receipt has {}, here {} is chosen, and no difference of the logits up to {} nat makes the receipt's the choice",
                d.position,
                token(d.receipt),
                token(d.here),
                receipt::FARTHEST
            ),
            None => println!(
                "across:    inconsistent at output token {}: the receipt has {}, here {}",
                d.position,
                token(d.receipt),
                token(d.here)
            ),
        },
    }
    if v.check == "exact" && !v.holds() && v.reasons.is_empty() {
        let why = match r.signature {
            Some(_) => "same build, device class and settings, so this is a bug; please report it",
            None => "same build, device class and settings: the unsigned receipt was edited, or this is a bug",
        };
        println!("why:       {why}");
    }
}

fn piece(engine: &Engine, t: Option<u32>) -> String {
    match t {
        Some(id) => format!(
            "{id} {:?}",
            String::from_utf8_lossy(engine.tokenizer().piece(id))
        ),
        None => "nothing (the output ended)".into(),
    }
}

fn report(engine: &Engine, r: &Receipt, rerun: &Receipt) -> Result<()> {
    let cmp = r.compare(rerun);
    let Some((at, want, got)) = cmp.first_difference else {
        println!(
            "rerun:     identical, {} of {} output tokens on {} (BLAKE3 {})",
            rerun.output.tokens.count,
            r.output.tokens.count,
            rerun.device.class,
            &rerun.output.tokens.blake3[..16]
        );
        for reason in &cmp.reasons {
            println!("note:      {reason}");
        }
        return Ok(());
    };
    println!(
        "rerun:     differs at output token {at}: the receipt has {}, the rerun {}",
        piece(engine, want),
        piece(engine, got)
    );
    if cmp.reasons.is_empty() && r.signature.is_some() {
        println!(
            "why:       same build, device class and settings, so this is a bug; please report it"
        );
    } else if cmp.reasons.is_empty() {
        println!("why:       same build, device class and settings: the unsigned receipt was edited, or this is a bug");
    }
    for reason in &cmp.reasons {
        println!("why:       {reason}");
    }
    Err("the rerun does not match the receipt".into())
}
