//! Encodes one sound and prints a summary of the embeddings, laid out like
//! the tensor dumps of llama.cpp's `llama-mtmd-debug` for comparison.
//!
//! cargo run --release -p kinetic-audio --example encode -- mmproj.gguf speech.wav
//! cargo run --release -p kinetic-audio --example encode -- mmproj.gguf 1010:16000
//!
//! `one:N`, `half:N` and `1010:N` are the N-sample test signals of
//! `llama-mtmd-debug --audio <name> -n N`. A third argument names a file of
//! llama.cpp's embeddings for the same input, written by `llama-mtmd-cli`
//! with `MTMD_DEBUG_EMBEDDINGS=<file>`, to compare against.

use std::time::Instant;

use kinetic_audio::{decode, AudioEncoder, Samples};
use kinetic_gguf::GgufFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: encode <mmproj.gguf> <file.wav | one:N | half:N | 1010:N>";
    let file = GgufFile::open(args.next().ok_or(usage)?)?;
    let input = args.next().ok_or(usage)?;
    let encoder = AudioEncoder::load(&file)?.ok_or("the projector has no audio tower")?;

    let test_signal = input
        .split_once(':')
        .and_then(|(name, n)| signal(name, n.parse().ok()?));
    let samples = match test_signal {
        Some(data) => Samples {
            data,
            rate: encoder.sample_rate(),
        },
        None => decode(&std::fs::read(&input)?)?,
    };
    let start = Instant::now();
    let mel = encoder.prepare(&samples);
    let prepared = start.elapsed();
    let start = Instant::now();
    let e = encoder.encode(&mel)?;
    let encoded = start.elapsed();

    let d = encoder.n_embd_out();
    for t in (0..e.len).filter(|&t| t < 3 || t + 3 >= e.len) {
        let row = &e.rows[t * d..][..d];
        let show = |v: &[f32]| v.iter().map(|v| format!("{v:10.4}")).collect::<Vec<_>>();
        println!(
            "[{}, ..., {}]",
            show(&row[..3]).join(", "),
            show(&row[d - 3..]).join(", ")
        );
    }
    println!("sum = {:.6}", e.rows.iter().map(|&v| v as f64).sum::<f64>());
    println!(
        "{} samples -> {} frames -> {} tokens; prepare {:.1} ms, encode {:.1} ms",
        samples.data.len(),
        mel.frames,
        e.len,
        prepared.as_secs_f64() * 1e3,
        encoded.as_secs_f64() * 1e3
    );
    if let Some(path) = args.next() {
        compare(&e.rows, &path)?;
    }
    Ok(())
}

/// The largest difference from the rows llama.cpp dumps to the file
/// `MTMD_DEBUG_EMBEDDINGS` names: two i32 (tokens, width), then the f32s.
fn compare(rows: &[f32], path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let theirs: Vec<f32> = bytes[8..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if theirs.len() != rows.len() {
        return Err(format!("{path} has {} values, ours {}", theirs.len(), rows.len()).into());
    }
    let width = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let diff: Vec<f32> = rows
        .iter()
        .zip(&theirs)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let (at, max) = diff
        .iter()
        .enumerate()
        .fold((0, 0.0f32), |m, (i, &d)| if d > m.1 { (i, d) } else { m });
    let mean = diff.iter().map(|&d| d as f64).sum::<f64>() / diff.len() as f64;
    let scale = theirs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let sum: f64 = theirs.iter().map(|&v| v as f64).sum();
    println!(
        "llama.cpp sum {sum:.6}; |ours - theirs| mean {mean:.5}, max {max:.5} at token {} of max |value| {scale:.3}",
        at / width
    );
    Ok(())
}

fn signal(name: &str, n: usize) -> Option<Vec<f32>> {
    match name {
        "one" => Some(vec![1.0; n]),
        "half" => Some(vec![0.5; n]),
        "1010" => Some((0..n).map(|i| (1 - i % 2) as f32).collect()),
        _ => None,
    }
}
