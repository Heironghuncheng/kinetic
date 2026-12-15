//! The LFM3-Omni audio encoder checked against llama.cpp's `llama-mtmd-cli`
//! on the CPU, which dumps its rows with `MTMD_DEBUG_EMBEDDINGS=<file>`.
//!
//! KINETIC_TEST_LFM3A_MMPROJ=mmproj-LFM3-Omni-2B-Q8_0.gguf cargo test --release -p kinetic-audio -- --ignored

use kinetic_audio::{AudioEncoder, Samples};
use kinetic_gguf::GgufFile;

/// One second at 16 kHz of 300, 1234 and 3500 Hz tones.
fn tones() -> Samples {
    let tau = 2.0 * std::f64::consts::PI / 16000.0;
    let data = (0..16000)
        .map(|i| {
            let t = i as f64 * tau;
            (0.5 * (300.0 * t).sin() + 0.3 * (1234.0 * t).sin() + 0.2 * (3500.0 * t).sin()) as f32
        })
        .collect();
    Samples { data, rate: 16000 }
}

#[test]
#[ignore = "needs KINETIC_TEST_LFM3A_MMPROJ"]
fn lfm3a_matches_llama_cpp() {
    let path = std::env::var("KINETIC_TEST_LFM3A_MMPROJ").expect("set KINETIC_TEST_LFM3A_MMPROJ");
    let file = GgufFile::open(path).unwrap();
    let encoder = AudioEncoder::load(&file).unwrap().expect("an audio tower");
    assert_eq!(encoder.n_embd_out(), 2048);
    let e = encoder.encode(&encoder.prepare(&tones())).unwrap();
    assert_eq!(e.len, 13);
    // llama.cpp b13077 with mmproj-LFM3-Omni-2B-Q8_0, the tones as a float
    // WAV: first and last three values of the first and last row, and the
    // sum of all 26624; measured here within 0.001 and 0.01
    let d = 2048;
    let want = [
        (0, [-0.0960, -0.2594, -0.0155]),
        (d - 3, [-0.0400, 0.2637, -0.0693]),
        (12 * d, [-0.0038, -0.0386, 0.1441]),
        (13 * d - 3, [-0.0420, -0.0336, -0.0268]),
    ];
    for (at, values) in want {
        for (i, w) in values.into_iter().enumerate() {
            let got = e.rows[at + i];
            assert!((got - w).abs() < 5e-3, "value {}: {got} vs {w}", at + i);
        }
    }
    let sum: f64 = e.rows.iter().map(|&v| v as f64).sum();
    assert!((sum - -42.03).abs() < 1.0, "sum {sum}");
}
