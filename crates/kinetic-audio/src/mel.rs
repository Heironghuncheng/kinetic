//! Log-mel spectrograms: Hann-windowed frames, their power spectra, a
//! Slaney-scale mel filterbank and log10, as llama.cpp computes them.

use std::f64::consts::PI;

use rayon::prelude::*;

/// A spectrogram of `n_mel` rows, one per mel band, of `frames` values.
pub struct Mel {
    pub data: Vec<f32>,
    pub n_mel: usize,
    pub frames: usize,
}

/// The frame layout and filterbank of one front end.
pub struct Frontend {
    window: Vec<f32>,
    hop: usize,
    /// `n_mel` rows of `window.len() / 2 + 1` weights.
    filters: Vec<f32>,
    n_mel: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    floor: f64,
}

impl Frontend {
    /// Frames of `n_fft` samples every `hop`, under a periodic Hann window,
    /// and `n_mel` area-normalized bands from 0 Hz to half of `rate`.
    pub fn new(n_fft: usize, hop: usize, n_mel: usize, rate: u32, floor: f64) -> Frontend {
        let window = (0..n_fft)
            .map(|i| {
                (0.5 * (1.0 - (2.0 * PI * i as f64 / n_fft as f64).cos() as f32 as f64)) as f32
            })
            .collect();
        let (sin, cos) = (0..n_fft)
            .map(|i| (2.0 * PI * i as f64 / n_fft as f64).sin_cos())
            .map(|(s, c)| (s as f32, c as f32))
            .unzip();
        Frontend {
            window,
            hop,
            filters: slaney_filters(n_mel, n_fft, rate),
            n_mel,
            cos,
            sin,
            floor,
        }
    }

    /// The log10 mel energies of every full frame of `samples`.
    pub fn log_mel(&self, samples: &[f32]) -> Mel {
        let n_fft = self.window.len();
        let frames = match samples.len() {
            n if n >= n_fft => (n - n_fft) / self.hop + 1,
            _ => 0,
        };
        let bins = n_fft / 2 + 1;
        let mut by_frame = vec![0.0f32; frames * self.n_mel];
        by_frame
            .par_chunks_exact_mut(self.n_mel)
            .enumerate()
            .for_each(|(f, out)| {
                let x: Vec<f32> = samples[f * self.hop..][..n_fft]
                    .iter()
                    .zip(&self.window)
                    .map(|(s, w)| s * w)
                    .collect();
                let power: Vec<f64> = (0..bins)
                    .map(|k| {
                        let (mut re, mut im) = (0.0f64, 0.0f64);
                        for (j, &v) in x.iter().enumerate() {
                            let q = j * k % n_fft;
                            re += (v * self.cos[q]) as f64;
                            im += (v * self.sin[q]) as f64;
                        }
                        re * re + im * im
                    })
                    .collect();
                for (m, out) in out.iter_mut().enumerate() {
                    let row = &self.filters[m * bins..][..bins];
                    let e: f64 = row.iter().zip(&power).map(|(&w, p)| w as f64 * p).sum();
                    *out = e.max(self.floor).log10() as f32;
                }
            });
        let mut data = vec![0.0; by_frame.len()];
        for (f, row) in by_frame.chunks_exact(self.n_mel).enumerate() {
            for (m, &v) in row.iter().enumerate() {
                data[m * frames + f] = v;
            }
        }
        Mel {
            data,
            n_mel: self.n_mel,
            frames,
        }
    }
}

/// Triangular filters evenly spaced on the Slaney mel scale (linear below
/// 1 kHz, logarithmic above), each scaled to unit area, as librosa makes
/// them.
fn slaney_filters(n_mel: usize, n_fft: usize, rate: u32) -> Vec<f32> {
    const MIN_LOG_HZ: f64 = 1000.0;
    const LIN_SLOPE: f64 = 3.0 / 200.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ * LIN_SLOPE;
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |hz: f64| match hz < MIN_LOG_HZ {
        true => hz * LIN_SLOPE,
        false => MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / log_step,
    };
    let to_hz = |mel: f64| match mel < MIN_LOG_MEL {
        true => mel / LIN_SLOPE,
        false => MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * log_step).exp(),
    };
    let top = to_mel((0.5 * rate as f32) as f64);
    let edges: Vec<f64> = (0..n_mel + 2)
        .map(|i| to_hz(top * i as f64 / (n_mel + 1) as f64))
        .collect();
    let bins = n_fft / 2 + 1;
    let bin_hz = rate as f64 / n_fft as f64;
    let mut out = vec![0.0; n_mel * bins];
    for (m, row) in out.chunks_exact_mut(bins).enumerate() {
        let (left, center, right) = (edges[m], edges[m + 1], edges[m + 2]);
        let norm = 2.0 / (right - left).max(1e-30);
        for (k, w) in row.iter_mut().enumerate() {
            let f = k as f64 * bin_hz;
            let rise = (f - left) / (center - left).max(1e-30);
            let fall = (right - f) / (right - center).max(1e-30);
            let v = match f {
                f if f >= left && f <= center => rise,
                f if f > center && f <= right => fall,
                _ => 0.0,
            };
            *w = (v * norm) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_tile_the_spectrum() {
        let f = slaney_filters(128, 400, 16000);
        let bins = 201;
        // every band has weight, and bands meet where they cross
        assert!(f.chunks_exact(bins).all(|row| row.iter().any(|&w| w > 0.0)));
        assert_eq!(f[bins - 1], 0.0);
        assert!(f[..bins].iter().all(|&w| w >= 0.0));
    }

    /// Three tones of 300, 1234 and 3500 Hz, one second at 16 kHz padded to
    /// 99 frames, against llama.cpp's front end ported to NumPy in float64:
    /// the bands each tone falls in, a quiet band, and the last frame, which
    /// the padding cuts short.
    #[test]
    fn matches_the_reference_front_end() {
        let tau = 2.0 * PI / 16000.0;
        let mut x: Vec<f32> = (0..16000)
            .map(|i| {
                let t = i as f64 * tau;
                (0.5 * (300.0 * t).sin() + 0.3 * (1234.0 * t).sin() + 0.2 * (3500.0 * t).sin())
                    as f32
            })
            .collect();
        x.resize(16080, 0.0);
        let mel = Frontend::new(400, 160, 128, 16000, 1e-12).log_mel(&x);
        assert_eq!(mel.frames, 99);
        let want = [
            (5, [-2.86036, -2.86059, -1.24120]),
            (12, [1.38468, 1.38467, 1.35263]),
            (30, [-5.30653, -5.26132, -3.40076]),
            (50, [1.11746, 1.11746, 1.09498]),
            (51, [1.29798, 1.29799, 1.25636]),
            (93, [0.32560, 0.32560, 0.32284]),
            (94, [0.69308, 0.69308, 0.67724]),
        ];
        for (band, values) in want {
            for (frame, w) in [0, 40, 98].into_iter().zip(values) {
                let got = mel.data[band * mel.frames + frame];
                assert!(
                    (got - w).abs() < 2e-3,
                    "band {band} frame {frame}: {got} vs {w}"
                );
            }
        }
    }

    #[test]
    fn a_tone_lands_in_its_band() {
        let front = Frontend::new(400, 160, 128, 16000, 1e-12);
        let tone: Vec<f32> = (0..16000)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / 16000.0).sin() as f32)
            .collect();
        let mel = front.log_mel(&tone);
        assert_eq!((mel.n_mel, mel.frames), (128, 98));
        let column: Vec<f32> = (0..128).map(|m| mel.data[m * mel.frames + 50]).collect();
        let peak = (0..128)
            .max_by(|&a, &b| column[a].total_cmp(&column[b]))
            .unwrap();
        // 1 kHz is mel 15 of 45.2 at 8 kHz: the centre of band 42 of 128
        assert!((41..=43).contains(&peak), "peak band {peak}");
    }
}
