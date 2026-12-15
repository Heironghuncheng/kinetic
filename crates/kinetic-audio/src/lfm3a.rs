//! The LFM3-Audio encoder: a causal convolution stack that shortens 128-band
//! log-mel frames eightfold, LFM2-style blocks of short convolutions and
//! sliding-window attention, and a two-layer GELU projection to the language
//! model's width. Everything looks back only, so a clip encodes the same
//! whole or in pieces.

use kinetic_cpu::gelu_erf;
use kinetic_quant::Matrix;
use rayon::prelude::*;

use crate::loader::Loader;
use crate::mel::{Frontend, Mel};
use crate::ops::{add, layer_norm, project, rms_norm, silu};
use crate::{Embeddings, Encoder, Error};

const RATE: u32 = 16000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const MEL_FLOOR: f64 = 1e-12;

const ROPE_BASE: f32 = 1_000_000.0;
const PROJECTOR_NORM_EPS: f32 = 1e-5;

/// A 3x3 convolution with stride 2 over (frequency, time), or the 1x1 one
/// after it.
struct Conv {
    /// Output channels of `taps` weights each: input channels, then kernel
    /// rows (frequency) and columns (time).
    w: Vec<f32>,
    b: Vec<f32>,
    depthwise: bool,
}

struct Attention<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Matrix<'a>,
}

/// A causal depthwise convolution between gated projections.
struct ShortConv<'a> {
    in_proj: Matrix<'a>,
    /// Taps per channel, oldest first.
    kernel: Vec<f32>,
    taps: usize,
    out_proj: Matrix<'a>,
}

enum Mixer<'a> {
    Conv(ShortConv<'a>),
    Attention(Attention<'a>),
}

struct Block<'a> {
    norm1: Vec<f32>,
    mixer: Mixer<'a>,
    norm2: Vec<f32>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

struct Lfm3a<'a> {
    frontend: Frontend,
    n_mel: usize,
    /// First convolution, then (depthwise, pointwise) pairs.
    downsample: [Conv; 5],
    downsample_out: (Matrix<'a>, Vec<f32>),
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    window: usize,
    eps: f32,
    blocks: Vec<Block<'a>>,
    post_norm: Vec<f32>,
    projector_norm: (Vec<f32>, Vec<f32>),
    projector: [(Matrix<'a>, Vec<f32>); 2],
}

/// Reads the `lfm3a` encoder from a projector file.
pub fn load<'a>(l: &Loader<'a>) -> Result<Box<dyn Encoder + 'a>, Error> {
    let n_embd = l.usize("clip.audio.embedding_length")?;
    let n_ff = l.usize("clip.audio.feed_forward_length")?;
    let n_head = l.usize("clip.audio.attention.head_count")?;
    let n_head_kv = l.usize("clip.audio.attention.head_count_kv")?;
    let n_out = l.usize("clip.audio.projection_dim")?;
    let n_mel = l.usize("clip.audio.num_mel_bins")?;
    let window = l.usize("clip.audio.window_size")?;
    let eps = l.f32("clip.audio.attention.layer_norm_epsilon")?;
    if window == 0 || !n_mel.is_multiple_of(8) {
        return Err(Error(format!(
            "unsupported audio window {window} or {n_mel} mel bands"
        )));
    }
    let channels = l.tensor("a.conv1d.0.bias")?.elements() as usize;
    let conv = |i: usize, taps: usize, depthwise: bool| -> Result<Conv, Error> {
        Ok(Conv {
            w: l.vector(&format!("a.conv1d.{i}.weight"), channels * taps)?,
            b: l.vector(&format!("a.conv1d.{i}.bias"), channels)?,
            depthwise,
        })
    };
    let linear = |name: &str, cols, rows| -> Result<(Matrix<'a>, Vec<f32>), Error> {
        Ok((
            l.matrix(&format!("{name}.weight"), cols, rows)?,
            l.vector(&format!("{name}.bias"), rows)?,
        ))
    };

    let hd = n_embd / n_head;
    let blocks = (0..l.usize("clip.audio.block_count")?)
        .map(|i| {
            let t = |s: &str| format!("a.blk.{i}.{s}");
            let mixer = if l.tensor(&t("conv_dw.weight")).is_ok() {
                let taps = l.tensor(&t("conv_dw.weight"))?.dims[0] as usize;
                Mixer::Conv(ShortConv {
                    in_proj: l.matrix(&t("conv_pw1.weight"), n_embd, 3 * n_embd)?,
                    kernel: l.vector(&t("conv_dw.weight"), taps * n_embd)?,
                    taps,
                    out_proj: l.matrix(&t("conv_pw2.weight"), n_embd, n_embd)?,
                })
            } else {
                let kv = n_head_kv * hd;
                Mixer::Attention(Attention {
                    q: l.matrix(&t("attn_q.weight"), n_embd, n_embd)?,
                    k: l.matrix(&t("attn_k.weight"), n_embd, kv)?,
                    v: l.matrix(&t("attn_v.weight"), n_embd, kv)?,
                    q_norm: l.vector(&t("attn_q_norm.weight"), hd)?,
                    k_norm: l.vector(&t("attn_k_norm.weight"), hd)?,
                    out: l.matrix(&t("attn_out.weight"), n_embd, n_embd)?,
                })
            };
            Ok(Block {
                norm1: l.vector(&t("ln1.weight"), n_embd)?,
                mixer,
                norm2: l.vector(&t("ln2.weight"), n_embd)?,
                gate: l.matrix(&t("ffn_gate.weight"), n_embd, n_ff)?,
                up: l.matrix(&t("ffn_up.weight"), n_embd, n_ff)?,
                down: l.matrix(&t("ffn_down.weight"), n_ff, n_embd)?,
            })
        })
        .collect::<Result<_, Error>>()?;

    Ok(Box::new(Lfm3a {
        frontend: Frontend::new(N_FFT, HOP, n_mel, RATE, MEL_FLOOR),
        n_mel,
        downsample: [
            conv(0, 9, false)?,
            conv(2, 9, true)?,
            conv(3, channels, false)?,
            conv(5, 9, true)?,
            conv(6, channels, false)?,
        ],
        downsample_out: linear("a.pre_encode.out", channels * n_mel / 8, n_embd)?,
        n_embd,
        n_head,
        n_head_kv,
        window,
        eps,
        blocks,
        post_norm: l.vector("a.post_ln.weight", n_embd)?,
        projector_norm: (
            l.vector("mm.a.mlp.0.weight", n_embd)?,
            l.vector("mm.a.mlp.0.bias", n_embd)?,
        ),
        projector: [
            linear("mm.a.mlp.1", n_embd, n_out)?,
            linear("mm.a.mlp.3", n_out, n_out)?,
        ],
    }))
}

impl Encoder for Lfm3a<'_> {
    fn n_embd_out(&self) -> usize {
        self.projector[1].0.rows
    }

    fn sample_rate(&self) -> u32 {
        RATE
    }

    /// Pads the clip on the right so the last frame takes its last sample,
    /// and scales the log-mel energies by `(x + 4) / 4`.
    fn prepare(&self, samples: &[f32]) -> Mel {
        let mut mel = self.frontend.log_mel(&padded(samples));
        mel.data.iter_mut().for_each(|v| *v = (*v + 4.0) / 4.0);
        mel
    }

    fn encode(&self, mel: &Mel) -> Result<Embeddings, Error> {
        if mel.n_mel != self.n_mel || mel.frames == 0 {
            return Err(Error(format!(
                "spectrogram of {} bands, the encoder takes {}",
                mel.n_mel, self.n_mel
            )));
        }
        let mut x = self.downsample(mel);
        let d = self.n_embd;
        for b in &self.blocks {
            let mut h = x.clone();
            rms_norm(&mut h, &b.norm1, self.eps);
            let mixed = match &b.mixer {
                Mixer::Conv(c) => c.forward(&h, d),
                Mixer::Attention(a) => self.attend(a, &h),
            };
            add(&mut x, &mixed);

            h.copy_from_slice(&x);
            rms_norm(&mut h, &b.norm2, self.eps);
            let mut gate = project(&b.gate, None, &h);
            let up = project(&b.up, None, &h);
            gate.par_iter_mut()
                .zip(&up)
                .for_each(|(g, u)| *g = silu(*g) * u);
            add(&mut x, &project(&b.down, None, &gate));
        }
        rms_norm(&mut x, &self.post_norm, self.eps);
        let (w, b) = &self.projector_norm;
        layer_norm(&mut x, w, b, PROJECTOR_NORM_EPS);
        let [(w1, b1), (w2, b2)] = &self.projector;
        let mut h = project(w1, Some(b1), &x);
        h.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
        let rows = project(w2, Some(b2), &h);
        Ok(Embeddings {
            len: rows.len() / w2.rows,
            rows,
        })
    }
}

impl Lfm3a<'_> {
    /// Three stride-2 convolutions with SiLU, each looking one frame back,
    /// then a projection of every remaining frame's channels and bands.
    fn downsample(&self, mel: &Mel) -> Vec<f32> {
        let [c0, dw1, pw1, dw2, pw2] = &self.downsample;
        let mut x = Plane {
            data: mel.data.clone(),
            channels: 1,
            bands: mel.n_mel,
            frames: mel.frames,
        };
        x = x.strided(c0);
        x = x.strided(dw1).pointwise(pw1);
        x = x.strided(dw2).pointwise(pw2);
        let (w, b) = &self.downsample_out;
        let per_frame = x.channels * x.bands;
        let mut rows = vec![0.0; x.frames * per_frame];
        rows.par_chunks_exact_mut(per_frame)
            .enumerate()
            .for_each(|(t, row)| {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = x.data[j * x.frames + t];
                }
            });
        project(w, Some(b), &rows)
    }

    /// Causal grouped-query attention over the last `window` positions.
    fn attend(&self, a: &Attention, h: &[f32]) -> Vec<f32> {
        let d = self.n_embd;
        let hd = d / self.n_head;
        let kv = self.n_head_kv * hd;
        let group = self.n_head / self.n_head_kv;
        let (mut q, mut k, v) = (
            project(&a.q, None, h),
            project(&a.k, None, h),
            project(&a.v, None, h),
        );
        rms_norm(&mut q, &a.q_norm, self.eps);
        rms_norm(&mut k, &a.k_norm, self.eps);
        rotate(&mut q, hd, d);
        rotate(&mut k, hd, kv);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; q.len()];
        out.par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(t, out)| {
                let first = (t + 1).saturating_sub(self.window);
                let mut scores = vec![0.0f32; t + 1 - first];
                for (head, out) in out.chunks_exact_mut(hd).enumerate() {
                    let qh = &q[t * d + head * hd..][..hd];
                    let off = head / group * hd;
                    for (s, j) in scores.iter_mut().zip(first..=t) {
                        let kj = &k[j * kv + off..][..hd];
                        *s = qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    kinetic_cpu::softmax(&mut scores);
                    for (&s, j) in scores.iter().zip(first..=t) {
                        let vj = &v[j * kv + off..][..hd];
                        out.iter_mut().zip(vj).for_each(|(o, v)| *o += s * v);
                    }
                }
            });
        project(&a.out, None, &out)
    }
}

impl ShortConv<'_> {
    fn forward(&self, h: &[f32], d: usize) -> Vec<f32> {
        let p = project(&self.in_proj, None, h);
        let gated: Vec<f32> = p
            .par_chunks_exact(3 * d)
            .flat_map_iter(|r| r[..d].iter().zip(&r[2 * d..]).map(|(b, x)| b * x))
            .collect();
        let n = h.len() / d;
        let mut out = vec![0.0; n * d];
        out.par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(t, out)| {
                for (c, o) in out.iter_mut().enumerate() {
                    let taps = &self.kernel[c * self.taps..][..self.taps];
                    let back = self.taps - 1;
                    *o = (0..self.taps)
                        .filter(|&j| t + j >= back)
                        .map(|j| taps[j] * gated[(t + j - back) * d + c])
                        .sum();
                }
                let gate = &p[t * 3 * d + d..][..d];
                out.iter_mut().zip(gate).for_each(|(o, g)| *o *= g);
            });
        project(&self.out_proj, None, &out)
    }
}

/// Channels of `bands x frames` values, frames fastest.
struct Plane {
    data: Vec<f32>,
    channels: usize,
    bands: usize,
    frames: usize,
}

impl Plane {
    /// A 3x3 stride-2 convolution padded one band on each side and one frame
    /// before, then SiLU unless a pointwise convolution follows.
    fn strided(&self, conv: &Conv) -> Plane {
        let out_channels = conv.b.len();
        let (bands, frames) = (self.bands.div_ceil(2), self.frames.div_ceil(2));
        let plane = bands * frames;
        let mut data = vec![0.0; out_channels * plane];
        data.par_chunks_exact_mut(plane)
            .enumerate()
            .for_each(|(co, out)| {
                let inputs = match conv.depthwise {
                    true => co..co + 1,
                    false => 0..self.channels,
                };
                for (i, ci) in inputs.enumerate() {
                    let at = match conv.depthwise {
                        true => co * 9,
                        false => (co * self.channels + i) * 9,
                    };
                    let w = &conv.w[at..][..9];
                    let src = &self.data[ci * self.bands * self.frames..];
                    for (f, row) in out.chunks_exact_mut(frames).enumerate() {
                        for kh in 0..3 {
                            let band = (2 * f + kh).wrapping_sub(1);
                            if band >= self.bands {
                                continue;
                            }
                            let src = &src[band * self.frames..][..self.frames];
                            for (t, o) in row.iter_mut().enumerate() {
                                for kw in 0..3 {
                                    let frame = (2 * t + kw).wrapping_sub(1);
                                    if frame < self.frames {
                                        *o += w[kh * 3 + kw] * src[frame];
                                    }
                                }
                            }
                        }
                    }
                }
                let then_pointwise = conv.depthwise;
                out.iter_mut().for_each(|v| {
                    *v += conv.b[co];
                    if !then_pointwise {
                        *v = silu(*v);
                    }
                });
            });
        Plane {
            data,
            channels: out_channels,
            bands,
            frames,
        }
    }

    /// A 1x1 convolution mixing channels, then SiLU.
    fn pointwise(&self, conv: &Conv) -> Plane {
        let plane = self.bands * self.frames;
        let mut data = vec![0.0; conv.b.len() * plane];
        data.par_chunks_exact_mut(plane)
            .enumerate()
            .for_each(|(co, out)| {
                let w = &conv.w[co * self.channels..][..self.channels];
                out.iter_mut().for_each(|v| *v = conv.b[co]);
                for (ci, &w) in w.iter().enumerate() {
                    let src = &self.data[ci * plane..][..plane];
                    out.iter_mut().zip(src).for_each(|(o, s)| *o += w * s);
                }
                out.iter_mut().for_each(|v| *v = silu(*v));
            });
        Plane {
            data,
            channels: conv.b.len(),
            bands: self.bands,
            frames: self.frames,
        }
    }
}

/// `samples` with zeros after them up to the end of their last frame.
fn padded(samples: &[f32]) -> Vec<f32> {
    let n = match samples.len() {
        n if n > N_FFT => n + (HOP - (n - N_FFT) % HOP) % HOP,
        _ => N_FFT,
    };
    let mut padded = samples.to_vec();
    padded.resize(n, 0.0);
    padded
}

/// Rotates every head of `hd` values in rows of `width` by the row's
/// position, value `i` of the first half pairing with `i + hd / 2`.
fn rotate(x: &mut [f32], hd: usize, width: usize) {
    let half = hd / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| ROPE_BASE.powf(-((2 * i) as f32) / hd as f32))
        .collect();
    x.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(pos, row)| {
            let angles: Vec<(f32, f32)> =
                freqs.iter().map(|f| (pos as f32 * f).sin_cos()).collect();
            for head in row.chunks_exact_mut(hd) {
                for (i, &(sin, cos)) in angles.iter().enumerate() {
                    let (a, b) = (head[i], head[i + half]);
                    head[i] = a * cos - b * sin;
                    head[i + half] = a * sin + b * cos;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_ends_on_a_frame() {
        assert_eq!(padded(&[1.0; 16000]).len(), 16080);
        assert_eq!(padded(&[1.0; 560]).len(), 560);
        assert_eq!(padded(&[1.0; 10]).len(), N_FFT);
    }

    #[test]
    fn output_rows_are_an_eighth_of_the_frames_rounded_up() {
        let plane = |frames| Plane {
            data: vec![0.0; 16 * frames],
            channels: 1,
            bands: 16,
            frames,
        };
        let conv = Conv {
            w: vec![1.0; 9],
            b: vec![0.0],
            depthwise: true,
        };
        for (frames, rows) in [(441, 56), (8, 1), (9, 2), (3000, 375)] {
            let x = plane(frames).strided(&conv).strided(&conv).strided(&conv);
            assert_eq!((x.frames, x.bands), (rows, 2), "{frames} frames");
        }
    }

    #[test]
    fn rotation_turns_pairs_by_position() {
        let mut x = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        rotate(&mut x, 4, 4);
        assert_eq!(&x[..4], &[1.0, 0.0, 0.0, 0.0]);
        let (sin, cos) = 1f32.sin_cos();
        assert!((x[4] - cos).abs() < 1e-6 && (x[6] - sin).abs() < 1e-6);
    }
}
