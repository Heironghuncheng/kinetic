//! The LFM3-VL vision tower: 16-pixel patches, then blocks that mix patches
//! either with a gated 3x3 depthwise convolution over the patch grid or with
//! attention under 2-D rotary positions, each followed by a SwiGLU
//! feed-forward. A layer norm and a two-layer GELU projection turn each 2x2
//! block of patches into one language-model embedding.

use kinetic_cpu::{gelu_erf, matmul, matmul_many};
use kinetic_quant::Matrix;
use rayon::prelude::*;

use crate::loader::Loader;
use crate::ops::{add, attention, patches, LayerNorm, Linear, RmsNorm};
use crate::preprocess::target_size;
use crate::resample::{resize, Filter};
use crate::{Embeddings, Error, Pixels, Projector, RgbImage};

/// Patches a side merged into one image token.
const MERGE: usize = 2;

const ROPE_BASE: f32 = 1_000_000.0;

/// Most image tokens an image gets unless asked for more, as in llama.cpp.
const MAX_TOKENS: usize = 46 * 46;

const PROJECTOR_NORM_EPS: f32 = 1e-6;

/// Gated depthwise convolution: the input projection gives a gate, a value
/// and a signal; the convolved product of gate and signal scales the value.
struct Conv<'a> {
    in_proj: Matrix<'a>,
    /// One 3x3 kernel per channel, rows then columns.
    kernel: Vec<f32>,
    out_proj: Matrix<'a>,
}

struct Attention<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    out: Matrix<'a>,
}

enum Mixer<'a> {
    Conv(Conv<'a>),
    Attention(Attention<'a>),
}

struct Block<'a> {
    norm1: RmsNorm,
    mixer: Mixer<'a>,
    norm2: RmsNorm,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

struct Lfm3Vl<'a> {
    patch: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    /// Both temporal slices of the patch embedding; a still image feeds the
    /// same pixels to each.
    patch_embd: [Matrix<'a>; 2],
    patch_norm: RmsNorm,
    blocks: Vec<Block<'a>>,
    projector_norm: LayerNorm,
    projector: [Linear<'a>; 2],
    mean: [f32; 3],
    std: [f32; 3],
    filter: Filter,
    /// Image tokens the processor allows, fewest and most.
    tokens: (usize, usize),
}

/// Reads the `lfm3vl` encoder from a projector file.
pub fn load<'a>(l: &Loader<'a>) -> Result<Box<dyn Projector<'a> + 'a>, Error> {
    let n_embd = l.usize("clip.vision.embedding_length")?;
    let n_ff = l.usize("clip.vision.feed_forward_length")?;
    let n_head = l.usize("clip.vision.attention.head_count")?;
    let n_head_kv = l.usize("clip.vision.attention.head_count_kv")?;
    let patch = l.usize("clip.vision.patch_size")?;
    let n_out = l.usize("clip.vision.projection_dim")?;
    let eps = l.f32("clip.vision.attention.layer_norm_epsilon")?;
    if l.usize("clip.vision.spatial_merge_size")? != MERGE {
        return Err(Error("lfm3vl merges 2x2 patches only".into()));
    }
    let algo = l.value("clip.vision.image_resize_algo")?.as_str();
    let filter = algo
        .and_then(Filter::parse)
        .ok_or_else(|| Error(format!("unsupported image resize {algo:?}")))?;
    let area = (patch * MERGE).pow(2);
    let min_pixels = l.usize("clip.vision.image_min_pixels")?;
    let max_pixels = l.usize("clip.vision.image_max_pixels")?;
    if min_pixels == 0 || max_pixels < min_pixels {
        return Err(Error(format!(
            "invalid image pixel limits {min_pixels}..{max_pixels}"
        )));
    }

    let hd = n_embd / n_head;
    let norm = |name: &str, len| -> Result<RmsNorm, Error> {
        Ok(RmsNorm {
            w: l.vector(&format!("{name}.weight"), len)?,
            eps,
        })
    };
    let blocks = (0..l.usize("clip.vision.block_count")?)
        .map(|i| {
            let t = |s: &str| format!("v.blk.{i}.{s}");
            let mixer = if l.tensor(&t("conv2d_in_proj.weight")).is_ok() {
                Mixer::Conv(Conv {
                    in_proj: l.matrix(&t("conv2d_in_proj.weight"), n_embd, 3 * n_embd)?,
                    kernel: l.vector(&t("conv2d_spatial.weight"), 9 * n_embd)?,
                    out_proj: l.matrix(&t("conv2d_out_proj.weight"), n_embd, n_embd)?,
                })
            } else {
                let kv = n_head_kv * hd;
                Mixer::Attention(Attention {
                    q: l.matrix(&t("attn_q.weight"), n_embd, n_embd)?,
                    k: l.matrix(&t("attn_k.weight"), n_embd, kv)?,
                    v: l.matrix(&t("attn_v.weight"), n_embd, kv)?,
                    q_norm: norm(&t("attn_q_norm"), hd).ok(),
                    k_norm: norm(&t("attn_k_norm"), hd).ok(),
                    out: l.matrix(&t("attn_out.weight"), n_embd, n_embd)?,
                })
            };
            Ok(Block {
                norm1: norm(&t("ln1"), n_embd)?,
                mixer,
                norm2: norm(&t("ln2"), n_embd)?,
                gate: l.matrix(&t("ffn_gate.weight"), n_embd, n_ff)?,
                up: l.matrix(&t("ffn_up.weight"), n_embd, n_ff)?,
                down: l.matrix(&t("ffn_down.weight"), n_ff, n_embd)?,
            })
        })
        .collect::<Result<_, Error>>()?;

    let pixels = 3 * patch * patch;
    let merged = n_embd * MERGE * MERGE;
    let linear = |name: &str, cols, rows| -> Result<Linear<'a>, Error> {
        Ok(Linear {
            w: l.matrix(&format!("{name}.weight"), cols, rows)?,
            b: l.vector(&format!("{name}.bias"), rows)?,
        })
    };
    Ok(Box::new(Lfm3Vl {
        patch,
        n_embd,
        n_head,
        n_head_kv,
        patch_embd: [
            l.patch_matrix("v.patch_embd.weight", pixels, n_embd)?,
            l.patch_matrix("v.patch_embd.weight.1", pixels, n_embd)?,
        ],
        patch_norm: norm("v.embedding_norm", n_embd)?,
        blocks,
        projector_norm: LayerNorm {
            w: l.vector("mm.input_norm.weight", n_embd)?,
            b: l.vector("mm.input_norm.bias", n_embd)?,
            eps: PROJECTOR_NORM_EPS,
        },
        projector: [
            linear("mm.0", merged, merged)?,
            linear("mm.2", merged, n_out)?,
        ],
        mean: l.rgb("clip.vision.image_mean")?,
        std: l.rgb("clip.vision.image_std")?,
        filter,
        tokens: (min_pixels / area, (max_pixels / area).min(4096)),
    }))
}

impl<'a> Projector<'a> for Lfm3Vl<'a> {
    fn n_embd_out(&self) -> usize {
        self.projector[1].w.rows
    }

    fn prepare(&self, img: &RgbImage, max_tokens: usize) -> Pixels {
        let token = self.patch * MERGE;
        let most = self.tokens.1.min(max_tokens.min(MAX_TOKENS)).max(1);
        let fewest = self.tokens.0.min(most);
        let (w, h) = target_size(
            img.width() as usize,
            img.height() as usize,
            token,
            (fewest * token * token, most * token * token),
            true,
        );
        let resized = resize(img, self.filter, w, h);
        Pixels::normalized(&resized, self.mean, self.std)
    }

    /// Sides must be multiples of two patches.
    fn encode(&self, pixels: &Pixels) -> Result<Embeddings, Error> {
        let token = self.patch * MERGE;
        if !pixels.width.is_multiple_of(token) || !pixels.height.is_multiple_of(token) {
            return Err(Error(format!(
                "image of {}x{} is not a multiple of {token} pixels a side",
                pixels.width, pixels.height
            )));
        }
        let (cols, rows) = (pixels.width / self.patch, pixels.height / self.patch);
        let grid: Vec<(usize, usize)> = (0..rows)
            .flat_map(|y| (0..cols).map(move |x| (x, y)))
            .collect();
        let mut x = self.embed_patches(pixels, &grid);
        let d = self.n_embd;
        for b in &self.blocks {
            let mut h = x.clone();
            b.norm1.apply(&mut h, d);
            let mixed = match &b.mixer {
                Mixer::Conv(c) => c.forward(&h, d, cols),
                Mixer::Attention(a) => self.attend(a, &h, &grid),
            };
            add(&mut x, &mixed);

            h.copy_from_slice(&x);
            b.norm2.apply(&mut h, d);
            let mut gate = vec![0.0; grid.len() * b.gate.rows];
            let mut up = vec![0.0; gate.len()];
            matmul_many(&[&b.gate, &b.up], &h, &mut [&mut gate, &mut up]);
            gate.par_iter_mut()
                .zip(&up)
                .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
            add(&mut x, &project(&b.down, &gate));
        }

        self.projector_norm.apply(&mut x);
        let mut h = self.projector[0].forward(&merge_blocks(&x, d, cols, rows));
        h.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
        Ok(Embeddings {
            rows: self.projector[1].forward(&h),
            width: cols / MERGE,
            height: rows / MERGE,
        })
    }
}

impl Lfm3Vl<'_> {
    /// Normalized patch embeddings, one row per patch of `grid`.
    fn embed_patches(&self, pixels: &Pixels, grid: &[(usize, usize)]) -> Vec<f32> {
        let patches = patches(pixels, self.patch, grid);
        let mut x = vec![0.0; grid.len() * self.n_embd];
        let mut x1 = vec![0.0; x.len()];
        matmul_many(
            &[&self.patch_embd[0], &self.patch_embd[1]],
            &patches,
            &mut [&mut x, &mut x1],
        );
        add(&mut x, &x1);
        self.patch_norm.apply(&mut x, self.n_embd);
        x
    }

    /// Grouped-query attention over all patches; each key and value head
    /// serves `n_head / n_head_kv` query heads.
    fn attend(&self, a: &Attention, h: &[f32], grid: &[(usize, usize)]) -> Vec<f32> {
        let d = self.n_embd;
        let hd = d / self.n_head;
        let (mut q, mut k, v) = (project(&a.q, h), project(&a.k, h), project(&a.v, h));
        if let Some(n) = &a.q_norm {
            n.apply(&mut q, hd);
        }
        if let Some(n) = &a.k_norm {
            n.apply(&mut k, hd);
        }
        rotate(&mut q, hd, grid);
        rotate(&mut k, hd, grid);
        let kv = self.n_head_kv * hd;
        let group = self.n_head / self.n_head_kv;
        let mut qkv = vec![0.0; grid.len() * 3 * d];
        qkv.par_chunks_exact_mut(3 * d)
            .enumerate()
            .for_each(|(t, row)| {
                let (rq, rest) = row.split_at_mut(d);
                let (rk, rv) = rest.split_at_mut(d);
                rq.copy_from_slice(&q[t * d..][..d]);
                for head in 0..self.n_head {
                    let src = t * kv + head / group * hd;
                    rk[head * hd..][..hd].copy_from_slice(&k[src..][..hd]);
                    rv[head * hd..][..hd].copy_from_slice(&v[src..][..hd]);
                }
            });
        project(&a.out, &attention(&qkv, self.n_head, hd))
    }
}

impl Conv<'_> {
    /// Runs on rows of `d` values over a grid of `cols` patches a row.
    fn forward(&self, h: &[f32], d: usize, cols: usize) -> Vec<f32> {
        let p = project(&self.in_proj, h);
        let n = h.len() / d;
        let rows = n / cols;
        let gated: Vec<f32> = p
            .par_chunks_exact(3 * d)
            .flat_map_iter(|r| r[..d].iter().zip(&r[2 * d..]).map(|(a, b)| a * b))
            .collect();
        let mut out = vec![0.0; n * d];
        out.par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(i, out)| {
                let (x, y) = (i % cols, i / cols);
                for ky in 0..3 {
                    for kx in 0..3 {
                        let (sx, sy) = ((x + kx).wrapping_sub(1), (y + ky).wrapping_sub(1));
                        if sx >= cols || sy >= rows {
                            continue;
                        }
                        let src = &gated[(sy * cols + sx) * d..][..d];
                        for (c, o) in out.iter_mut().enumerate() {
                            *o += self.kernel[c * 9 + ky * 3 + kx] * src[c];
                        }
                    }
                }
                let value = &p[i * 3 * d + d..][..d];
                out.iter_mut().zip(value).for_each(|(o, v)| *o *= v);
            });
        project(&self.out_proj, &out)
    }
}

/// `x W^T` for every row of `x`.
fn project(w: &Matrix, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0; x.len() / w.cols * w.rows];
    matmul(w, x, &mut y);
    y
}

/// Rotates every head of `hd` values by the patch's row (first quarter of
/// the head's pairs) and column (second quarter), value `i` of the first
/// half pairing with `i + hd / 2`.
fn rotate(x: &mut [f32], hd: usize, grid: &[(usize, usize)]) {
    let (half, quarter) = (hd / 2, hd / 4);
    let freqs: Vec<f32> = (0..quarter)
        .map(|i| ROPE_BASE.powf(-(i as f32) / quarter as f32))
        .collect();
    let width = x.len() / grid.len();
    x.par_chunks_exact_mut(width)
        .zip(grid)
        .for_each(|(row, &(px, py))| {
            let angles: Vec<(f32, f32)> = (0..half)
                .map(|i| {
                    let pos = if i < quarter { py } else { px };
                    (pos as f32 * freqs[i % quarter]).sin_cos()
                })
                .collect();
            for head in row.chunks_exact_mut(hd) {
                for (i, &(sin, cos)) in angles.iter().enumerate() {
                    let (a, b) = (head[i], head[i + half]);
                    head[i] = a * cos - b * sin;
                    head[i + half] = a * sin + b * cos;
                }
            }
        });
}

/// Rows of a `cols x rows` patch grid regrouped so that each 2x2 block's
/// four rows, row by row, form one row; blocks in row-major order.
fn merge_blocks(x: &[f32], d: usize, cols: usize, rows: usize) -> Vec<f32> {
    let (bc, br) = (cols / MERGE, rows / MERGE);
    let mut out = vec![0.0; x.len()];
    out.par_chunks_exact_mut(MERGE * MERGE * d)
        .enumerate()
        .for_each(|(b, out)| {
            let (bx, by) = (b % bc, b / bc);
            for (j, out) in out.chunks_exact_mut(d).enumerate() {
                let (px, py) = (bx * MERGE + j % MERGE, by * MERGE + j / MERGE);
                out.copy_from_slice(&x[(py * cols + px) * d..][..d]);
            }
        });
    debug_assert_eq!(out.len(), bc * br * MERGE * MERGE * d);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_merge_row_by_row() {
        // a 4x2 grid of one-value rows numbered in raster order
        let x: Vec<f32> = (0..8).map(|v| v as f32).collect();
        assert_eq!(
            merge_blocks(&x, 1, 4, 2),
            [0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]
        );
    }

    #[test]
    fn rotation_leaves_the_origin_alone_and_keeps_norms() {
        let hd = 8;
        let base: Vec<f32> = (0..2 * hd).map(|v| v as f32 - 5.0).collect();
        let mut x = base.clone();
        rotate(&mut x, hd, &[(0, 0), (3, 2)]);
        assert_eq!(x[..hd], base[..hd]);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((norm(&x[hd..]) - norm(&base[hd..])).abs() < 1e-3);
        assert_ne!(x[hd..], base[hd..]);
    }
}
