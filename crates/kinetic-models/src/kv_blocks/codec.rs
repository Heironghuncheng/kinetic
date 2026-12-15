//! Lossy formats for tiles of cached rows, after KVarN (Muller et al.,
//! 2026, arXiv:2606.03458): every row turned by a Hadamard transform, the
//! tile balanced by scales per column and per row until their variances
//! match, then each row rounded in groups. A row decodes alone, with the
//! tile's column scales.

use half::f16;

/// How a tile's balanced rows are rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Four levels from each group's least value to its greatest, the
    /// 2-bit format of KVarN.
    TwoBit,
    /// -1, 0 or +1 times each group's mean magnitude, five to a byte.
    Ternary,
    /// Signed bytes times each group's greatest magnitude over 127.
    Q8,
}

/// Rows of `dim` values, a power of two, rounded in groups of `group`.
#[derive(Clone, Copy, Debug)]
pub struct TileCodec {
    pub rounding: Rounding,
    pub rows: usize,
    pub dim: usize,
    pub group: usize,
}

/// Balancing rounds; the best one is kept.
const ROUNDS: usize = 8;
/// Bounds of a log scale and of a variance, as in KVarN.
const LOG_SCALE: (f32, f32) = (-0.3, 10.0);
const VARIANCE: (f32, f32) = (1e-8, 1e8);

impl TileCodec {
    fn groups(&self) -> usize {
        self.dim / self.group
    }

    fn code_bytes(&self) -> usize {
        match self.rounding {
            Rounding::TwoBit => self.dim / 4,
            Rounding::Ternary => self.groups() * self.group.div_ceil(5),
            Rounding::Q8 => self.dim,
        }
    }

    /// Bytes of one encoded row: its scale, its groups' parameters and its
    /// codes.
    fn row_bytes(&self) -> usize {
        let params = match self.rounding {
            Rounding::TwoBit => 4,
            Rounding::Ternary | Rounding::Q8 => 2,
        };
        2 + params * self.groups() + self.code_bytes()
    }

    /// Bytes of an encoded tile.
    pub fn tile_bytes(&self) -> usize {
        2 * self.dim + self.rows * self.row_bytes()
    }

    /// Encodes `tile`, `rows` rows of `dim` values, into `out`.
    pub fn encode(&self, tile: &[f32], out: &mut [u8]) {
        let (rows, dim) = (self.rows, self.dim);
        let mut t = tile.to_vec();
        let norm = 1.0 / (dim as f32).sqrt();
        for row in t.chunks_exact_mut(dim) {
            hadamard(row);
            row.iter_mut().for_each(|x| *x *= norm);
        }
        let (cols, row_scales) = balance(&t, rows, dim);
        let cols: Vec<f32> = cols.iter().map(|&c| f16::from_f32(c).to_f32()).collect();
        for (c, s) in out[..2 * dim].chunks_exact_mut(2).zip(&cols) {
            c.copy_from_slice(&f16::from_f32(*s).to_le_bytes());
        }
        let row_bytes = self.row_bytes();
        for (r, row) in t.chunks_exact(dim).enumerate() {
            let s = f16::from_f32(row_scales[r]);
            let balanced: Vec<f32> = row
                .iter()
                .zip(&cols)
                .map(|(x, c)| x / (c * s.to_f32()))
                .collect();
            let enc = &mut out[2 * dim + r * row_bytes..][..row_bytes];
            enc[..2].copy_from_slice(&s.to_le_bytes());
            self.round_row(&balanced, &mut enc[2..]);
        }
    }

    /// Decodes row `row` of an encoded tile into `out`.
    pub fn decode_row(&self, tile: &[u8], row: usize, out: &mut [f32]) {
        let dim = self.dim;
        let row_bytes = self.row_bytes();
        let enc = &tile[2 * dim + row * row_bytes..][..row_bytes];
        let s = half_at(enc, 0);
        self.unround_row(&enc[2..], out);
        for (c, x) in out.iter_mut().enumerate() {
            *x *= s * half_at(tile, c);
        }
        hadamard(out);
        let norm = 1.0 / (dim as f32).sqrt();
        out.iter_mut().for_each(|x| *x *= norm);
    }

    fn round_row(&self, row: &[f32], out: &mut [u8]) {
        let g = self.group;
        let (params, codes) = out.split_at_mut(out.len() - self.code_bytes());
        match self.rounding {
            Rounding::TwoBit => {
                codes.fill(0);
                for (i, xs) in row.chunks_exact(g).enumerate() {
                    let lo = xs.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let (lo, step) = (f16::from_f32(lo), f16::from_f32((hi - lo) / 3.0));
                    params[4 * i..][..2].copy_from_slice(&lo.to_le_bytes());
                    params[4 * i + 2..][..2].copy_from_slice(&step.to_le_bytes());
                    let (lo, step) = (lo.to_f32(), step.to_f32());
                    for (j, x) in xs.iter().enumerate() {
                        let q = if step > 0.0 {
                            ((x - lo) / step).round().clamp(0.0, 3.0) as u8
                        } else {
                            0
                        };
                        let at = i * g + j;
                        codes[at / 4] |= q << (2 * (at % 4));
                    }
                }
            }
            Rounding::Ternary => {
                let per = g.div_ceil(5);
                for (i, xs) in row.chunks_exact(g).enumerate() {
                    let mean = xs.iter().map(|x| x.abs()).sum::<f32>() / g as f32;
                    let s = f16::from_f32(mean);
                    params[2 * i..][..2].copy_from_slice(&s.to_le_bytes());
                    let s = s.to_f32();
                    for (k, five) in xs.chunks(5).enumerate() {
                        let mut byte = 0u8;
                        for x in five.iter().rev() {
                            let q = if s > 0.0 {
                                (x / s).round().clamp(-1.0, 1.0) as i8
                            } else {
                                0
                            };
                            byte = byte * 3 + (q + 1) as u8;
                        }
                        codes[i * per + k] = byte;
                    }
                }
            }
            Rounding::Q8 => {
                for (i, xs) in row.chunks_exact(g).enumerate() {
                    let most = xs.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    let s = f16::from_f32(most / 127.0);
                    params[2 * i..][..2].copy_from_slice(&s.to_le_bytes());
                    let s = s.to_f32();
                    for (c, x) in codes[i * g..][..g].iter_mut().zip(xs) {
                        let q = if s > 0.0 {
                            (x / s).round().clamp(-127.0, 127.0)
                        } else {
                            0.0
                        };
                        *c = q as i8 as u8;
                    }
                }
            }
        }
    }

    fn unround_row(&self, enc: &[u8], out: &mut [f32]) {
        let g = self.group;
        let (params, codes) = enc.split_at(enc.len() - self.code_bytes());
        match self.rounding {
            Rounding::TwoBit => {
                for (i, xs) in out.chunks_exact_mut(g).enumerate() {
                    let (lo, step) = (half_at(params, 2 * i), half_at(params, 2 * i + 1));
                    for (j, x) in xs.iter_mut().enumerate() {
                        let at = i * g + j;
                        *x = lo + step * f32::from(codes[at / 4] >> (2 * (at % 4)) & 3);
                    }
                }
            }
            Rounding::Ternary => {
                let per = g.div_ceil(5);
                for (i, xs) in out.chunks_exact_mut(g).enumerate() {
                    let s = half_at(params, i);
                    for (k, five) in xs.chunks_mut(5).enumerate() {
                        let mut byte = codes[i * per + k];
                        for x in five.iter_mut() {
                            *x = s * (f32::from(byte % 3) - 1.0);
                            byte /= 3;
                        }
                    }
                }
            }
            Rounding::Q8 => {
                for (i, xs) in out.chunks_exact_mut(g).enumerate() {
                    let s = half_at(params, i);
                    for (x, &c) in xs.iter_mut().zip(&codes[i * g..][..g]) {
                        *x = s * f32::from(c as i8);
                    }
                }
            }
        }
    }
}

/// The f16 at index `i` of little-endian `bytes`, as f32.
fn half_at(bytes: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]).to_f32()
}

/// The unnormalized fast Walsh-Hadamard transform, in place.
fn hadamard(x: &mut [f32]) {
    let mut h = 1;
    while h < x.len() {
        for i in (0..x.len()).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// Column and row scales that leave the tile's columns and rows with
/// variances as close as `ROUNDS` alternating rounds get them.
fn balance(t: &[f32], rows: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut lc, mut lr) = (vec![0.0f32; dim], vec![0.0f32; rows]);
    let scaled = |lc: &[f32], lr: &[f32]| -> Vec<f32> {
        let mut c = t.to_vec();
        for (r, row) in c.chunks_exact_mut(dim).enumerate() {
            for (x, l) in row.iter_mut().zip(lc) {
                *x /= (l + lr[r]).exp();
            }
        }
        c
    };
    let mut best = (imbalance(t, rows, dim), lc.clone(), lr.clone());
    for _ in 0..ROUNDS {
        let c = scaled(&lc, &lr);
        for (l, v) in lc.iter_mut().zip(column_variances(&c, rows, dim)) {
            *l = (*l + 0.5 * v.clamp(VARIANCE.0, VARIANCE.1).ln()).clamp(LOG_SCALE.0, LOG_SCALE.1);
        }
        let c = scaled(&lc, &lr);
        for (l, row) in lr.iter_mut().zip(c.chunks_exact(dim)) {
            let v = variance(row.iter().copied());
            *l = (*l + 0.5 * v.clamp(VARIANCE.0, VARIANCE.1).ln()).clamp(LOG_SCALE.0, LOG_SCALE.1);
        }
        let score = imbalance(&scaled(&lc, &lr), rows, dim);
        if score < best.0 {
            best = (score, lc.clone(), lr.clone());
        }
    }
    let (_, lc, lr) = best;
    (
        lc.iter().map(|l| l.exp()).collect(),
        lr.iter().map(|l| l.exp()).collect(),
    )
}

fn variance(xs: impl Iterator<Item = f32> + Clone) -> f32 {
    let n = xs.clone().count() as f32;
    let mean = xs.clone().sum::<f32>() / n;
    xs.map(|x| (x - mean) * (x - mean)).sum::<f32>() / n
}

fn column_variances(t: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|c| variance((0..rows).map(|r| t[r * dim + c])))
        .collect()
}

/// Largest over least variance, of the columns plus of the rows.
fn imbalance(t: &[f32], rows: usize, dim: usize) -> f32 {
    let ratio = |v: Vec<f32>| {
        let hi = v.iter().copied().fold(0.0f32, f32::max);
        let lo = v.iter().copied().fold(f32::INFINITY, f32::min);
        hi / lo.max(1e-8)
    };
    let rows_v = t
        .chunks_exact(dim)
        .map(|r| variance(r.iter().copied()))
        .collect();
    ratio(column_variances(t, rows, dim)) + ratio(rows_v)
}
