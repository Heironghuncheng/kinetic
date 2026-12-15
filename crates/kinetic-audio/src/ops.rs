//! Row operations of the encoder, on rows of f32 values.

use kinetic_cpu::matmul;
use kinetic_quant::Matrix;
use rayon::prelude::*;

/// `x W^T` for every row of `x`, plus `b` when given.
pub fn project(w: &Matrix, b: Option<&[f32]>, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0; x.len() / w.cols * w.rows];
    matmul(w, x, &mut y);
    if let Some(b) = b {
        y.par_chunks_exact_mut(b.len())
            .for_each(|row| row.iter_mut().zip(b).for_each(|(y, b)| *y += b));
    }
    y
}

/// RMS normalization of every `w.len()` values of `x` in place.
pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    x.par_chunks_exact_mut(w.len()).for_each(|row| {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        row.iter_mut().zip(w).for_each(|(v, w)| *v *= scale * w);
    });
}

/// Layer normalization of every row of `x` in place.
pub fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    x.par_chunks_exact_mut(w.len()).for_each(|row| {
        let n = row.len() as f32;
        let mean = row.iter().sum::<f32>() / n;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let scale = 1.0 / (var + eps).sqrt();
        for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * scale * w + b;
        }
    });
}

pub fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
