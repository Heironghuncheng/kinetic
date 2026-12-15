use kinetic_cpu::{matmul, pool};
use kinetic_quant::Matrix;

/// A grouped dynamic depthwise convolution along the rows of a draft block,
/// wrapped around one sublayer: its input is convolved before the sublayer
/// and its output after, both with coefficients projected from the input.
/// Row `r` mixes rows `r - t` of the same block, `t < taps`, each channel
/// with a base weight of its own plus a correction its group of channels
/// shares.
pub(crate) struct Conv<'a> {
    /// Per side (input, output), then per tap, one weight per channel.
    pub base: Vec<f32>,
    /// The input to the corrections: per side, per tap, one per group.
    pub proj: Matrix<'a>,
    pub taps: usize,
    pub group: usize,
}

impl Conv<'_> {
    /// The corrections of every row of `h`, the sublayer's input.
    pub fn coefficients(&self, h: &[f32]) -> Vec<f32> {
        let mut c = vec![0.0; h.len() / self.proj.cols * self.proj.rows];
        matmul(&self.proj, h, &mut c);
        c
    }

    /// Convolves `x`, rows of a block whose first row is the block's first,
    /// on `side` (0 before the sublayer, 1 after) with `coefficients`.
    pub fn apply(&self, x: &[f32], coefficients: &[f32], side: usize) -> Vec<f32> {
        let d = self.base.len() / (2 * self.taps);
        let groups = d / self.group;
        let per_row = 2 * self.taps * groups;
        let mut y = vec![0.0; x.len()];
        pool::for_each_chunk(&mut y, d, |r, out| {
            let c = &coefficients[r * per_row + side * self.taps * groups..];
            for t in 0..self.taps.min(r + 1) {
                let base = &self.base[(side * self.taps + t) * d..][..d];
                let src = &x[(r - t) * d..][..d];
                for (g, ((out, base), src)) in out
                    .chunks_exact_mut(self.group)
                    .zip(base.chunks_exact(self.group))
                    .zip(src.chunks_exact(self.group))
                    .enumerate()
                {
                    let delta = c[t * groups + g];
                    for ((o, b), s) in out.iter_mut().zip(base).zip(src) {
                        *o += (b + delta) * s;
                    }
                }
            }
        });
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinetic_quant::TensorType;

    #[test]
    fn identity_base_and_no_correction_leave_rows() {
        let (d, taps) = (4, 2);
        let mut base = vec![0.0; 2 * taps * d];
        base[..d].fill(1.0);
        base[taps * d..][..d].fill(1.0);
        let rows = 2 * taps * 2;
        let zeros = vec![0u8; 4 * rows * d];
        let conv = Conv {
            base,
            proj: Matrix::new(TensorType::F32, &zeros, rows, d),
            taps,
            group: 2,
        };
        let x: Vec<f32> = (0..3 * d).map(|v| v as f32).collect();
        let c = conv.coefficients(&x);
        assert_eq!(conv.apply(&x, &c, 0), x);
        assert_eq!(conv.apply(&x, &c, 1), x);
    }

    #[test]
    fn a_second_tap_reads_the_row_before_but_not_before_the_block() {
        let (d, taps) = (2, 2);
        let mut base = vec![0.0; 2 * taps * d];
        base[d..2 * d].fill(1.0);
        let rows = 2 * taps;
        let zeros = vec![0u8; 4 * rows * d];
        let conv = Conv {
            base,
            proj: Matrix::new(TensorType::F32, &zeros, rows, d),
            taps,
            group: 2,
        };
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let c = conv.coefficients(&x);
        assert_eq!(conv.apply(&x, &c, 0), [0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
    }
}
