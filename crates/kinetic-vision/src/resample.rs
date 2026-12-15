//! Antialiased resizing in 8-bit fixed point, as Pillow and torchvision do
//! it, for processors whose output depends on those exact pixels.

use image::RgbImage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
}

impl Filter {
    pub fn parse(name: &str) -> Option<Filter> {
        match name {
            "bilinear" => Some(Filter::Bilinear),
            "bicubic" => Some(Filter::Bicubic),
            _ => None,
        }
    }

    fn support(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Filter::Bilinear => (1.0 - x).max(0.0),
            Filter::Bicubic => {
                const A: f64 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
        }
    }
}

const PRECISION_BITS: u32 = 22;

/// The input span and fixed-point weights of every output pixel along one
/// axis.
struct Taps {
    spans: Vec<(usize, usize)>,
    weights: Vec<i32>,
    ksize: usize,
}

impl Taps {
    /// Weights rounded to 16 bits with as many fractional bits as the
    /// largest weight allows, as torchvision rounds them, then widened.
    fn new(filter: Filter, from: usize, to: usize) -> Taps {
        let scale = from as f64 / to as f64;
        let filter_scale = scale.max(1.0);
        let support = filter.support() * filter_scale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut spans = Vec::with_capacity(to);
        let mut real = vec![0.0f64; to * ksize];
        for (out, w) in real.chunks_exact_mut(ksize).enumerate() {
            let center = (out as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as isize).max(0) as usize;
            let hi = ((center + support + 0.5) as usize).min(from);
            let n = hi - lo;
            for (i, w) in w[..n].iter_mut().enumerate() {
                *w = filter.weight(((i + lo) as f64 - center + 0.5) / filter_scale);
            }
            let total: f64 = w[..n].iter().sum();
            if total != 0.0 {
                w[..n].iter_mut().for_each(|w| *w /= total);
            }
            spans.push((lo, n));
        }
        let largest = real.iter().copied().fold(f64::MIN, f64::max);
        let precision = (0..PRECISION_BITS)
            .find(|&p| (0.5 + largest * (1u64 << (p + 1)) as f64) as i64 >= 1 << 15)
            .unwrap_or(PRECISION_BITS);
        let fixed = (1u64 << precision) as f64;
        let weights = real
            .iter()
            .map(|&w| {
                let half = if w < 0.0 { -0.5 } else { 0.5 };
                ((w * fixed + half) as i32) << (PRECISION_BITS - precision)
            })
            .collect();
        Taps {
            spans,
            weights,
            ksize,
        }
    }

    /// Output channel value from input values `at(i)` over the span.
    fn apply(&self, out: usize, at: impl Fn(usize) -> u8) -> u8 {
        let (lo, n) = self.spans[out];
        let w = &self.weights[out * self.ksize..][..n];
        let sum = w
            .iter()
            .enumerate()
            .fold(1i32 << (PRECISION_BITS - 1), |s, (i, &w)| {
                s + at(lo + i) as i32 * w
            });
        (sum >> PRECISION_BITS).clamp(0, 255) as u8
    }
}

/// Resizes `img` to `width x height`, columns first, then rows.
pub fn resize(img: &RgbImage, filter: Filter, width: usize, height: usize) -> RgbImage {
    let (w0, h0) = (img.width() as usize, img.height() as usize);
    let mut src = img.clone();
    if width != w0 {
        let taps = Taps::new(filter, w0, width);
        src = RgbImage::from_fn(width as u32, h0 as u32, |x, y| {
            image::Rgb(std::array::from_fn(|c| {
                taps.apply(x as usize, |i| src.get_pixel(i as u32, y)[c])
            }))
        });
    }
    if height != h0 {
        let taps = Taps::new(filter, h0, height);
        src = RgbImage::from_fn(width as u32, height as u32, |x, y| {
            image::Rgb(std::array::from_fn(|c| {
                taps.apply(y as usize, |i| src.get_pixel(x, i as u32)[c])
            }))
        });
    }
    src
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_images_stay_flat() {
        let img = RgbImage::from_pixel(37, 23, image::Rgb([200, 17, 99]));
        for filter in [Filter::Bilinear, Filter::Bicubic] {
            for (w, h) in [(64, 32), (16, 9), (37, 50)] {
                let out = resize(&img, filter, w, h);
                assert_eq!((out.width(), out.height()), (w as u32, h as u32));
                assert!(out.pixels().all(|p| p.0 == [200, 17, 99]));
            }
        }
    }

    #[test]
    fn weights_round_to_sixteen_bits() {
        // halving: weights 1/8, 3/8, 3/8, 1/8 over four pixels; the largest
        // allows 16 fractional bits
        let taps = Taps::new(Filter::Bilinear, 8, 4);
        assert_eq!(taps.spans[1], (1, 4));
        let unit = 1 << (PRECISION_BITS - 16);
        assert_eq!(
            &taps.weights[taps.ksize..][..4],
            &[8192 * unit, 24576 * unit, 24576 * unit, 8192 * unit]
        );
    }

    #[test]
    fn a_step_is_smoothed_symmetrically() {
        let img = RgbImage::from_fn(8, 1, |x, _| image::Rgb([if x < 4 { 0 } else { 255 }; 3]));
        let out = resize(&img, Filter::Bicubic, 4, 1);
        let row: Vec<u8> = out.pixels().map(|p| p[0]).collect();
        assert_eq!(row[0], 255 - row[3]);
        assert_eq!(row[1], 255 - row[2]);
        assert!(row[0] < row[1] && row[1] < row[2]);
    }
}
