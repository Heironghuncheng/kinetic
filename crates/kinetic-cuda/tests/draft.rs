//! The block drafter kernels against the host: the block convolution and
//! the top-k of each row.

mod common;

use common::{gpu, Lcg};
use kinetic_cuda::{BlockConv, DeviceBuffer, GemvInput, TopK};

#[test]
fn block_convolution_matches_the_host() {
    let Some(gpu) = gpu() else { return };
    let (d, taps, group, rows) = (64, 2, 16, 5);
    let groups = d / group;
    let per_row = 2 * taps * groups;
    let mut rng = Lcg(3);
    let mut values = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f32()).collect() };
    let (x, y, coef, base) = (
        values(rows * d),
        values(rows * d),
        values(rows * per_row),
        values(2 * taps * d),
    );
    let conv = |src: &[f32], side: usize| -> Vec<f32> {
        let mut out = vec![0.0; rows * d];
        for r in 0..rows {
            for c in 0..d {
                for t in 0..taps.min(r + 1) {
                    let w = base[(side * taps + t) * d + c]
                        + coef[r * per_row + side * taps * groups + t * groups + c / group];
                    out[r * d + c] += w * src[(r - t) * d + c];
                }
            }
        }
        out
    };

    let ctx = &gpu.ctx;
    let up = |v: &[f32]| DeviceBuffer::from_slice(ctx, v).unwrap();
    let (dx, dy, dcoef, dbase) = (up(&x), up(&y), up(&coef), up(&base));
    let kernel = BlockConv {
        base: &dbase,
        taps,
        group,
    };
    let mut input = GemvInput::batch(ctx, d, rows).unwrap();
    let (k, stream) = (&gpu.kernels, &gpu.stream);
    k.block_conv_input(kernel, &dx, &dcoef, &mut input, rows, stream)
        .unwrap();
    let mut sum = up(&x);
    k.block_conv_add(kernel, &dy, &dcoef, &mut sum, rows, stream)
        .unwrap();
    stream.synchronize().unwrap();

    let want_in = conv(&x, 0);
    let mut want_sum = conv(&y, 1);
    want_sum.iter_mut().zip(&x).for_each(|(s, x)| *s += x);
    for (got, want) in [
        (input.values().to_vec().unwrap(), want_in),
        (sum.to_vec().unwrap(), want_sum),
    ] {
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-5, "element {i}: {a} vs {b}");
        }
    }
}

#[test]
fn top_k_finds_the_largest_of_each_row_in_order() {
    let Some(gpu) = gpu() else { return };
    let (len, rows, k) = (10_000, 3, 16);
    let mut rng = Lcg(5);
    let mut x: Vec<f32> = (0..rows * len).map(|_| rng.f32()).collect();
    x[7] = 9.0;
    x[9_000] = 9.0;
    let dx = DeviceBuffer::from_slice(&gpu.ctx, &x).unwrap();
    let mut top = TopK::new(&gpu.ctx, rows, k).unwrap();
    gpu.kernels
        .top_k(&dx, len, rows, &mut top, &gpu.stream)
        .unwrap();
    gpu.stream.synchronize().unwrap();
    let (ids, vals) = (top.ids().to_vec().unwrap(), top.vals().to_vec().unwrap());
    for r in 0..rows {
        let row = &x[r * len..][..len];
        let mut want: Vec<(u32, f32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let got: Vec<(u32, f32)> = ids[r * k..][..k]
            .iter()
            .copied()
            .zip(vals[r * k..][..k].iter().copied())
            .collect();
        assert_eq!(got, want[..k], "row {r}");
    }
}
