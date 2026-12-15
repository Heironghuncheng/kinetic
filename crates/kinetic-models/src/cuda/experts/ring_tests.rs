//! Experts streamed through the ring give the bits of experts placed
//! batch by batch.

use kinetic_cuda::{DeviceBuffer, GemvInput};
use kinetic_quant::{Matrix, TensorType};

use super::offload::TRANSIT_SLOTS;
use super::tests::{gpu, random_experts};
use super::{CudaExperts, ExpertDims, ExpertWork, Offload};
use crate::blocks::{Experts, Gating, Glu, Moe};

const D: usize = 256;
const FF: usize = 256;
const COUNT: usize = 256;
const TOKENS: usize = 256;
const PICKS: usize = 8;

fn values(len: usize, mul: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * mul) % 997) as f32 / 997.0 - 0.5)
        .map(|v| v * scale)
        .collect()
}

/// The weights of one layer: router, gate, up and down.
fn weights(seed: &mut u64) -> [Vec<u8>; 4] {
    let router = values(COUNT * D, 7919 + *seed as usize, 0.2);
    [
        router.iter().flat_map(|v| v.to_le_bytes()).collect(),
        random_experts(TensorType::IQ2XS, FF, D, COUNT, seed),
        random_experts(TensorType::IQ2XS, FF, D, COUNT, seed),
        random_experts(TensorType::IQ2S, D, FF, COUNT, seed),
    ]
}

fn experts(ty: TensorType, data: &[u8], rows: usize, cols: usize) -> Experts<'_> {
    Experts {
        ty,
        data,
        rows,
        cols,
        stride: data.len() / COUNT,
    }
}

fn moe(w: &[Vec<u8>; 4]) -> Moe<'_> {
    Moe {
        router: Matrix::new(TensorType::F32, &w[0], COUNT, D),
        gate: experts(TensorType::IQ2XS, &w[1], FF, D),
        up: experts(TensorType::IQ2XS, &w[2], FF, D),
        down: experts(TensorType::IQ2S, &w[3], D, FF),
        n_used: PICKS,
        shared_gate: None,
        gating: Gating::Softmax,
        glu: Glu::Silu,
        weight_scale: 1.0,
        scales: Default::default(),
        norms: None,
    }
}

/// Two layers, the first predicting the second's picks, run a large batch
/// through three cache slots: placed as small batches are, in the cache, a
/// transit slot of their own or on the host, and streamed, where more
/// experts than there are transit slots come through the ring, some of
/// them copied ahead.
#[test]
fn streamed_experts_change_no_bit() {
    let Some(g) = gpu() else {
        eprintln!("skipped: no CUDA device or kernels");
        return;
    };
    let mut seed = 5;
    let w = [weights(&mut seed), weights(&mut seed)];
    let moes = vec![moe(&w[0]), moe(&w[1])];
    let layers = [
        CudaExperts::upload(&g, &moes[0], Some(&moes[1].router), false).unwrap(),
        CudaExperts::upload(&g, &moes[1], None, false).unwrap(),
    ];
    let h = values(TOKENS * D, 104729, 2.0);
    let mut input = GemvInput::batch(&g.ctx, D, TOKENS).unwrap();
    input.upload(&g.kernels, &h, &g.stream).unwrap();
    let dims = ExpertDims {
        d: D,
        rows: TOKENS,
        picks: PICKS,
        n_ff: FF,
        scores: layers[0].score_rows(),
        apart: false,
    };
    let slot = super::form::layout(&moes[0]).bytes();
    let run_rows = |off: &mut Offload, n: usize| -> Vec<Vec<f32>> {
        let mut work = ExpertWork::new(&g, &dims).unwrap();
        let mut outputs = Vec::new();
        for (l, e) in layers.iter().enumerate() {
            let mut y = DeviceBuffer::<f32>::new(&g.ctx, n * D).unwrap();
            e.score(&g, &input, n, &mut work.gates).unwrap();
            e.mix(l, &g, input.values(), &mut y, &mut work, off, n)
                .unwrap();
            outputs.push(y.to_vec().unwrap());
        }
        outputs
    };
    let run = |off: &mut Offload| run_rows(off, TOKENS);

    let offload = |stream_from| {
        let cache = Some(3 * slot);
        let mut off = Offload::new(&g, moes.clone(), &[1, 1], usize::MAX, cache, 0).unwrap();
        off.favour_copies();
        off.stream_from = stream_from;
        off
    };
    let want = run(&mut offload(usize::MAX));
    let mut off = offload(TOKENS);
    let got = run(&mut off);
    let stats = off.stats;
    assert!(stats.loaded > TRANSIT_SLOTS as u64, "{stats:?}");
    assert!(stats.prefetched > 0, "{stats:?}");
    assert_same(&got, &want);

    // A small batch after the streamed one finds none of its copies ahead.
    let want = run_rows(&mut offload(usize::MAX), SMALL);
    assert_same(&run_rows(&mut off, SMALL), &want);
}

/// Rows of a batch small enough that some of its experts run on the host
/// and others go through transit slots of their own.
const SMALL: usize = 12;

fn assert_same(got: &[Vec<f32>], want: &[Vec<f32>]) {
    for (l, (got, want)) in got.iter().zip(want).enumerate() {
        let changed = got
            .iter()
            .zip(want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(changed, 0, "layer {l}: {changed} values changed");
    }
}
