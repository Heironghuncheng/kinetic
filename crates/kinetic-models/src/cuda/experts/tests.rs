//! The device's expert outputs against the host's, bit for bit.

use kinetic_cuda::{
    Context, Device, DeviceBuffer, ExpertArena, ExpertGroup, ExpertProduct, ExpertTables, Q8kRows,
    Routing, EXPERT_GROUP, EXPERT_TYPES,
};
use kinetic_quant::{Matrix, TensorType};

use super::{form, Gpu};
use crate::blocks::{scale_offsets, Experts, Gating, Glu, Job, Moe};

pub(super) fn gpu() -> Option<Gpu> {
    let ctx = Context::new(Device::get(0).ok()?).ok()?;
    Gpu::new(ctx).ok()
}

fn random_bytes(len: usize, seed: &mut u64) -> Vec<u8> {
    (0..len)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*seed >> 33) as u8
        })
        .collect()
}

/// Random blocks of `ty` with small f16 scales, for `count` experts.
pub(super) fn random_experts(
    ty: TensorType,
    rows: usize,
    cols: usize,
    count: usize,
    seed: &mut u64,
) -> Vec<u8> {
    let mut data = random_bytes(
        count * rows * cols / ty.block_len() * ty.block_bytes(),
        seed,
    );
    for (i, blk) in data.chunks_exact_mut(ty.block_bytes()).enumerate() {
        for (j, &at) in scale_offsets(ty).iter().enumerate() {
            let d = half::f16::from_f32(0.002 + ((i + 5 * j) % 17) as f32 * 4e-4);
            blk[at..at + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    data
}

#[test]
fn device_experts_equal_host_experts_bit_for_bit() {
    let Some(g) = gpu() else {
        eprintln!("skipped: no CUDA device or kernels");
        return;
    };
    let (d, count, tokens) = (512, 3, 4);
    let mut seed = 9;
    let situ = Glu::Situ {
        beta: 4.0,
        linear: 25.0,
    };
    let alike = [
        (EXPERT_TYPES[0], EXPERT_TYPES[3], Glu::Silu, 256),
        (EXPERT_TYPES[1], EXPERT_TYPES[2], Glu::Silu, 256),
        (TensorType::Q4K, TensorType::Q6K, Glu::Silu, 256),
        (TensorType::Q5K, TensorType::Q2K, Glu::Silu, 256),
        (TensorType::Q2K, TensorType::Q3K, Glu::Silu, 256),
        (TensorType::Q6K, TensorType::Q4K, Glu::Silu, 256),
        (TensorType::Q3K, TensorType::Q5K, Glu::Silu, 256),
        (TensorType::Q4K, TensorType::Q6K, situ, 256),
        (TensorType::IQ4NL, TensorType::IQ4NL, situ, 288),
        (TensorType::IQ4NL, TensorType::IQ4NL, Glu::Silu, 96),
        (TensorType::NVFP4, TensorType::NVFP4, situ, 256),
        (TensorType::NVFP4, TensorType::Q5K, situ, 256),
        (TensorType::Q8_0, TensorType::NVFP4, Glu::Silu, 192),
        (TensorType::IQ2S, TensorType::IQ3S, situ, 256),
        (TensorType::IQ2S, TensorType::Q2_0, situ, 256),
        (TensorType::IQ1S, TensorType::NVFP4, Glu::Silu, 256),
        (TensorType::IQ1S, TensorType::Q2_0, situ, 256),
        (TensorType::IQ2XXS, TensorType::NVFP4, situ, 256),
        (TensorType::IQ2XS, TensorType::Q2_0, situ, 256),
        (TensorType::IQ3XXS, TensorType::IQ4NL, situ, 256),
    ];
    use TensorType::{IQ2S, IQ2XS, IQ2XXS, IQ3XXS, Q4K};
    let apart = [
        (IQ2XXS, IQ2XS, IQ2XS, Glu::Silu, 256),
        (IQ2XS, Q4K, IQ3XXS, situ, 256),
        (IQ2XS, IQ2S, IQ2S, Glu::Silu, 256),
        (IQ2S, IQ2XXS, Q4K, situ, 256),
    ];
    let cases = alike
        .into_iter()
        .map(|(gate, down, glu, f)| (gate, gate, down, glu, f))
        .chain(apart);
    for (gate_ty, up_ty, down_ty, glu, f) in cases {
        let gate = random_experts(gate_ty, f, d, count, &mut seed);
        let up = random_experts(up_ty, f, d, count, &mut seed);
        let down = random_experts(down_ty, d, f, count, &mut seed);
        let router = vec![0u8; 4 * d * count];
        fn experts(ty: TensorType, data: &[u8], rows: usize, cols: usize) -> Experts<'_> {
            let count = data.len() / (rows * cols / ty.block_len() * ty.block_bytes());
            Experts {
                ty,
                data,
                rows,
                cols,
                stride: data.len() / count,
            }
        }
        let moe = Moe {
            router: Matrix::new(TensorType::F32, &router, count, d),
            gate: experts(gate_ty, &gate, f, d),
            up: experts(up_ty, &up, f, d),
            down: experts(down_ty, &down, d, f),
            n_used: 2,
            shared_gate: None,
            gating: Gating::Softmax,
            glu,
            weight_scale: 1.0,
            // per-expert scales, as the NVFP4 files carry them
            scales: match gate_ty {
                TensorType::NVFP4 => [0.5, 1.25, 2.0].map(|s| Some(vec![s, -s, 3.0 * s])),
                _ => Default::default(),
            },
            norms: None,
        };
        let h: Vec<f32> = random_bytes(tokens * d, &mut seed)
            .iter()
            .map(|&b| (b as f32 - 127.5) / 50.0)
            .collect();
        // Expert 2 for tokens 0, 1 and 3, expert 0 for token 2.
        let jobs = [(2, 0), (2, 1), (2, 3), (0, 2)].map(|(expert, row)| Job { row, expert });
        let want = super::run_host(&moe, &h, &jobs);

        let layout = form::layout(&moe);
        let (ge, ue, de) = (layout.gate, layout.up, layout.down);
        let slot_bytes = layout.bytes();
        let mut arena = vec![0; count * slot_bytes];
        for (e, slot) in arena.chunks_exact_mut(slot_bytes).enumerate() {
            form::stage(&moe, e, slot);
        }
        let scales = (layout.scales > 0).then_some(ge + ue + de);
        let arena = DeviceBuffer::from_slice(&g.ctx, &arena).unwrap();
        let arena = ExpertArena {
            data: &arena,
            slot_bytes,
        };
        let groups: Vec<u32> = [
            ExpertGroup {
                slot: 2,
                first: 0,
                count: 3,
            },
            ExpertGroup {
                slot: 0,
                first: 3,
                count: 1,
            },
        ]
        .iter()
        .flat_map(ExpertGroup::words)
        .collect();
        let groups = DeviceBuffer::from_slice(&g.ctx, &groups).unwrap();
        let inputs = DeviceBuffer::from_slice(&g.ctx, &jobs.map(|j| j.row)).unwrap();
        let tables = ExpertTables::new(&g.ctx).unwrap();
        let (k, stream) = (&g.kernels, &g.stream);
        let a = jobs.len();
        let hs = DeviceBuffer::from_slice(&g.ctx, &h).unwrap();
        let mut hq = DeviceBuffer::<i8>::new(&g.ctx, tokens * d).unwrap();
        let mut hd = DeviceBuffer::<f32>::new(&g.ctx, tokens * d / 16).unwrap();
        let (gate_dev, down_dev) = (form::device_type(gate_ty), form::device_type(down_ty));
        super::quantize(k, gate_dev, &hs, 0..tokens, d, &mut hq, &mut hd, stream).unwrap();
        let mut act = DeviceBuffer::<f32>::new(&g.ctx, a * f).unwrap();
        let mut ups = DeviceBuffer::<f32>::new(&g.ctx, a * f).unwrap();
        let mut actq = DeviceBuffer::<i8>::new(&g.ctx, a * f).unwrap();
        let mut actd = DeviceBuffer::<f32>::new(&g.ctx, a * f / 16).unwrap();
        let mut out = DeviceBuffer::<f32>::new(&g.ctx, a * d).unwrap();
        let scale_of = |first: usize| match first {
            0 => 0,
            _ if first == ge => 1,
            _ => 2,
        };
        let product = |ty, inputs, first, second, rows, cols| ExpertProduct {
            ty,
            groups: &groups,
            first_group: 0,
            n_groups: 2,
            assignments: a,
            inputs,
            first,
            second,
            rows,
            cols,
            situ: situ_of(glu),
            scales: scales.map(|at| (at, scale_of(first))),
            most: 3,
        };
        // SAFETY: the groups cover the four assignments, whose slots hold
        // the experts at these offsets and whose inputs are rows of `h`.
        unsafe {
            let x = Q8kRows { qs: &hq, ds: &hd };
            let up_dev = form::device_type(up_ty);
            if up_dev == gate_dev {
                let p = product(gate_dev, Some(&inputs), 0, Some(ge), f, d);
                k.moe_product(&p, arena, &tables, &x, &mut act, stream)
                    .unwrap();
            } else {
                let p = product(gate_dev, Some(&inputs), 0, None, f, d);
                k.moe_product(&p, arena, &tables, &x, &mut act, stream)
                    .unwrap();
                let mut uq = DeviceBuffer::<i8>::new(&g.ctx, tokens * d).unwrap();
                let mut ud = DeviceBuffer::<f32>::new(&g.ctx, tokens * d / 16).unwrap();
                super::quantize(k, up_dev, &hs, 0..tokens, d, &mut uq, &mut ud, stream).unwrap();
                let xu = Q8kRows { qs: &uq, ds: &ud };
                let p = product(up_dev, Some(&inputs), ge, None, f, d);
                k.moe_product(&p, arena, &tables, &xu, &mut ups, stream)
                    .unwrap();
                k.moe_glu(&mut act, &ups, 0..a * f, situ_of(glu), stream)
                    .unwrap();
            }
            super::quantize(k, down_dev, &act, 0..a, f, &mut actq, &mut actd, stream).unwrap();
            let x = Q8kRows {
                qs: &actq,
                ds: &actd,
            };
            let p = product(down_dev, None, ge + ue, None, d, f);
            k.moe_product(&p, arena, &tables, &x, &mut out, stream)
                .unwrap();
        }
        let got = out.to_vec().unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&got),
            bits(&want),
            "{gate_ty}/{up_ty}/{down_ty} {glu:?}"
        );
    }
}

#[test]
fn device_sigmoid_routing_picks_what_the_host_picks() {
    let Some(g) = gpu() else {
        eprintln!("skipped: no CUDA device or kernels");
        return;
    };
    let (tokens, n_exp, k, stride) = (19, 32, 4, 64);
    let mut seed = 5;
    let logits: Vec<f32> = random_bytes(2 * tokens * stride, &mut seed)
        .chunks_exact(2)
        .map(|b| (u16::from_le_bytes([b[0], b[1]]) as f32 - 32767.5) / 8000.0)
        .collect();
    let bias: Vec<f32> = random_bytes(n_exp, &mut seed)
        .iter()
        .map(|&b| (b as f32 - 127.5) / 300.0)
        .collect();
    let gates = DeviceBuffer::from_slice(&g.ctx, &logits).unwrap();
    let bias_dev = DeviceBuffer::from_slice(&g.ctx, &bias).unwrap();
    let mut experts = DeviceBuffer::<u32>::new(&g.ctx, tokens * k).unwrap();
    let mut weights = DeviceBuffer::<f32>::new(&g.ctx, tokens * k).unwrap();
    let routing = Routing {
        gates: &gates,
        tokens,
        n_exp,
        picks: k,
        stride,
        sigmoid: true,
        bias: Some(&bias_dev),
        scale: 1.0,
    };
    g.kernels
        .moe_route(&routing, &mut experts, &mut weights, &g.stream)
        .unwrap();
    let (experts, weights) = (experts.to_vec().unwrap(), weights.to_vec().unwrap());
    let gating = Gating::Sigmoid { bias };
    for t in 0..tokens {
        let want = gating.pick(&mut logits[t * stride..][..n_exp].to_vec(), k);
        for (j, w) in want.iter().enumerate() {
            assert_eq!(experts[t * k + j], w.expert, "token {t} pick {j}");
            assert!((weights[t * k + j] - w.weight).abs() <= 1e-5 * w.weight);
        }
    }
}

#[test]
fn device_routing_picks_what_the_host_picks() {
    let Some(g) = gpu() else {
        eprintln!("skipped: no CUDA device or kernels");
        return;
    };
    let (tokens, n_exp, k, stride) = (37, 64, 6, 70);
    let mut seed = 3;
    // Two bytes per logit, so that no two experts tie.
    let logits: Vec<f32> = random_bytes(2 * tokens * stride, &mut seed)
        .chunks_exact(2)
        .map(|b| (u16::from_le_bytes([b[0], b[1]]) as f32 - 32767.5) / 5000.0)
        .collect();
    let gates = DeviceBuffer::from_slice(&g.ctx, &logits).unwrap();
    let a = tokens * k;
    let mut experts = DeviceBuffer::<u32>::new(&g.ctx, a).unwrap();
    let mut weights = DeviceBuffer::<f32>::new(&g.ctx, a).unwrap();
    let routing = Routing {
        gates: &gates,
        tokens,
        n_exp,
        picks: k,
        stride,
        sigmoid: false,
        bias: None,
        scale: 1.0,
    };
    let (kn, stream) = (&g.kernels, &g.stream);
    kn.moe_route(&routing, &mut experts, &mut weights, stream)
        .unwrap();
    // Slots in reverse, so a slot is never its expert's index by chance.
    let slots: Vec<u32> = (0..n_exp as u32).rev().collect();
    let slots = DeviceBuffer::from_slice(&g.ctx, &slots).unwrap();
    let mut groups = DeviceBuffer::<u32>::new(&g.ctx, 4 * a).unwrap();
    let mut inputs = DeviceBuffer::<u32>::new(&g.ctx, a).unwrap();
    let mut rows = DeviceBuffer::<u32>::new(&g.ctx, a).unwrap();
    kn.moe_assign(
        &experts,
        a,
        k,
        &slots,
        &mut groups,
        a,
        EXPERT_GROUP,
        &mut inputs,
        &mut rows,
        stream,
    )
    .unwrap();
    let (experts, weights) = (experts.to_vec().unwrap(), weights.to_vec().unwrap());
    let (groups, inputs, rows) = (
        groups.to_vec().unwrap(),
        inputs.to_vec().unwrap(),
        rows.to_vec().unwrap(),
    );

    for t in 0..tokens {
        let want = Gating::Softmax.pick(&mut logits[t * stride..][..n_exp].to_vec(), k);
        for (j, w) in want.iter().enumerate() {
            let s = t * k + j;
            assert_eq!(experts[s], w.expert, "token {t} pick {j}");
            assert!(
                (weights[s] - w.weight).abs() <= 1e-5 * w.weight,
                "token {t} pick {j}"
            );
        }
    }
    let mut seen = vec![false; a];
    for (s, &row) in rows.iter().enumerate() {
        let row = row as usize;
        assert_eq!(inputs[row] as usize, s / k);
        assert!(
            !std::mem::replace(&mut seen[row], true),
            "assignment {row} twice"
        );
        let group = groups
            .chunks_exact(4)
            .find(|g| (g[1]..g[1] + g[2]).contains(&(row as u32)))
            .expect("every assignment is in a group");
        assert_eq!(group[0], n_exp as u32 - 1 - experts[s]);
        assert!(group[2] as usize <= EXPERT_GROUP);
    }
}

/// Every expert of several layers copied to the device at load holds the
/// bytes the host stages for it: the copies of one layer never overwrite
/// staging an earlier layer's copies still read.
#[test]
fn experts_loaded_at_once_hold_their_bytes() {
    let Some(g) = gpu() else {
        eprintln!("skipped: no CUDA device or kernels");
        return;
    };
    let (d, f, count, layers) = (256, 256, 64, 4);
    let mut seed = 3;
    let ty = TensorType::Q8_0;
    let data: Vec<[Vec<u8>; 3]> = (0..layers)
        .map(|_| std::array::from_fn(|_| random_experts(ty, f, d, count, &mut seed)))
        .collect();
    let router = vec![0u8; 4 * d * count];
    let moes: Vec<Moe> = data
        .iter()
        .map(|[gate, up, down]| {
            let experts = |data, rows, cols| Experts {
                ty,
                data,
                rows,
                cols,
                stride: rows * cols / ty.block_len() * ty.block_bytes(),
            };
            Moe {
                router: Matrix::new(TensorType::F32, &router, count, d),
                gate: experts(&gate[..], f, d),
                up: experts(&up[..], f, d),
                down: experts(&down[..], d, f),
                n_used: 2,
                shared_gate: None,
                gating: Gating::Softmax,
                glu: Glu::Silu,
                weight_scale: 1.0,
                scales: Default::default(),
                norms: None,
            }
        })
        .collect();
    let off = super::Offload::new(&g, moes, &[1; 4], 1 << 30, None, 0).unwrap();
    assert!(off.is_resident());
    let arena = off.arenas[off.cache.pool_of(0)].to_vec().unwrap();
    let slot_bytes = off.plan.pools[0].slot_bytes;
    let mut want = vec![0; off.staging.region];
    for (l, moe) in off.moes.iter().enumerate() {
        for e in 0..count {
            let len = form::stage(moe, e, &mut want);
            let slot = off.cache.slot(l, e).unwrap() as usize;
            let got = &arena[slot * slot_bytes..][..len];
            assert!(got == &want[..len], "layer {l} expert {e}");
        }
    }
}

fn situ_of(glu: Glu) -> Option<(f32, f32)> {
    match glu {
        Glu::Silu => None,
        Glu::Situ { beta, linear } => Some((beta, linear)),
        Glu::Gelu => unreachable!("not among these cases"),
    }
}
