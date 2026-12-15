use kinetic_gguf::TensorType;

use super::*;
use crate::blocks::{Gate, Rope, RopeLayout, SharedKv};
use crate::kv_blocks::BlockStore;

const D: usize = 8;
const LEN: usize = 41;

fn random(len: usize, seed: u32) -> Vec<f32> {
    let mut seed = seed;
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        })
        .collect()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn matrix(data: &[u8], rows: usize) -> Matrix<'_> {
    Matrix::new(TensorType::F32, data, rows, D)
}

/// Blocks of two positions, of which a token keeps its three best.
fn sparse(w: &[Vec<u8>]) -> SparseAttention<'_> {
    SparseAttention {
        attention: Attention {
            folding: None,
            q: matrix(&w[0], D),
            k: matrix(&w[1], D),
            v: matrix(&w[2], D),
            o: matrix(&w[3], D),
            gate: Gate::None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: None,
            k_norm: None,
            norm_after_rope: false,
            n_head: 2,
            n_head_kv: 2,
            head_dim: D / 2,
            rope: Rope {
                dims: D / 2,
                base: 10000.0,
                factors: None,
                layout: RopeLayout::Neox,
                mscale: 1.0,
            },
            window: None,
            scale: Some(0.3),
            v_norm: None,
            shared_kv: SharedKv::No,
            eps: 1e-6,
        },
        q: matrix(&w[4], 8),
        k: matrix(&w[5], 4),
        q_norm: random(4, 29),
        k_norm: random(4, 31),
        head_dim: 4,
        ratio: 2,
        top: 3,
    }
}

fn weights() -> Vec<Vec<u8>> {
    [D, D, D, D, 8, 4]
        .iter()
        .enumerate()
        .map(|(i, &rows)| bytes(&random(rows * D, 40 + i as u32)))
        .collect()
}

/// A state after `LEN` tokens, the next token's input, and the complete
/// blocks it keeps.
fn setup(a: &SparseAttention) -> (SparseState, Vec<f32>, Vec<usize>) {
    let mut state = SparseState::default();
    a.forward(&random(LEN * D, 5), 0, None, None, &mut state);
    let h = random(D, 7);
    let mut p = a.project(&h);
    let raw = p.pop().unwrap();
    let iq = p.pop().unwrap();
    let keep = a.select(&iq, &raw, &[[LEN; 3]], None, &state);
    let kept = keep.kept(0, LEN / a.ratio);
    assert!(kept.len() == a.top, "the token selects");
    (state, h, kept)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// Zeroes the keys and values of every complete block, as a device cache
/// holding none of them would read.
fn without_blocks(state: &SparseState, ratio: usize) -> SparseState {
    let mut s = state.clone();
    let kv_dim = s.kv.k.len() / LEN;
    let complete = LEN / ratio * ratio * kv_dim;
    s.kv.k[..complete].fill(0.0);
    s.kv.v[..complete].fill(0.0);
    s
}

#[test]
fn attention_reads_only_the_blocks_it_selects() {
    let w = weights();
    let a = sparse(&w);
    let (state, h, kept) = setup(&a);
    let plain = a.forward(&h, LEN, None, None, &mut state.clone());
    let kv_dim = state.kv.k.len() / LEN;
    let mut picked = without_blocks(&state, a.ratio);
    for b in kept {
        let rows = b * a.ratio * kv_dim..(b + 1) * a.ratio * kv_dim;
        picked.kv.k[rows.clone()].copy_from_slice(&state.kv.k[rows.clone()]);
        picked.kv.v[rows.clone()].copy_from_slice(&state.kv.v[rows]);
    }
    assert_eq!(
        bits(&a.forward(&h, LEN, None, None, &mut picked)),
        bits(&plain)
    );
}

#[test]
fn selected_blocks_through_memory_and_a_file_give_the_same_attention() {
    let w = weights();
    let a = sparse(&w);
    let (state, h, kept) = setup(&a);
    let plain = a.forward(&h, LEN, None, None, &mut state.clone());
    let kv_dim = state.kv.k.len() / LEN;
    let row = a.ratio * kv_dim;
    let path = std::env::temp_dir().join(format!("kinetic-sparse-{}", std::process::id()));
    let mut store = BlockStore::new(2 * row * 4, 2 * 2 * row * 4, path);
    for b in 0..LEN / a.ratio {
        let rows = b * row..(b + 1) * row;
        let mut record = bytes(&state.kv.k[rows.clone()]);
        record.extend(bytes(&state.kv.v[rows]));
        store.write(b, 0, &record).unwrap();
    }
    assert!(store.stats().writes > 0, "most blocks left memory");
    let mut cached = without_blocks(&state, a.ratio);
    for b in kept {
        let slot = store.fetch(&[b]).unwrap()[0];
        let record = floats(store.slot(slot));
        cached.kv.k[b * row..][..row].copy_from_slice(&record[..row]);
        cached.kv.v[b * row..][..row].copy_from_slice(&record[row..]);
    }
    assert_eq!(
        bits(&a.forward(&h, LEN, None, None, &mut cached)),
        bits(&plain)
    );
}
