// Attention of one query head of one token over the cached positions up to
// its own, written as a GEMV input. `HD` is set per kernel; lane i holds
// pairs i + 32k of the head. At width 96, only lanes 0..15 hold a second pair.
//
// The four subgroups take every fourth position, each keeping a running
// maximum, sum and weighted sum of values (an online softmax), and combine
// at the end. A token's result does not depend on the rest of its batch.
//
// A token sees the last `window` positions up to its own; position p sits
// in cache slot p % slots. With gate 1 the output is multiplied by the
// sigmoid of the gate values after each query head; with gate 2 by that of
// the head's one gate value at `gate_at` in the token's row; with gate 3 by
// that of the head's own gate values from `gate_at`.
//
// With `n_rel` above zero, attention is by relative distance: a key `dist`
// positions back gets the bias of row `dist` of `rel_bias` (none from
// `extent` on) dotted with the head's `n_rel` terms at `rel_at`, minus the
// head's sink logit at `sink_at`; the sink itself is one more logit of zero
// with a value of zero.

struct Shape {
    n_head: u32,
    n_kv: u32,
    stride: u32,
    q_head_len: u32,
    scale: f32,
    gate: u32,
    gate_at: u32,
    window: u32,
    slots: u32,
    n_rel: u32,
    extent: u32,
    rel_at: u32,
    sink_at: u32,
}

var<immediate> shape: Shape;

@group(0) @binding(0) var<storage, read> batch: array<u32>;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<u32>;
@group(0) @binding(3) var<storage, read> vc: array<u32>;
@group(0) @binding(4) var<storage, read_write> ox: array<f32>;
@group(0) @binding(5) var<storage, read_write> oq: array<u32>;
@group(0) @binding(6) var<storage, read_write> od: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> rel_bias: array<f32>;

const PAIRS: u32 = (HD + 63u) / 64u;
const SUBGROUPS: u32 = 4u;
const THREADS: u32 = 32u * SUBGROUPS;
const LOWEST: f32 = -3.4e38;
const MAX_REL: u32 = 16u;

var<workgroup> top: array<f32, SUBGROUPS>;
var<workgroup> total: array<f32, SUBGROUPS>;
var<workgroup> partial: array<f32, SUBGROUPS * HD>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) slot: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let t = group.y;
    if t >= batch[0] {
        return;
    }
    let head = group.x;
    let len = batch[1] + t + 1u;
    let start = len - min(len, shape.window);
    let row_words = shape.n_kv * HD / 2u;
    let kv_head = head / (shape.n_head / shape.n_kv);
    let qb = t * shape.stride + head * shape.q_head_len;

    var q: array<vec2<f32>, PAIRS>;
    var acc: array<vec2<f32>, PAIRS>;
    let pairs = select(PAIRS, PAIRS - 1u, HD % 64u != 0u && lane >= (HD % 64u) / 2u);
    for (var k = 0u; k < pairs; k++) {
        let e = qb + 2u * (lane + 32u * k);
        q[k] = vec2<f32>(qkv[e], qkv[e + 1u]) * shape.scale;
        acc[k] = vec2<f32>(0.0);
    }
    var r: array<f32, MAX_REL>;
    var sink = 0.0;
    if shape.n_rel > 0u {
        let rb = t * shape.stride + shape.rel_at + head * shape.n_rel;
        for (var i = 0u; i < shape.n_rel; i++) {
            r[i] = qkv[rb + i];
        }
        sink = qkv[t * shape.stride + shape.sink_at + head];
    }
    var m = LOWEST;
    var l = 0.0;
    let first = kv_head * HD / 2u + lane;
    for (var p = start + slot; p < len; p += SUBGROUPS) {
        let row = p % shape.slots * row_words + first;
        var qk = 0.0;
        for (var k = 0u; k < pairs; k++) {
            qk += dot(q[k], unpack2x16float(kc[row + 32u * k]));
        }
        var s = subgroupAdd(qk);
        if shape.n_rel > 0u {
            let dist = len - 1u - p;
            var bias = 0.0;
            if dist < shape.extent {
                for (var i = 0u; i < shape.n_rel; i++) {
                    bias += rel_bias[dist * shape.n_rel + i] * r[i];
                }
            }
            s += bias - sink;
        }
        let next = max(m, s);
        let c = exp(m - next);
        let e = exp(s - next);
        l = l * c + e;
        for (var k = 0u; k < pairs; k++) {
            acc[k] = acc[k] * c + e * unpack2x16float(vc[row + 32u * k]);
        }
        m = next;
    }
    if lane == 0u {
        top[slot] = m;
        total[slot] = l;
    }
    for (var k = 0u; k < pairs; k++) {
        let e = slot * HD + 2u * (lane + 32u * k);
        partial[e] = acc[k].x;
        partial[e + 1u] = acc[k].y;
    }
    workgroupBarrier();

    var best = top[0];
    for (var s = 1u; s < SUBGROUPS; s++) {
        best = max(best, top[s]);
    }
    if shape.n_rel > 0u {
        best = max(best, 0.0);
    }
    var den = 0.0;
    for (var s = 0u; s < SUBGROUPS; s++) {
        den += total[s] * exp(top[s] - best);
    }
    if shape.n_rel > 0u {
        den += exp(-best);
    }
    let out = (t * shape.n_head + head) * HD;
    // Each put_q8 block has all 32 lanes. At HD 96 on 64-wide subgroups,
    // only threads 64..95 run the last block; reductions stay in that half.
    for (var e = tid; e < HD; e += THREADS) {
        var o = 0.0;
        for (var s = 0u; s < SUBGROUPS; s++) {
            o += partial[s * HD + e] * exp(top[s] - best);
        }
        o /= den;
        if shape.gate == 1u {
            o /= 1.0 + exp(-qkv[qb + HD + e]);
        } else if shape.gate == 2u {
            o /= 1.0 + exp(-qkv[t * shape.stride + shape.gate_at + head]);
        } else if shape.gate == 3u {
            o /= 1.0 + exp(-qkv[t * shape.stride + shape.gate_at + head * HD + e]);
        }
        put_q8(out + e, o, lane);
    }
}
