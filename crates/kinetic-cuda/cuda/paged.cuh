#pragma once

#include "common.cuh"

// Keys and values held a block of `ratio` positions at a time in a cache
// of fewer blocks, with a table giving each block of the sequence the
// cache block that holds it (attention.cuh reads through it).

struct KvPlaceArgs {
    // Per move: the block, its cache block, and the staged block it comes
    // from or ~0 when it holds nothing yet.
    const unsigned* moves;
    const __half* k_in;
    const __half* v_in;
    __half* k;
    __half* v;
    unsigned* table;
    unsigned ratio;
    unsigned kv_dim;
};

// grid (moves, ratio), block 256: one row of a moved block.
extern "C" __global__ void kv_place(KvPlaceArgs a) {
    const unsigned* m = a.moves + 3 * blockIdx.x;
    const unsigned block = m[0], slot = m[1], staged = m[2], r = blockIdx.y;
    if (r == 0 && threadIdx.x == 0) a.table[block] = slot;
    if (staged == ~0u) return;
    const size_t src = (static_cast<size_t>(staged) * a.ratio + r) * a.kv_dim;
    const size_t dst = (static_cast<size_t>(slot) * a.ratio + r) * a.kv_dim;
    for (unsigned i = threadIdx.x; i < a.kv_dim; i += blockDim.x) {
        a.k[dst + i] = a.k_in[src + i];
        a.v[dst + i] = a.v_in[src + i];
    }
}

struct KvTakeArgs {
    const unsigned* table;
    const __half* k;
    const __half* v;
    __half* k_out;
    __half* v_out;
    unsigned ratio;
    unsigned kv_dim;
    unsigned pos;
};

// grid tokens, block 256: the rows of positions pos, pos + 1, ...
extern "C" __global__ void kv_take(KvTakeArgs a) {
    const unsigned p = a.pos + blockIdx.x;
    const size_t src = (static_cast<size_t>(a.table[p / a.ratio]) * a.ratio + p % a.ratio) * a.kv_dim;
    const size_t dst = static_cast<size_t>(blockIdx.x) * a.kv_dim;
    for (unsigned i = threadIdx.x; i < a.kv_dim; i += blockDim.x) {
        a.k_out[dst + i] = a.k[src + i];
        a.v_out[dst + i] = a.v[src + i];
    }
}
