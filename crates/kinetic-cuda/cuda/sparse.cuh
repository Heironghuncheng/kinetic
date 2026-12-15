#pragma once

#include "common.cuh"

// The indexer of sparse attention (Qwen4): each position's index key is
// kept as projected, with its rotary position; a block of `ratio` positions
// pools its keys into one, normalized and rotated to the block's first
// position, once the block is complete. A token scores every complete block
// it sees with its index heads, sum over heads of relu(q . k) / sqrt(dim),
// and keeps the `top` best, ties going to the lower block, plus its own
// incomplete block; while it sees no more than `top`, it keeps them all. The
// kept blocks become the attention's mask (attention.cuh), one bit per block.

constexpr unsigned INDEX_SELECT_THREADS = 1024;
// Blocks of positions one score block takes, a warp at a time.
constexpr unsigned INDEX_POOLS = 64;
constexpr unsigned INDEX_SCORE_WARPS = 4;

struct IndexArgs {
    // [first position, token ids...]
    const unsigned* batch;
    // Per token, `heads` queries of `dim`, normalized and rotated in place.
    float* q;
    // Per token, its key as projected.
    const float* k;
    const float* q_norm;
    const float* k_norm;
    // The key of every position, and the pooled key of every complete block.
    float* keys;
    float* pooled;
    // Per token of the launch, a score per block, `blocks` apart.
    float* scores;
    // Per token, `words` words of one bit per block.
    unsigned* keep;
    // Per token, its (time, row, column) rotary position, or null when the
    // batch has none and tokens turn by their position.
    const unsigned* grid;
    // The rotary position of every position, three values each.
    unsigned* positions;
    unsigned heads;
    unsigned dim;
    unsigned rope_dims;
    float rope_base;
    float eps;
    unsigned ratio;
    unsigned top;
    unsigned blocks;
    unsigned words;
    // Tokens of the launch, and the first of them in the batch.
    unsigned n;
    unsigned first;
    // Positions `keys` holds as a ring, or 0 when it holds every position.
    unsigned ring;
    // Per-pair divisors of the rotation frequencies, or null, and the
    // factor rotated values are scaled by.
    const float* rope_factors;
    float rope_mscale;
};

// Where `keys` holds the key of position `pos`.
__device__ __forceinline__ size_t index_key_at(const IndexArgs& a, unsigned pos) {
    return static_cast<size_t>(a.ring ? pos % a.ring : pos) * a.dim;
}

// RMS norm of one head and the NeoX rotation of its first `rope_dims` values,
// pair j by `at[j % 3]`; block `dim` threads, thread i holding element i.
__device__ __forceinline__ float index_head(const IndexArgs& a, float v, float w, const unsigned* at) {
    __shared__ float rotated[1024];
    const unsigned i = threadIdx.x;
    v *= (1.0f / sqrtf(block_sum(v * v) / static_cast<float>(a.dim) + a.eps)) * w;
    rotated[i] = v;
    __syncthreads();
    if (i < a.rope_dims) {
        const unsigned half = a.rope_dims / 2, j = i % half;
        float theta = static_cast<float>(at[j % 3]) *
                      powf(a.rope_base, -static_cast<float>(2 * j) / static_cast<float>(a.rope_dims));
        if (a.rope_factors) theta /= a.rope_factors[j];
        float s, c;
        sincosf(theta, &s, &c);
        s *= a.rope_mscale;
        c *= a.rope_mscale;
        const float x0 = rotated[j], x1 = rotated[j + half];
        v = i == j ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    __syncthreads();
    return v;
}

// grid (tokens, heads + 1), block dim: the index queries prepared, and each
// token's key and rotary position stored at its position.
extern "C" __global__ void index_prepare(IndexArgs a) {
    const unsigned t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const unsigned pos = a.batch[0] + t;
    unsigned at[3];
    for (unsigned c = 0; c < 3; ++c) at[c] = a.grid ? a.grid[3 * t + c] : pos;
    if (h == a.heads) {
        a.keys[index_key_at(a, pos) + i] = a.k[static_cast<size_t>(t) * a.dim + i];
        if (i < 3) a.positions[3 * static_cast<size_t>(pos) + i] = at[i];
        return;
    }
    float* q = a.q + (static_cast<size_t>(t) * a.heads + h) * a.dim;
    q[i] = index_head(a, q[i], a.q_norm[i], at);
}

// grid tokens, block dim: the pooled key of the block a token completes.
extern "C" __global__ void index_pool(IndexArgs a) {
    const unsigned pos = a.batch[0] + blockIdx.x, i = threadIdx.x;
    if ((pos + 1) % a.ratio != 0) return;
    const unsigned b = (pos + 1) / a.ratio - 1, first = b * a.ratio;
    float sum = 0.0f;
    for (unsigned r = 0; r < a.ratio; ++r) sum += a.keys[index_key_at(a, first + r) + i];
    const unsigned* at = a.positions + 3 * static_cast<size_t>(first);
    const float v = index_head(a, sum / static_cast<float>(a.ratio), a.k_norm[i], at);
    a.pooled[static_cast<size_t>(b) * a.dim + i] = v;
}

// Blocks a token at `pos` sees whole.
__device__ __forceinline__ unsigned index_seen(const IndexArgs& a, unsigned pos) {
    return (pos + 1) / a.ratio;
}

// grid (tokens of the launch, blocks / INDEX_POOLS), block 32 *
// INDEX_SCORE_WARPS: the scores of tokens that see more than `top` blocks.
extern "C" __global__ void index_scores(IndexArgs a) {
    const unsigned t = a.first + blockIdx.x;
    const unsigned seen = index_seen(a, a.batch[0] + t);
    if (seen <= a.top) return;
    const unsigned warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const float* q = a.q + static_cast<size_t>(t) * a.heads * a.dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(a.dim));
    const unsigned end = min(seen, (blockIdx.y + 1) * INDEX_POOLS);
    for (unsigned b = blockIdx.y * INDEX_POOLS + warp; b < end; b += INDEX_SCORE_WARPS) {
        const float* k = a.pooled + static_cast<size_t>(b) * a.dim;
        float score = 0.0f;
        for (unsigned h = 0; h < a.heads; ++h) {
            float dot = 0.0f;
            for (unsigned i = lane; i < a.dim; i += WARP) dot = fmaf(q[h * a.dim + i], k[i], dot);
            score += fmaxf(warp_sum(dot), 0.0f);
        }
        if (lane == 0) a.scores[static_cast<size_t>(blockIdx.x) * a.blocks + b] = score * scale;
    }
}

// The bits of a float as an unsigned whose order is the floats' total order.
__device__ __forceinline__ unsigned index_order(float f) {
    const unsigned bits = __float_as_uint(f);
    return bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u);
}

// Sum of one value per thread over the block, the same in every thread.
__device__ __forceinline__ unsigned index_count(unsigned v) {
    __shared__ unsigned part[WARP];
    const unsigned warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
#pragma unroll
    for (unsigned o = WARP / 2; o > 0; o /= 2) v += __shfl_xor_sync(FULL_MASK, v, o);
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    v = lane < blockDim.x / WARP ? part[lane] : 0;
#pragma unroll
    for (unsigned o = WARP / 2; o > 0; o /= 2) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}

// grid tokens of the launch, block INDEX_SELECT_THREADS: a token's mask.
// The `top`-th largest score is found a bit at a time from the highest;
// blocks above it are kept, and of those equal to it the lowest, as many as
// are still missing.
extern "C" __global__ void index_select(IndexArgs a) {
    const unsigned t = a.first + blockIdx.x;
    const unsigned seen = index_seen(a, a.batch[0] + t);
    unsigned* keep = a.keep + static_cast<size_t>(t) * a.words;
    if (seen <= a.top) {
        for (unsigned w = threadIdx.x; w < a.words; w += blockDim.x) keep[w] = 0xffffffffu;
        return;
    }
    const float* scores = a.scores + static_cast<size_t>(blockIdx.x) * a.blocks;
    unsigned bound = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned trial = bound | (1u << bit);
        unsigned above = 0;
        for (unsigned b = threadIdx.x; b < seen; b += blockDim.x) above += index_order(scores[b]) >= trial;
        if (index_count(above) >= a.top) bound = trial;
    }
    unsigned greater = 0;
    for (unsigned b = threadIdx.x; b < seen; b += blockDim.x) greater += index_order(scores[b]) > bound;
    unsigned missing = a.top - index_count(greater);

    __shared__ unsigned ties[INDEX_SELECT_THREADS];
    for (unsigned w0 = 0; w0 < a.words; w0 += blockDim.x) {
        const unsigned w = w0 + threadIdx.x;
        unsigned bits = 0, equal = 0;
        for (unsigned j = 0; j < 32 && w < a.words; ++j) {
            const unsigned b = 32 * w + j;
            if (b >= seen) {
                bits |= 1u << j;
                continue;
            }
            const unsigned o = index_order(scores[b]);
            if (o > bound) bits |= 1u << j;
            equal += o == bound;
        }
        ties[threadIdx.x] = equal;
        __syncthreads();
        // ties in earlier words of this round, then of the whole round
        unsigned before = 0, round = 0;
        for (unsigned u = 0; u < blockDim.x; ++u) {
            before += u < threadIdx.x ? ties[u] : 0;
            round += ties[u];
        }
        __syncthreads();
        if (w < a.words) {
            unsigned taken = before;
            for (unsigned j = 0; j < 32 && equal > 0; ++j) {
                const unsigned b = 32 * w + j;
                if (b < seen && index_order(scores[b]) == bound) {
                    if (taken < missing) bits |= 1u << j;
                    ++taken;
                }
            }
            keep[w] = bits;
        }
        missing = round >= missing ? 0 : missing - round;
    }
}

// grid words / 256, block 256: the blocks any of `n` tokens keeps, from
// their masks of `words` words each.
extern "C" __global__ void index_union(const unsigned* keep, unsigned* out, unsigned words, unsigned n) {
    const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= words) return;
    unsigned bits = 0;
    for (unsigned t = 0; t < n; ++t) bits |= keep[static_cast<size_t>(t) * words + w];
    out[w] = bits;
}
