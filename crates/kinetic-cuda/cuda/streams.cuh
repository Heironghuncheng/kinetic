#pragma once

#include "quantize.cuh"

// A residual kept as several streams (hyper-connections, Qwen4) and its
// hashed n-gram input. A token's row holds `count` streams of `d` values;
// `d` is a multiple of 32 and blocks are whole warps, so every warp that
// writes a GEMV input covers whole quantization blocks.

constexpr unsigned STREAM_THREADS = 256;

// Sum of the squares of a stream's `d` values over the block.
__device__ __forceinline__ float stream_squares(const float* x, unsigned d) {
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    return block_sum(ss);
}

__device__ __forceinline__ float stream_scale(float squares, unsigned d, float eps) {
    return 1.0f / sqrtf(squares / static_cast<float>(d) + eps);
}

// grid tokens * count, block STREAM_THREADS: each stream normalized on its
// own, times its own weights, into the input `out` of rows of count * d.
extern "C" __global__ void stream_norm(const float* x, const float* weight, Act out, unsigned count,
                                       unsigned d, float eps) {
    const size_t row = static_cast<size_t>(blockIdx.x) * d;
    const float* w = weight + static_cast<size_t>(blockIdx.x % count) * d;
    const float scale = stream_scale(stream_squares(x + row, d), d, eps);
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) out.put(row + i, x[row + i] * (scale * w[i]));
}

// grid tokens, block `rank`: the gate's low rank silu(low / count) into the
// input `out`, and with `inject` each stream's output weight
// 2 sigmoid(inject / count).
extern "C" __global__ void stream_low(const float* low, const float* inject, Act out, float* weights,
                                      unsigned rank, unsigned count) {
    const unsigned t = blockIdx.x, i = threadIdx.x;
    const float share = 1.0f / static_cast<float>(count);
    const size_t at = static_cast<size_t>(t) * rank + i;
    out.put(at, silu(low[at] * share));
    if (inject && i < count) weights[t * count + i] = 2.0f * sigmoid(inject[t * count + i] * share);
}

// grid (tokens, d / blockDim): the block input, the mean over the streams of
// each normalized stream times the sigmoid of its gate.
extern "C" __global__ void stream_mix(const float* normed, const float* gate, Act out, unsigned count,
                                      unsigned d) {
    const unsigned t = blockIdx.x, j = blockIdx.y * blockDim.x + threadIdx.x;
    float h = 0.0f;
    for (unsigned s = 0; s < count; ++s) {
        const size_t at = (static_cast<size_t>(t) * count + s) * d + j;
        h += normed[at] * sigmoid(gate[at]);
    }
    out.put(static_cast<size_t>(t) * d + j, h * (1.0f / static_cast<float>(count)));
}

// x[t, s] += weights[t, s] y[t] over `n` values of x: a block's output added
// to every stream with that stream's weight.
extern "C" __global__ void stream_add(float* x, const float* y, const float* weights, unsigned count,
                                      unsigned d, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned row = i / d;
    x[i] += y[row / count * d + i % d] * weights[row];
}

// The rows of `x`, `d` values each, copied into every one of `count`
// streams, over `n` values of `wide`.
extern "C" __global__ void stream_spread(float* wide, const float* x, unsigned count, unsigned d,
                                         unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) wide[i] = x[i / (count * d) * d + i % d];
}

struct NgramArgs {
    // [first position, token ids...]
    const unsigned* batch;
    // The streams, updated in place.
    float* x;
    // Per token: one key per stream, and one value for all.
    const float* key;
    const float* value;
    const float* key_norm;
    const float* query_norm;
    const float* conv_norm;
    // `taps` weights per channel, oldest input first.
    const float* conv;
    // Per token and stream: the gated value, then its normalized copy, the
    // convolution's input.
    float* gated;
    float* normed;
    // The last convolution inputs, row `pos % ring` holding position `pos`.
    float* ring;
    unsigned n;
    unsigned count;
    unsigned d;
    unsigned taps;
    unsigned dilation;
    unsigned ring_len;
    float eps;
};

// grid (tokens, count), block STREAM_THREADS: per stream, the key and the
// stream as the query, each normalized, give a gate on the shared value:
// sigmoid(sign(a) sqrt(|a|)) for their scaled dot product a.
extern "C" __global__ void ngram_gate(NgramArgs a) {
    const unsigned t = blockIdx.x, s = blockIdx.y, d = a.d;
    const size_t row = (static_cast<size_t>(t) * a.count + s) * d;
    const float* key = a.key + row;
    const float* x = a.x + row;
    const float* kn = a.key_norm + static_cast<size_t>(s) * d;
    const float* qn = a.query_norm + static_cast<size_t>(s) * d;
    const float ks = stream_scale(stream_squares(key, d), d, a.eps);
    const float xs = stream_scale(stream_squares(x, d), d, a.eps);
    float dot = 0.0f;
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) dot += (key[i] * (ks * kn[i])) * (x[i] * (xs * qn[i]));
    const float score = block_sum(dot) / sqrtf(static_cast<float>(d));
    const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score));
    const float* value = a.value + static_cast<size_t>(t) * d;
    float* gated = a.gated + row;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) {
        const float g = value[i] * gate;
        gated[i] = g;
        ss = fmaf(g, g, ss);
    }
    const float gs = stream_scale(block_sum(ss), d, a.eps);
    const float* cn = a.conv_norm + static_cast<size_t>(s) * d;
    for (unsigned i = threadIdx.x; i < d; i += blockDim.x) a.normed[row + i] = gated[i] * (gs * cn[i]);
}

// grid channels / STREAM_THREADS, block STREAM_THREADS, a thread per
// channel of all streams, tokens in order: the dilated causal convolution of
// the normalized gated values, x += gated + silu(convolution).
extern "C" __global__ void ngram_conv(NgramArgs a) {
    const unsigned width = a.count * a.d;
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const float* w = a.conv + static_cast<size_t>(c) * a.taps;
    const unsigned pos0 = a.batch[0];
    for (unsigned t = 0; t < a.n; ++t) {
        const unsigned pos = pos0 + t;
        const size_t at = static_cast<size_t>(t) * width + c;
        const float in = a.normed[at];
        a.ring[static_cast<size_t>(pos % a.ring_len) * width + c] = in;
        float y = w[a.taps - 1] * in;
        for (unsigned k = 0; k + 1 < a.taps; ++k) {
            const unsigned back = (a.taps - 1 - k) * a.dilation;
            const unsigned p = (pos + a.ring_len - back % a.ring_len) % a.ring_len;
            y += w[k] * a.ring[static_cast<size_t>(p) * width + c];
        }
        a.x[at] += a.gated[at] + silu(y);
    }
}
