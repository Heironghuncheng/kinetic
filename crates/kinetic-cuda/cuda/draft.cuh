// Kernels of block drafters. `block_conv` is a grouped dynamic depthwise
// convolution along the rows of a draft block, whose first row is the
// block's first: row r mixes rows r - t, t < taps, each channel with a base
// weight plus a correction its group of channels shares, and either writes
// the result or adds it to `out`. `row_top_k` finds the k largest values of
// each row and their indices, largest first, the lower index first among
// equals.

constexpr unsigned CONV_THREADS = 256;
constexpr unsigned TOP_THREADS = 256;
constexpr unsigned TOP_MAX = 32;

extern "C" __global__ void block_conv(float* out, const float* x, const float* coef,
                                      const float* base, unsigned d, unsigned taps,
                                      unsigned group, unsigned side, unsigned add) {
    const unsigned r = blockIdx.x, c = blockIdx.y * CONV_THREADS + threadIdx.x;
    if (c >= d) return;
    const unsigned groups = d / group;
    const float* delta = coef + r * 2 * taps * groups + side * taps * groups;
    float acc = 0.0f;
    for (unsigned t = 0; t < taps && t <= r; ++t) {
        const float w = base[(side * taps + t) * d + c] + delta[t * groups + c / group];
        acc += w * x[(r - t) * d + c];
    }
    out[r * d + c] = add ? out[r * d + c] + acc : acc;
}

__device__ inline bool top_before(float a, unsigned i, float b, unsigned j) {
    return a > b || (a == b && i < j);
}

extern "C" __global__ void row_top_k(const float* x, unsigned len, unsigned k,
                                     unsigned* ids, float* vals) {
    __shared__ float best_v[TOP_THREADS];
    __shared__ unsigned best_i[TOP_THREADS];
    __shared__ unsigned best_t[TOP_THREADS];
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const float* xs = x + static_cast<size_t>(row) * len;

    float v[TOP_MAX];
    unsigned idx[TOP_MAX];
    unsigned have = 0;
    for (unsigned i = tid; i < len; i += TOP_THREADS) {
        const float xi = xs[i];
        if (have == k && !(xi > v[k - 1])) continue;
        unsigned at = have < k ? have++ : k - 1;
        while (at > 0 && xi > v[at - 1]) {
            v[at] = v[at - 1];
            idx[at] = idx[at - 1];
            --at;
        }
        v[at] = xi;
        idx[at] = i;
    }

    unsigned next = 0;
    for (unsigned round = 0; round < k; ++round) {
        best_v[tid] = next < have ? v[next] : -INFINITY;
        best_i[tid] = next < have ? idx[next] : 0xffffffffu;
        best_t[tid] = tid;
        __syncthreads();
        for (unsigned s = TOP_THREADS / 2; s > 0; s >>= 1) {
            if (tid < s && top_before(best_v[tid + s], best_i[tid + s], best_v[tid], best_i[tid])) {
                best_v[tid] = best_v[tid + s];
                best_i[tid] = best_i[tid + s];
                best_t[tid] = best_t[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            ids[row * k + round] = best_i[0];
            vals[row * k + round] = best_v[0];
        }
        if (tid == best_t[0]) ++next;
        __syncthreads();
    }
}
