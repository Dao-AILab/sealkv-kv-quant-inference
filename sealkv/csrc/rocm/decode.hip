#include "packed_kv.h"

namespace {
// A wave owns a sequence tile and shares its K/V fragment across a GQA group.
// On RDNA4 each half-wave owns eight consecutive reduction coordinates.
// The launch always has 32 threads. Giving LLVM the actual bound avoids spilling
// live FP32 accumulators to scratch under its default 1024-thread workgroup limit.
template <int K, int V> __global__ __launch_bounds__(32) void grouped_decode(Frame f) {
    const int part = blockIdx.x, kv = blockIdx.y, batch = blockIdx.z;
    const int group = f.heads / f.kv, lane = threadIdx.x, c = lane & 15, half = lane >> 4;
    const int slot = f.slots ? f.slots[batch] : batch;
    const int length = f.lengths ? f.lengths[slot] : f.length;
    const int middle = max(128, ((length + 31) & ~31) - 256);
    const int64_t head = int64_t(slot) * f.kv + kv;
    const int query = batch * f.heads + kv * group + c;
    const int tiles = (length + 15) / 16;
    frag q[8];
    accum8 acc[8]{};
    __shared__ bf values[16][128 + 8];
    __shared__ bf table[(K == 4 && V == 4) ? 1024 : 1];
    if constexpr (K == 4 && V == 4)
        for (int i = lane; i < 128; i += 32)
            reinterpret_cast<frag *>(table)[i] = reinterpret_cast<const frag *>(f.cb)[i];
    __syncthreads();
    for (int i = 0; i < 8; ++i)
        q[i] = c < group ? *reinterpret_cast<const frag *>(f.q + query * 128 + i * 16 + half * 8) : frag{};
    float top = -INFINITY, total = 0;
    for (int tile = tiles * part / f.splits; tile < tiles * (part + 1) / f.splits; ++tile) {
        const int t = tile * 16 + c;
        accum8 score{};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            frag k, v;
            int d = 16 * i + half * 8;
            if (tile < 8) {
                int64_t off = (head * 128 + t) * 128 + d;
                k = *reinterpret_cast<const frag *>(f.kh + off);
                v = *reinterpret_cast<const frag *>(f.vh + off);
            } else if (tile < middle / 16) {
                int64_t row = head * f.sm + t - 128;
                k = unpack8<K, false>(f, (K == 4 && V == 4) ? table : f.cb, row, d);
                v = unpack8<V, true>(f, (K == 4 && V == 4) ? table : f.cb, row, d);
            } else {
                int64_t off = (head * 256 + ((t - 128) & 255)) * 128 + d;
                k = *reinterpret_cast<const frag *>(f.kt + off);
                v = *reinterpret_cast<const frag *>(f.vt + off);
            }
            *reinterpret_cast<frag *>(&values[c][i * 16 + half * 8]) = v;
            score = mma(k, q[i], score);
        }
        float maximum = -INFINITY;
        for (int e = 0; e < 8; ++e) {
            score[e] = tile * 16 + half * 8 + e < length ? score[e] * f.factor : -INFINITY;
            maximum = fmaxf(maximum, score[e]);
        }
        maximum = fmaxf(top, fmaxf(maximum, __shfl_xor(maximum, 16)));
        float alpha = expf(top - maximum);
        frag p;
        float sum = 0;
        for (int e = 0; e < 8; ++e) {
            float weight = expf(score[e] - maximum);
            p[e] = bf(weight);
            sum += weight;
        }
        total = total * alpha + sum + __shfl_xor(sum, 16);
        top = maximum;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            frag v;
            for (int e = 0; e < 8; ++e)
                v[e] = values[half * 8 + e][16 * i + c];
            acc[i] = mma(v, p, acc[i] * alpha);
        }
        __syncthreads();
    }
    if (c >= group)
        return;
    int64_t idx = int64_t(query) * f.splits + part;
    for (int i = 0; i < 8; ++i)
        for (int e = 0; e < 8; ++e) {
            int d = i * 16 + half * 8 + e;
            float value = total > 0 ? acc[i][e] / total : 0;
            if (f.splits == 1)
                f.out[query * 128 + d] = bf(value);
            else
                f.partial[idx * 128 + d] = value;
        }
    if (f.splits != 1 && !half)
        f.lse[idx] = top + logf(total);
}

template <int K, int V> __global__ void direct_decode(Frame f) {
    int part = blockIdx.x, h = blockIdx.y, b = blockIdx.z, lane = threadIdx.x;
    int slot = f.slots ? f.slots[b] : b;
    int length = f.lengths ? f.lengths[slot] : f.length;
    int middle = max(128, ((length + 31) & ~31) - 256);
    int64_t head = int64_t(slot) * f.kv + h / (f.heads / f.kv);
    int query = b * f.heads + h;
    float top = -INFINITY, total = 0, acc[4]{}, q[4];
    for (int i = 0; i < 4; ++i)
        q[i] = float(f.q[query * 128 + 32 * i + lane]);
    int tiles = (length + 15) / 16;
    for (int t = tiles * part / f.splits * 16; t < min(length, tiles * (part + 1) / f.splits * 16); ++t) {
        float score = 0;
        for (int i = 0; i < 4; ++i)
            score += q[i] * read_kv<K, false>(f, head, t, 32 * i + lane, middle);
        for (int step = 16; step; step >>= 1)
            score += __shfl_xor(score, step);
        score *= f.factor;
        float next = fmaxf(top, score), alpha = expf(top - next), weight = expf(score - next);
        for (int i = 0; i < 4; ++i)
            acc[i] = acc[i] * alpha + weight * read_kv<V, true>(f, head, t, 32 * i + lane, middle);
        total = total * alpha + weight;
        top = next;
    }
    int64_t idx = int64_t(query) * f.splits + part;
    for (int i = 0; i < 4; ++i) {
        float x = total ? acc[i] / total : 0;
        if (f.splits == 1)
            f.out[query * 128 + i * 32 + lane] = bf(x);
        else
            f.partial[idx * 128 + i * 32 + lane] = x;
    }
    if (f.splits != 1 && !lane)
        f.lse[idx] = top + logf(total);
}

__global__ void merge_partials(Frame f) {
    int q = blockIdx.x, d = threadIdx.x;
    __shared__ float weights[256], maxima[4], divisor;
    const int64_t base = int64_t(q) * f.splits;
    float hi = -INFINITY;
    for (int s = d; s < f.splits; s += 128)
        hi = fmaxf(hi, f.lse[base + s]);
    for (int i = 16; i; i /= 2)
        hi = fmaxf(hi, __shfl_xor(hi, i));
    if ((d & 31) == 0)
        maxima[d / 32] = hi;
    __syncthreads();
    hi = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    float sum = 0;
    for (int s = d; s < f.splits; s += 128) {
        float w = hi == -INFINITY ? 0 : expf(f.lse[base + s] - hi);
        weights[s] = w;
        sum += w;
    }
    for (int i = 16; i; i /= 2)
        sum += __shfl_xor(sum, i);
    __syncthreads();
    if ((d & 31) == 0)
        maxima[d / 32] = sum;
    __syncthreads();
    if (!d)
        divisor = 1.f / fmaxf(maxima[0] + maxima[1] + maxima[2] + maxima[3], 1.f);
    __syncthreads();
    float acc = 0;
    for (int s = 0; s < f.splits; ++s)
        acc = fmaf(weights[s], f.partial[(base + s) * 128 + d], acc);
    f.out[q * 128 + d] = bf(acc * divisor);
}
template <int K, int V> void attend(Frame f, int batch, bool direct, hipStream_t stream) {
    if (direct)
        direct_decode<K, V><<<dim3(f.splits, f.heads, batch), 32, 0, stream>>>(f);
    else
        grouped_decode<K, V><<<dim3(f.splits, f.kv, batch), 32, 0, stream>>>(f);
}
} // namespace

hipError_t decode(const uintptr_t *p, const int64_t *s, float scale, hipStream_t stream) {
    Frame f{(bf *)p[0],      (bf *)p[1],   (bf *)p[2],   (uint8_t *)p[3], (bf *)p[4],
            (uint8_t *)p[5], (bf *)p[6],   (bf *)p[7],   (bf *)p[8],      (uint32_t *)p[9],
            (bf *)p[10],     (int *)p[11], (int *)p[12], (float *)p[13],  (float *)p[14],
            (bf *)p[15],     int(s[1]),    int(s[2]),    int(s[3]),       int(s[4]),
            int(s[5]),       scale};
    if (!s[0])
        return hipSuccess;
    if (s[6] == 2)
        attend<2, 2>(f, s[0], s[9], stream);
    else if (s[7] == 2)
        attend<4, 2>(f, s[0], s[9], stream);
    else
        attend<4, 4>(f, s[0], s[9], stream);
    auto error = hipGetLastError();
    if (error != hipSuccess || f.splits == 1 || !s[8])
        return error;
    merge_partials<<<s[0] * s[1], 128, 0, stream>>>(f);
    return hipGetLastError();
}

hipError_t merge(const uintptr_t *p, const int64_t *s, float, hipStream_t stream) {
    Frame f{};
    f.partial = reinterpret_cast<float *>(p[0]);
    f.lse = reinterpret_cast<float *>(p[1]);
    f.out = reinterpret_cast<bf *>(p[2]);
    f.splits = s[1];
    if (s[0]) merge_partials<<<s[0], 128, 0, stream>>>(f);
    return hipGetLastError();
}
