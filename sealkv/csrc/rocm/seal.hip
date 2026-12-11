#include "packed_kv.h"

namespace {
struct Seal {
    const bf *k, *v;
    const int *lengths, *slots;
    uint32_t *records;
    float *residual;
    int *sealed;
    uint8_t *nibbles;
    bf *scales;
    int batch, heads, pool_slots, blocks, chunk, offset, layers;
    int64_t kstride, vstride;
};

// With device lengths the input is a cross-layer ring. Otherwise the row stride
// spans the original prompt and only 'chunk' rows occupy the temporary buffer.
template <bool Ring> __global__ void block_means(Seal a) {
    int d = threadIdx.x, key = blockIdx.x, h = key % a.heads;
    int layer = 0, n = 0, block = 0, token = 0;
    int64_t input_head, record_head, row;
    if constexpr (Ring) {
        n = (key / a.heads) % a.batch;
        layer = key / (a.heads * a.batch);
        int slot = a.slots[n], r = a.lengths[slot] - 354;
        block = r >= 0 && r < 16 * a.blocks ? r / 16 : a.blocks - 1;
        row = (max(r, 0) & ~15) & 255;
        token = max(r, 0) & 15;
        input_head = record_head = (int64_t(layer) * a.pool_slots + slot) * a.heads + h;
        if (a.sealed && !layer && !h && !d)
            a.sealed[slot] = max(r + 1, 0);
    } else {
        block = key / a.heads;
        input_head = record_head = h;
        row = int64_t(block) * 16;
    }
    auto rec = a.records ? a.records + (record_head * a.blocks + block + a.offset / 16) * 36 : nullptr;
    __shared__ float peak[4];
    __shared__ uint8_t packed[128];
    uint32_t scale_word = 0;
    for (int side = 0; side < (a.v ? 2 : 1); ++side) {
        auto x = (side ? a.v : a.k) + input_head * (side ? a.vstride : a.kstride) + row * 128 + d;
        float v[16];
        for (int i = 0; i < 16; ++i)
            v[i] = float(x[i * 128]);
        float tree[16];
        for (int i = 0; i < 16; ++i)
            tree[i] = v[i];
        for (int stride = 1; stride < 16; stride *= 2)
            for (int i = 0; i < 16; i += stride * 2)
                tree[i] += tree[i + stride];
        float mean = tree[0] * .0625f, hi = fabsf(mean);
        for (int i = 16; i; i /= 2)
            hi = fmaxf(hi, __shfl_xor(hi, i));
        if ((d & 31) == 0)
            peak[d / 32] = hi;
        __syncthreads();
        hi = fmaxf(fmaxf(peak[0], peak[1]), fmaxf(peak[2], peak[3]));
        bf scale = bf(hi * (1.f / 7.f));
        int nib = min(15, max(0, int(rintf(__fdiv_rn(mean, fmaxf(float(scale), 1.e-30f)))) + 8));
        packed[side ? mean_position<true>(d) : mean_position<false>(d)] = nib;
        __syncthreads();
        if (rec && d < 16) {
            uint32_t word = 0;
            for (int j = 0; j < 8; ++j)
                word |= uint32_t(packed[8 * d + j]) << (4 * j);
            rec[side * 16 + d] = word;
        }
        scale_word |= uint32_t(__builtin_bit_cast(uint16_t, scale)) << (side * 16);
        float deq = (nib - 8) * float(scale);
        if constexpr (Ring) {
            a.residual[(int64_t(side) * a.layers * a.batch * a.heads + key) * 128 + d] = v[token] - deq;
        } else {
            int64_t dest = (int64_t(side) * a.heads + h) * a.chunk + row;
            for (int i = 0; i < 16; ++i)
                a.residual[(dest + i) * 128 + d] = v[i] - deq;
            if (a.nibbles) {
                int64_t idx = int64_t(h) * a.chunk / 16 + block;
                a.nibbles[idx * 128 + d] = nib;
                if (!d)
                    a.scales[idx] = scale;
            }
        }
        __syncthreads();
    }
    if (rec && d < 4)
        rec[32 + d] = d ? 0 : scale_word;
}

struct Moments {
    float mean, m2;
};
__device__ inline Moments combine(Moments a, Moments b, float count) {
    float diff = b.mean - a.mean;
    return {fmaf(diff, .5f, a.mean), fmaf(diff * diff, count * .5f, a.m2 + b.m2)};
}

__global__ void row_std(const float *x, float *out, bool wide) {
    // The locked Torch Welford implementation vectorizes pairs, then reduces
    // neighboring lanes with ascending shuffle offsets. Small row counts use 64 lanes.
    int lane = threadIdx.x;
    x += int64_t(blockIdx.x) * 128;
    Moments m;
    if (wide) {
        m = combine({x[2 * lane], 0}, {x[2 * lane + 1], 0}, 1);
        __shared__ Moments other[32];
        if (lane >= 32)
            other[lane - 32] = m;
        __syncthreads();
        if (lane >= 32)
            return;
        m = combine(m, other[lane], 2);
    } else {
        Moments v[2];
        for (int j = 0; j < 2; ++j) {
            float a = x[2 * lane + j], b = x[2 * lane + j + 64], delta = b - a, mean = fmaf(delta, .5f, a);
            v[j] = {mean, delta * (b - mean)};
        }
        m = combine(v[0], v[1], 2);
    }
    for (int i = 1; i < 32; i *= 2) {
        Moments next{__shfl_down(m.mean, i), __shfl_down(m.m2, i)};
        m = combine(m, next, 4 * i);
    }
    if (!lane)
        out[blockIdx.x] = fmaxf(sqrtf(m.m2 / 128), 1.e-12f);
}
} // namespace

hipError_t seal(const uintptr_t *p, const int64_t *s, float, hipStream_t stream) {
    Seal a{
        (bf *)p[0],      (bf *)p[1], (int *)p[2], (int *)p[3], (uint32_t *)p[4], (float *)p[5], (int *)p[6],
        (uint8_t *)p[7], (bf *)p[8], int(s[0]),   int(s[1]),   int(s[2]),        int(s[3]),     int(s[4]),
        int(s[5]),       int(s[6]),  s[7],        s[8]};
    if (a.slots)
        block_means<true><<<a.layers * a.batch * a.heads, 128, 0, stream>>>(a);
    else
        block_means<false><<<a.chunk / 16 * a.heads, 128, 0, stream>>>(a);
    return hipGetLastError();
}

hipError_t deviation(const uintptr_t *p, const int64_t *s, float, hipStream_t stream) {
    if (!s[0])
        return hipSuccess;
    bool wide = s[0] < 16;
    row_std<<<s[0], wide ? 64 : 32, 0, stream>>>((float *)p[0], (float *)p[1], wide);
    return hipGetLastError();
}
