// Exact two-pass tail-biting trellis. One workgroup tracks all reduced states of a row.
// Storing predecessor decisions makes the backwards pass independent of the codebook.
#include "packed_kv.h"
#include <hip/hip_fp16.h>

namespace {
struct Encode {
    const __half *normalized;
    const float *residual, *std;
    const bf *cb;
    uint32_t *codes;
    bf *scales;
    const int *lengths, *slots;
    int rows, rin, rout, heads, pool_slots, batch, row_offset;
    bool half_cb;
};

template <int Bits, bool Value> __global__ void encode_rows(Encode a) {
    constexpr int P = 1 << Bits, S = 1024 / P;
    int row = blockIdx.x, state = threadIdx.x;
    int64_t dst = int64_t(row / a.rin) * a.rout + row % a.rin + a.row_offset;
    if (a.slots) {
        int g = row / a.heads, slot = a.slots[g % a.batch];
        int middle = a.lengths[slot] - 354;
        if (middle < 0 || middle >= a.rout)
            middle = a.rout - 1;
        dst = ((int64_t(g / a.batch) * a.pool_slots + slot) * a.heads + row % a.heads) * a.rout + middle;
    }
    __shared__ __half w[128], cost[2][S];
    __shared__ unsigned char history[128][S], symbols[128];
    __shared__ int selected;
    __shared__ unsigned winners[S / 32];
    __half cb[P];
#pragma unroll
    for (int p = 0; p < P; ++p)
        cb[p] = a.half_cb ? reinterpret_cast<const __half *>(a.cb)[p * S + state]
                          : __float2half_rn(float(a.cb[p * S + state]));
    for (int d = state; d < 128; d += S) {
        if (a.normalized)
            w[d] = a.normalized[int64_t(row) * 128 + d];
        else {
            float sd = a.std[row];
            float scale = __fdiv_rn(2.f, sd), value = a.residual[int64_t(row) * 128 + d], product;
            asm("v_mul_f32 %0, %1, %2" : "=v"(product) : "v"(value), "v"(scale));
            w[d] = __float2half_rn(product);
            if (d == 0)
                a.scales[dst] = bf(sd * 0.5f);
        }
    }
    const __half zero = __float2half_rn(0.f), inf = __ushort_as_half(0x7c00);
    for (int pass = 0; pass < 2; ++pass) {
        cost[0][state] = (pass == 0 || selected == state) ? zero : inf;
        __syncthreads();
        for (int t = 0; t < 128; ++t) {
            int column = pass ? 127 - t : ((63 - t) & 127);
            __half x = w[column];
            unsigned best = UINT32_MAX;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                __half delta = __hsub(x, cb[p]);
                __half v = __hfma(delta, delta, cost[t & 1][(p * S + state) >> Bits]);
                unsigned key = (unsigned(__half_as_ushort(v)) << Bits) | p;
                best = min(best, key);
            }
            cost[(t + 1) & 1][state] = __ushort_as_half(best >> Bits);
            history[t][state] = best & (P - 1);
            __syncthreads();
        }
        if (!pass) {
            unsigned key = unsigned(__half_as_ushort(cost[0][state])) * S + state;
            for (int i = 16; i; i >>= 1)
                key = min(key, __shfl_xor(key, i));
            if ((state & 31) == 0)
                winners[state / 32] = key;
            __syncthreads();
            if (state == 0) {
                for (int i = 0; i < S / 32; ++i)
                    key = min(key, winners[i]);
                int s = key & (S - 1);
                for (int t = 127; t >= 64; --t)
                    s = (history[t][s] * S + s) >> Bits;
                selected = s;
            }
        } else if (state == 0) {
            int s = selected;
            for (int d = 0; d < 128; ++d) {
                symbols[d] = s & (P - 1);
                s = (history[127 - d][s] * S + s) >> Bits;
            }
        }
        __syncthreads();
    }
    if (state < Bits * 4) {
        uint32_t word = 0;
        for (int j = 0; j < 4; ++j) {
            int byte = state * 4 + j;
            if constexpr (Bits == 2 && Value)
                byte = (byte & 16) + ((byte & 1) << 3) + ((byte & 15) >> 1);
            for (int e = 0; e < 8 / Bits; ++e)
                word |= uint32_t(symbols[byte * (8 / Bits) + e]) << (8 * j + Bits * e);
        }
        a.codes[dst * Bits * 4 + state] = word;
    }
}
} // namespace

hipError_t encode(const uintptr_t *p, const int64_t *s, float, hipStream_t stream) {
    Encode a{(const __half *)p[1],
             (float *)p[0],
             (float *)p[2],
             (bf *)p[3],
             (uint32_t *)p[4],
             (bf *)p[5],
             (int *)p[6],
             (int *)p[7],
             int(s[0]),
             int(s[1]),
             int(s[2]),
             int(s[5]),
             int(s[6]),
             int(s[7]),
             int(s[8]),
             bool(s[9])};
    if (!a.rows)
        return hipSuccess;
    if (s[3] == 4)
        encode_rows<4, false><<<a.rows, 64, 0, stream>>>(a);
    else if (s[4])
        encode_rows<2, true><<<a.rows, 256, 0, stream>>>(a);
    else
        encode_rows<2, false><<<a.rows, 256, 0, stream>>>(a);
    return hipGetLastError();
}
