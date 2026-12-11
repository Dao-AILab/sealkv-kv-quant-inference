#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

using bf = __bf16;
using frag = bf __attribute__((ext_vector_type(8)));
using accum8 = float __attribute__((ext_vector_type(8)));

__device__ inline accum8 mma(frag a, frag b, accum8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

template <bool Value> __host__ __device__ constexpr int mean_position(int d) {
    if constexpr (Value)
        return ((d & 31) >> 2) * 16 + (d >> 5) * 4 + (d & 3);
    return (d & ~15) + ((d & 4) << 1) + ((d & 8) >> 1) + (d & 3);
}

template <int Bits, bool Value> __device__ inline int byte_position(int b) {
    if constexpr (Bits == 2 && Value)
        return (b & 16) + 2 * (b & 7) + ((b >> 3) & 1);
    return b;
}

struct Frame {
    const bf *q, *kh, *vh;
    const uint8_t *kc;
    const bf *ks;
    const uint8_t *vc;
    const bf *vs, *kt, *vt;
    const uint32_t *mean;
    const bf *cb;
    const int *lengths, *slots;
    float *partial, *lse;
    bf *out;
    int heads, kv, sm, length, splits;
    float factor;
};

template <int Bits, bool Value> __device__ inline float unpack(const Frame &f, int64_t row, int d) {
    const auto bytes = (Value ? f.vc : f.kc) + row * (16 * Bits);
    int b = d * Bits / 8;
    unsigned lo = bytes[byte_position<Bits, Value>(b)];
    unsigned hi = bytes[byte_position<Bits, Value>((b + 1) & (16 * Bits - 1))];
    int index = ((lo | hi << 8) >> (d * Bits % 8)) & 1023;
    const auto rec = f.mean + (row >> 4) * 36;
    int pos = mean_position<Value>(d);
    int nibble = (rec[(Value ? 16 : 0) + pos / 8] >> (pos % 8 * 4)) & 15;
    auto raw = uint16_t(rec[32] >> (Value ? 16 : 0));
    float mean = float(__builtin_bit_cast(bf, raw)) * (nibble - 8);
    return fmaf(float(f.cb[index]), float((Value ? f.vs : f.ks)[row]), mean);
}

template <int Bits, bool Value>
__device__ inline float read_kv(const Frame &f, int64_t head, int t, int d, int middle) {
    if (t < 128)
        return float((Value ? f.vh : f.kh)[(head * 128 + t) * 128 + d]);
    if (t < middle)
        return unpack<Bits, Value>(f, head * f.sm + t - 128, d);
    return float((Value ? f.vt : f.kt)[(head * 256 + ((t - 128) & 255)) * 128 + d]);
}

// Eight adjacent dimensions share a residual scale and a single look-ahead byte.
// A 2-bit V row interleaves the low and high halves of each 16-byte packet.
template <int Bits, bool Value>
__device__ inline frag unpack8(const Frame &f, const bf *table, int64_t row, int d) {
    const auto bytes = (Value ? f.vc : f.kc) + row * (16 * Bits);
    int b = d * Bits / 8;
    uint32_t word;
    if constexpr (Bits == 4)
        word = *reinterpret_cast<const uint32_t *>(bytes + b);
    else if constexpr (!Value)
        word = *reinterpret_cast<const uint16_t *>(bytes + b);
    else
        word = bytes[byte_position<2, true>(b)] | (bytes[byte_position<2, true>(b + 1)] << 8);
    unsigned extra = bytes[byte_position<Bits, Value>((b + Bits) & (16 * Bits - 1))];
    const auto record = f.mean + (row >> 4) * 36;
    float scale = float((Value ? f.vs : f.ks)[row]);
    float mus = float(__builtin_bit_cast(bf, uint16_t(record[32] >> (Value ? 16 : 0))));
    frag result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int pos = mean_position<Value>(d + i);
        int u = (record[(Value ? 16 : 0) + pos / 8] >> ((pos & 7) * 4)) & 15;
        unsigned window = word >> (i * Bits);
        if (i * Bits + 10 > 8 * Bits)
            window |= extra << (8 * Bits - i * Bits);
        result[i] = bf(fmaf(float(table[window & 1023]), scale, (u - 8) * mus));
    }
    return result;
}
