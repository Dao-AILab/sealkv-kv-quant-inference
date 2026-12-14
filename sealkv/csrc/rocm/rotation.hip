#include "packed_kv.h"
namespace {
struct Rotation {
    const bf *q, *k, *v, *sign;
    bf *out, *rk, *rv, *sk, *sv;
    const int *lengths, *slots;
    int n, hq, hk;
    int64_t q0, q1, k0, k1, v0, v1, o0, o1;
};
__global__ void rotate(Rotation a) {
    int tile = blockIdx.x, side = 0, qtiles = (a.n * a.hq + 15) / 16, kvtiles = (a.n * a.hk + 15) / 16;
    if (tile >= qtiles) {
        tile -= qtiles;
        side = 1;
        if (tile >= kvtiles) {
            tile -= kvtiles;
            side = 2;
        }
    }
    int heads = side ? a.hk : a.hq;
    int c = threadIdx.x & 15, half = (threadIdx.x >> 4) & 1, col = (threadIdx.x / 32) * 16 + c;
    int r = 16 * tile + c;
    auto x = side == 0 ? a.q : side == 1 ? a.k : a.v;
    int64_t s0 = side == 0   ? a.q0
                 : side == 1 ? a.k0
                             : a.v0,
            s1 = side == 0   ? a.q1
                 : side == 1 ? a.k1
                             : a.v1;
    accum8 acc{};
    for (int i = 0; i < 8; ++i) {
        frag data{}, sign;
        if (r < a.n * heads) {
            auto ptr = x + (r / heads) * s0 + (r % heads) * s1 + 16 * i + 8 * half;
            for (int e = 0; e < 8; ++e)
                data[e] = ptr[e];
        }
        for (int e = 0; e < 8; ++e)
            sign[e] = a.sign[(16 * i + 8 * half + e) * 128 + col];
        acc = mma(data, sign, acc);
    }
    for (int e = 0; e < 8; ++e) {
        int row = 16 * tile + 8 * half + e;
        if (row >= a.n * heads)
            continue;
        int n = row / heads, h = row % heads;
        bf y = bf(acc[e] * 0.08838834764831845f);
        if (!side)
            a.out[n * a.o0 + h * a.o1 + col] = y;
        else {
            int slot = a.slots[n], pos = a.lengths[slot] - 1;
            int64_t head = int64_t(slot) * heads + h;
            (side == 1 ? a.rk : a.rv)[(head * 256 + ((pos - 128) & 255)) * 128 + col] = y;
            if (pos >= 0 && pos < 128)
                (side == 1 ? a.sk : a.sv)[(head * 128 + pos) * 128 + col] = y;
        }
    }
}
__global__ void advance(int *lengths, const int *slots, int n, int dummy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int slot = slots[i];
        if (slot == dummy)
            atomicExch(lengths + slot, 0);
        else
            ++lengths[slot];
    }
}
} // namespace
hipError_t rotation(const uintptr_t *p, const int64_t *s, float, hipStream_t st) {
    Rotation a{(bf *)p[0], (bf *)p[1], (bf *)p[2], (bf *)p[3],  (bf *)p[4],   (bf *)p[5],
               (bf *)p[6], (bf *)p[7], (bf *)p[8], (int *)p[9], (int *)p[10], int(s[0]),
               int(s[1]),  int(s[2]),  s[3],       s[4],        s[5],         s[6],
               s[7],       s[8],       s[9],       s[10]};
    int tiles = (a.n * a.hq + 15) / 16 + 2 * ((a.n * a.hk + 15) / 16);
    if (tiles)
        rotate<<<tiles, 256, 0, st>>>(a);
    return hipGetLastError();
}
hipError_t bump(const uintptr_t *p, const int64_t *s, float, hipStream_t st) {
    if (s[0])
        advance<<<(s[0] + 63) / 64, 64, 0, st>>>((int *)p[0], (int *)p[1], s[0], s[1]);
    return hipGetLastError();
}
