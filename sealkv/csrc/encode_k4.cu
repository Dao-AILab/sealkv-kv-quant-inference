// SealKV 4-bit prefill encoder for the CPTC trellis (L=10, K=4, T=128). It is a bit-exact CUDA replacement for the
// Triton `quantize` of the reference CPTC code. It also has a one-pass tail-biting encoder (selected by ctx < 0),
// a single-launch K and V entry point, and a fused block-mean prologue.
//   cost(p, sr) = fma_rn_f16(d, d, a[(64p + sr) >> 4]), d = sub_rn_f16(W_t, cb[64p + sr]); min over p, lowest-p tie-break.
//   forward1 (perm1, a = 0) -> argmin -> half backtrace -> forward2 (perm2, a = inf except the middle state) -> backtrace.
// The lane's 16 codebook pairs are loaded pre-packed as 32-bit words; the 16-way min is written as 3-input groups;
// the backtrace is branch-free (all 32 lanes evaluate candidate p = lane & 15; duplicates do not change the min).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

#include "encoder_intrinsics.h"

constexpr int T = 128, SR = 64, NENT = 129;
constexpr int ENT = SR * 2;                                   // bytes per history entry
constexpr int WARP_SMEM = NENT * ENT + T * 2 + T;             // history + W row + state record: 16896 B

__device__ __forceinline__ int tpos(int s) { return (s & 3) * 16 + (s >> 2); }
__device__ __forceinline__ __half2 u2h(uint32_t v) { __half2 r; *reinterpret_cast<uint32_t*>(&r) = v; return r; }
__device__ __forceinline__ __half2 hmin3(__half2 a, __half2 b, __half2 c) { return row_min2(row_min2(a, b), c); }

// forward step: Ain / Aout = history entries (bytes), W broadcast value, lane codebook words
__device__ __forceinline__ void fstep(const unsigned char* __restrict__ Ain, unsigned char* __restrict__ Aout,
                                      __half w, const uint32_t (&cbw)[16], int aoff, int wpos4) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(Ain + aoff);
    const uint4 v1 = *reinterpret_cast<const uint4*>(Ain + aoff + 16);
    const uint32_t A[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const __half2 W2 = __half2half2(w);
    __half2 c[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const __half2 d = __hsub2(W2, u2h(cbw[p]));
        const __half2 a = (p & 1) ? __high2half2(u2h(A[p >> 1])) : __low2half2(u2h(A[p >> 1]));
        c[p] = __hfma2(d, d, a);
    }
    const __half2 m1 = hmin3(c[0], c[1], c[2]), m2 = hmin3(c[3], c[4], c[5]), m3 = hmin3(c[6], c[7], c[8]);
    const __half2 m4 = hmin3(c[9], c[10], c[11]), m5 = hmin3(c[12], c[13], c[14]);
    const __half2 m = row_min2(hmin3(m1, m2, m3), hmin3(m4, m5, c[15]));
    *reinterpret_cast<__half2*>(Aout + wpos4) = m;
}

// backtrace step (branch-free): returns full state s = 64p* + state
__device__ __forceinline__ int bstep(const unsigned char* __restrict__ Abefore, __half w,
                                     const __half* __restrict__ cbT, int state, int p) {
    const __half a = *reinterpret_cast<const __half*>(Abefore + 2 * tpos((64 * p + state) >> 4));
    const __half d = __hsub(w, cbT[state * 16 + p]);
    const __half cost = __hfma(d, d, a);
    const uint32_t cand = (static_cast<uint32_t>(__half_as_ushort(cost)) << 16) | static_cast<uint32_t>(p);
    return 64 * static_cast<int>(__reduce_min_sync(ROW_MASK, cand) & 15u) + state;
}

// Backtrace step (same numerics as bstep): state (warp-uniform, the state after this step) -> the state before it.
// Candidate p = lane & 15 (lanes 16..31 duplicate it). The code this step emits is state & 15, whatever the winning
// p is, so callers record the state sequence and pack the codes afterwards.
__device__ __forceinline__ int bstep2(const unsigned char* __restrict__ Aent, __half w, const unsigned char* __restrict__ cbTb,
                                      int state, int p2, uint32_t p) {
    const __half a = *reinterpret_cast<const __half*>(Aent + ((state >> 4) << 5) + p2);
    const __half c = *reinterpret_cast<const __half*>(cbTb + (state << 5) + p2);
    const __half d = __hsub(w, c);
    const __half cost = __hfma(d, d, a);
    const uint32_t cand = __byte_perm(p, static_cast<uint32_t>(__half_as_ushort(cost)), 0x5410);
    const uint32_t r = __reduce_min_sync(ROW_MASK, cand);
    return static_cast<int>(((r & 15u) << 2) | static_cast<uint32_t>(state >> 4));
}

// Backtrace step with a shorter dependency chain: the current state s is carried as (r, hp), s = 4*(r & 15) + hp,
// where r is the previous step's packed min (warp-uniform). Then s >> 4 = (r >> 2) & 3, so a[4p + (s >> 4)] is at
// Akp2 + ((r & 12) << 3), and cb[64p + s] is at cbh + ((r & 15) << 7). Returns the new packed min; the state before
// this step is 4*(r' & 15) + ((r >> 2) & 3).
__device__ __forceinline__ uint32_t bstep3(const unsigned char* __restrict__ Akp2, __half w,
                                           const unsigned char* __restrict__ cbh, uint32_t r, uint32_t p) {
    const __half a = *reinterpret_cast<const __half*>(Akp2 + ((r & 12u) << 3));
    const __half c = *reinterpret_cast<const __half*>(cbh + ((r & 15u) << 7));
    const __half2 d = __hsub2(__half2half2(w), __half2half2(c));
    const __half2 cost = __hfma2(d, d, __half2half2(a));
    const uint32_t cand = __byte_perm(p, *reinterpret_cast<const uint32_t*>(&cost), 0x5410);
    return __reduce_min_sync(ROW_MASK, cand);
}
__device__ __forceinline__ int st_of(uint32_t r, int hp) { return static_cast<int>(((r & 15u) << 2) | static_cast<uint32_t>(hp)); }

// code word from 8 recorded states: byte j of the 8-byte-aligned run holds the state whose low nibble is the code of
// column (base + 7 - j), i.e. nibble position 7 - j of the word
__device__ __forceinline__ uint32_t pack_rev8(const unsigned char* run) {
    const uint2 v = *reinterpret_cast<const uint2*>(run);
    uint32_t w = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w |= ((v.x >> (8 * j)) & 15u) << (4 * (7 - j));
        w |= ((v.y >> (8 * j)) & 15u) << (4 * (3 - j));
    }
    return w;
}

template <int WARPS, bool F32, int CTX>
__global__ void __launch_bounds__(32 * WARPS)
viterbi_kernel(const __half* __restrict__ W, const float* __restrict__ X, const float* __restrict__ STD,
               const __half* __restrict__ cb, const uint32_t* __restrict__ cbw_tab, int32_t* __restrict__ codes_a,
               __nv_bfloat16* __restrict__ scale_a, int R, int rin, int rout, int R1, int32_t* __restrict__ codes_b,
               __nv_bfloat16* __restrict__ scale_b) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned char* H = smem + warp * WARP_SMEM;
    __half* Wr = reinterpret_cast<__half*>(H + NENT * ENT);
    unsigned char* S1 = H + NENT * ENT + T * 2;                           // backtrace state record
    __half* cbT = reinterpret_cast<__half*>(smem + WARPS * WARP_SMEM);   // cbT[sr * 16 + p] = cb[64p + sr]
    const unsigned char* cbTb = reinterpret_cast<const unsigned char*>(cbT);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) cbT[(i & 63) * 16 + (i >> 6)] = cb[i];

    const int h = lane >> 3, j = lane & 7;
    const int aoff = h * 32;                                          // bytes: group h's 16 predecessor costs
    const int wpos4 = 2 * ((j & 3) * 16 + 4 * h + 2 * (j >> 2));      // bytes: tpos(sr1) * 2 (4-byte aligned)
    uint32_t cbw[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) cbw[p] = __ldg(cbw_tab + lane * 16 + p);
    const int sA = 4 * ((2 * lane) & 15) + ((2 * lane) >> 4), sB = 4 * ((2 * lane + 1) & 15) + ((2 * lane + 1) >> 4);
    const int pl = lane & 15, p2 = 2 * pl;
    __syncthreads();

    const __half hinf = __ushort_as_half(0x7C00), hzero = __ushort_as_half(0);
    for (int grow = blockIdx.x * WARPS + warp; grow < R; grow += gridDim.x * WARPS) {
        const bool second = grow >= R1;
        const int row = second ? grow - R1 : grow;                     // row within its destination
        int32_t* __restrict__ codes = second ? codes_b : codes_a;
        __nv_bfloat16* __restrict__ scale_out = second ? scale_b : scale_a;
        if constexpr (F32) {
            // sf = 2 / std (fp32 IEEE div), xn = fp16_rn(x * sf) (fp32 mul)
            const float sd = STD[grow];
            const float sf = 2.0f / sd;
            const float4 v = reinterpret_cast<const float4*>(X + static_cast<size_t>(grow) * T)[lane];
            __half2 lo = __halves2half2(row_scale_half(v.x, sf), row_scale_half(v.y, sf));
            __half2 hi = __halves2half2(row_scale_half(v.z, sf), row_scale_half(v.w, sf));
            uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&lo); pk.y = *reinterpret_cast<uint32_t*>(&hi);
            reinterpret_cast<uint2*>(Wr)[lane] = pk;
            if (lane == 0) scale_out[static_cast<size_t>(row / rin) * rout + (row % rin)] = row_bf16(sd / 2.0f);
        } else {
            reinterpret_cast<uint2*>(Wr)[lane] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(grow) * T)[lane];
        }
        reinterpret_cast<uint32_t*>(H)[lane] = 0u;
        __syncwarp();
        // forward1 over 2*CTX columns around the wrap point: steps 0..CTX-1 ping-pong 0 <-> 1 (column CTX-1-t),
        // steps CTX..2CTX-1 entry t-CTX+2 -> t-CTX+3 (column 127+CTX-t). CTX = 64 gives the bit-exact search;
        // CTX < 64 narrows the context used to pick the tail-biting wrap state (not bit-exact).
#pragma unroll 1
        for (int t = 0; t < CTX; t += 2) {
            fstep(H, H + ENT, Wr[CTX - 1 - t], cbw, aoff, wpos4);
            __syncwarp();
            fstep(H + ENT, (t + 2 < CTX) ? H : H + 2 * ENT, Wr[CTX - 2 - t], cbw, aoff, wpos4);
            __syncwarp();
        }
        {
            const unsigned char* src = H + 2 * ENT;
#pragma unroll 2
            for (int t = CTX; t < 2 * CTX; ++t, src += ENT) {
                fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[127 + CTX - t], cbw, aoff, wpos4);
                __syncwarp();
            }
        }
        // terminal argmin over entry CTX+2 (lowest index on ties)
        const unsigned char* Af = H + (CTX + 2) * ENT;
        const int s0 = 2 * lane, s1 = 2 * lane + 1;
        const uint32_t k0 = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(Af + 2 * tpos(s0))) << 16) | s0;
        const uint32_t k1 = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(Af + 2 * tpos(s1))) << 16) | s1;
        int state = static_cast<int>(__reduce_min_sync(ROW_MASK, min(k0, k1)) & 0xFFFFu);
        // half backtrace t = 127..64: a before step t = entry t - 62, column 191 - t
        {
            uint32_t r = static_cast<uint32_t>(state) >> 2; int hp = state & 3;
#pragma unroll 8
            for (int t = 2 * CTX - 1; t >= CTX; --t) {
                const uint32_t rn = bstep3(H + (t - CTX + 2) * ENT + p2, Wr[127 + CTX - t], cbTb + p2 + (hp << 5), r, pl);
                hp = static_cast<int>((r >> 2) & 3u); r = rn;
            }
            state = st_of(r, hp);
        }
        const int mid = state;
        __syncwarp();
        // forward2: entry 0 = inf except mid; step t: entry t -> t+1, column 127 - t
        reinterpret_cast<__half2*>(H)[lane] = __halves2half2(sA == mid ? hzero : hinf, sB == mid ? hzero : hinf);
        __syncwarp();
        {
            const unsigned char* src = H;
#pragma unroll 2
            for (int t = 0; t < T; ++t, src += ENT) {
                fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[127 - t], cbw, aoff, wpos4);
                __syncwarp();
            }
        }
        // full backtrace from mid, recording the state after each step t (its low nibble is column 127 - t's code);
        // nibble c -> word c >> 3, bits 4 (c & 7): lane l's columns 8l..8l+7 are steps 127-8l-7..127-8l
        {
            uint32_t r = static_cast<uint32_t>(mid) >> 2; int hp = mid & 3;
#pragma unroll 8
            for (int t = T - 1; t >= 0; --t) {
                S1[t] = static_cast<unsigned char>(st_of(r, hp));
                const uint32_t rn = bstep3(H + t * ENT + p2, Wr[127 - t], cbTb + p2 + (hp << 5), r, pl);
                hp = static_cast<int>((r >> 2) & 3u); r = rn;
            }
        }
        __syncwarp();
        if (lane < 16) codes[(static_cast<size_t>(row / rin) * rout + (row % rin)) * 16 + lane] =
            static_cast<int32_t>(pack_rev8(S1 + 120 - 8 * (lane & 15)));
        __syncwarp();
    }
}


// ---- One-pass tail-biting encoder (circular Viterbi with E warm-up columns). Not bit-exact with the two-pass search;
// the trellis, codebook, numerics (fstep / bstep) and code format are the same.
//   warm-up: E steps over columns 127 - t from a = 0.
//   window: 128 steps; column 127-E-k for k <= 127-E, else 255-E-k.
//   The survivor path of the best state at window entry 64 is traced back during window steps 64..127. Its start
//   state s0 is the candidate tail-biting state. A backtrace from s0 at the window end either meets the hidden path
//   (then the path is consistent) or ends in s0. Otherwise a third backtrace and one constrained window pass
//   (a = inf except the start state) give a consistent path.
// A consistent window path is the optimal tail-biting path through its wrap state.
constexpr int CVA_WARP_SMEM = NENT * ENT + T * 2 + T;         // + S1 (128 B): 16896 B

template <int E>
__device__ __forceinline__ int cva_col(int k) { return (k <= 127 - E) ? 127 - E - k : 255 - E - k; }

template <int E>
__device__ __forceinline__ void cva_window(unsigned char* H, const __half* Wr, const uint32_t (&cbw)[16], int aoff,
                                           int wpos4) {
    const unsigned char* src = H;
#pragma unroll 2
    for (int k = 0; k < T - E; ++k, src += ENT) {
        fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[127 - E - k], cbw, aoff, wpos4);
        __syncwarp();
    }
#pragma unroll 2
    for (int k = T - E; k < T; ++k, src += ENT) {
        fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[255 - E - k], cbw, aoff, wpos4);
        __syncwarp();
    }
}

// set nibble of column c (owned by lane c >> 3) to code q
__device__ __forceinline__ uint32_t put_nib(uint32_t word, int lane, int c, int q) {
    const int sh = 4 * (c & 7);
    return (lane == (c >> 3)) ? ((word & ~(0xFu << sh)) | (static_cast<uint32_t>(q & 15) << sh)) : word;
}

template <int WARPS, bool F32, int E>
__global__ void __launch_bounds__(32 * WARPS)
cva_kernel(const __half* __restrict__ W, const float* __restrict__ X, const float* __restrict__ STD,
           const __half* __restrict__ cb, const uint32_t* __restrict__ cbw_tab, int32_t* __restrict__ codes_a,
           __nv_bfloat16* __restrict__ scale_a, int R, int rin, int rout, int R1, int32_t* __restrict__ codes_b,
           __nv_bfloat16* __restrict__ scale_b) {
    static_assert(E % 2 == 0 && E >= 2 && E <= 128, "warm-up length");
    extern __shared__ __align__(16) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned char* H = smem + warp * CVA_WARP_SMEM;
    __half* Wr = reinterpret_cast<__half*>(H + NENT * ENT);
    unsigned char* S1 = H + NENT * ENT + T * 2;
    __half* cbT = reinterpret_cast<__half*>(smem + WARPS * CVA_WARP_SMEM);   // cbT[sr * 16 + p] = cb[64p + sr]
    const unsigned char* cbTb = reinterpret_cast<const unsigned char*>(cbT);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) cbT[(i & 63) * 16 + (i >> 6)] = cb[i];

    const int h = lane >> 3, j = lane & 7;
    const int aoff = h * 32;
    const int wpos4 = 2 * ((j & 3) * 16 + 4 * h + 2 * (j >> 2));
    uint32_t cbw[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) cbw[p] = __ldg(cbw_tab + lane * 16 + p);
    const int sA = 4 * ((2 * lane) & 15) + ((2 * lane) >> 4), sB = 4 * ((2 * lane + 1) & 15) + ((2 * lane + 1) >> 4);
    const int pl = lane & 15, p2 = 2 * pl;
    __syncthreads();

    const __half hinf = __ushort_as_half(0x7C00), hzero = __ushort_as_half(0);
    for (int grow = blockIdx.x * WARPS + warp; grow < R; grow += gridDim.x * WARPS) {
        const bool second = grow >= R1;
        const int row = second ? grow - R1 : grow;
        int32_t* __restrict__ codes = second ? codes_b : codes_a;
        __nv_bfloat16* __restrict__ scale_out = second ? scale_b : scale_a;
        if constexpr (F32) {
            const float4 v = reinterpret_cast<const float4*>(X + static_cast<size_t>(grow) * T)[lane];
            float sd;
            if (STD) {
                sd = STD[grow];
            } else {                                   // row std (population), two-pass over the warp's 128 values
                float s = (v.x + v.y) + (v.z + v.w);
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(ROW_MASK, s, o);
                const float mean = s * (1.0f / 128.0f);
                const float a0 = v.x - mean, a1 = v.y - mean, a2 = v.z - mean, a3 = v.w - mean;
                float q2 = (a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3);
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) q2 += __shfl_xor_sync(ROW_MASK, q2, o);
                sd = fmaxf(sqrtf(q2 * (1.0f / 128.0f)), 1e-12f);
            }
            const float sf = 2.0f / sd;
            __half2 lo = __halves2half2(row_scale_half(v.x, sf), row_scale_half(v.y, sf));
            __half2 hi = __halves2half2(row_scale_half(v.z, sf), row_scale_half(v.w, sf));
            uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&lo); pk.y = *reinterpret_cast<uint32_t*>(&hi);
            reinterpret_cast<uint2*>(Wr)[lane] = pk;
            if (lane == 0) scale_out[static_cast<size_t>(row / rin) * rout + (row % rin)] = row_bf16(sd / 2.0f);
        } else {
            reinterpret_cast<uint2*>(Wr)[lane] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(grow) * T)[lane];
        }
        reinterpret_cast<uint32_t*>(H)[lane] = 0u;
        __syncwarp();
#pragma unroll 1
        for (int t = 0; t < E; t += 2) {
            fstep(H, H + ENT, Wr[127 - t], cbw, aoff, wpos4);
            __syncwarp();
            fstep(H + ENT, H, Wr[126 - t], cbw, aoff, wpos4);
            __syncwarp();
        }
        // window steps k = 0..63 (column 127-E-k)
        {
            const unsigned char* src = H;
#pragma unroll 2
            for (int k = 0; k < 64; ++k, src += ENT) {
                fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[127 - E - k], cbw, aoff, wpos4);
                __syncwarp();
            }
        }
        // hidden traceback: from the best state at entry 64, one backtrace step (hk = 127 - k, column k - E) per
        // forward step k = 64..127, recording the states of window steps 63..0; its start state is s0
        int hs;
        {
            const unsigned char* Am = H + 64 * ENT;
            const int s0i = 2 * lane, s1i = 2 * lane + 1;
            const uint32_t k0 = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(Am + 2 * tpos(s0i))) << 16) | s0i;
            const uint32_t k1 = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(Am + 2 * tpos(s1i))) << 16) | s1i;
            hs = static_cast<int>(__reduce_min_sync(ROW_MASK, min(k0, k1)) & 0xFFFFu);
        }
        uint32_t hr = static_cast<uint32_t>(hs) >> 2; int hh = hs & 3;
        {
            const unsigned char* src = H + 64 * ENT;
#pragma unroll 2
            for (int k = 64; k < 128 - E; ++k, src += ENT) {
                S1[127 - k] = static_cast<unsigned char>(st_of(hr, hh));
                const uint32_t rn = bstep3(H + (127 - k) * ENT + p2, Wr[k - E], cbTb + p2 + (hh << 5), hr, pl);
                hh = static_cast<int>((hr >> 2) & 3u); hr = rn;
                fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[127 - E - k], cbw, aoff, wpos4);
                __syncwarp();
            }
#pragma unroll 2
            for (int k = (128 - E > 64 ? 128 - E : 64); k < T; ++k, src += ENT) {
                S1[127 - k] = static_cast<unsigned char>(st_of(hr, hh));
                const uint32_t rn = bstep3(H + (127 - k) * ENT + p2, Wr[k - E], cbTb + p2 + (hh << 5), hr, pl);
                hh = static_cast<int>((hr >> 2) & 3u); hr = rn;
                fstep(src, const_cast<unsigned char*>(src) + ENT, Wr[255 - E - k], cbw, aoff, wpos4);
                __syncwarp();
            }
        }
        const int s0 = st_of(hr, hh);
        // end backtrace from s0 (the tail-biting end state): window steps 127..64 recorded, then 63..0 until it meets
        // the hidden path (consistent: that path starts in s0) or reaches the start (consistent iff it ends in s0)
        uint32_t r = static_cast<uint32_t>(s0) >> 2; int hp = s0 & 3;
#pragma unroll 4
        for (int k = T - 1; k >= 128 - E && k >= 64; --k) {
            S1[k] = static_cast<unsigned char>(st_of(r, hp));
            const uint32_t rn = bstep3(H + k * ENT + p2, Wr[255 - E - k], cbTb + p2 + (hp << 5), r, pl);
            hp = static_cast<int>((r >> 2) & 3u); r = rn;
        }
#pragma unroll 4
        for (int k = (127 - E < 127 ? 127 - E : 127); k >= 64; --k) {
            S1[k] = static_cast<unsigned char>(st_of(r, hp));
            const uint32_t rn = bstep3(H + k * ENT + p2, Wr[127 - E - k], cbTb + p2 + (hp << 5), r, pl);
            hp = static_cast<int>((r >> 2) & 3u); r = rn;
        }
        __syncwarp();
        int k = 63;
        for (; k >= 0; --k) {
            const int v = S1[k];
            if (v == st_of(r, hp)) break;
            __syncwarp();
            S1[k] = static_cast<unsigned char>(st_of(r, hp));
            const uint32_t rn = bstep3(H + k * ENT + p2, Wr[127 - E - k], cbTb + p2 + (hp << 5), r, pl);
            hp = static_cast<int>((r >> 2) & 3u); r = rn;
        }
        int state = st_of(r, hp);
        if (k < 0 && state != s0) {
            // BT3 from the end backtrace's start state
            const int s3 = state;
            __syncwarp();
            {
                uint32_t r3 = static_cast<uint32_t>(state) >> 2; int h3 = state & 3;
#pragma unroll 8
                for (int kk = T - 1; kk >= 0; --kk) {
                    S1[kk] = static_cast<unsigned char>(st_of(r3, h3));
                    const uint32_t rn = bstep3(H + kk * ENT + p2, Wr[cva_col<E>(kk)], cbTb + p2 + (h3 << 5), r3, pl);
                    h3 = static_cast<int>((r3 >> 2) & 3u); r3 = rn;
                }
                state = st_of(r3, h3);
            }
            if (state != s3) {
                // fallback: constrained window pass from m = BT3's start state, backtrace from m
                const int m = state;
                __syncwarp();
                reinterpret_cast<__half2*>(H)[lane] = __halves2half2(sA == m ? hzero : hinf, sB == m ? hzero : hinf);
                __syncwarp();
                cva_window<E>(H, Wr, cbw, aoff, wpos4);
                state = m;
                {
                    uint32_t r4 = static_cast<uint32_t>(state) >> 2; int h4 = state & 3;
#pragma unroll 8
                    for (int kk = T - 1; kk >= 0; --kk) {
                        S1[kk] = static_cast<unsigned char>(st_of(r4, h4));
                        const uint32_t rn = bstep3(H + kk * ENT + p2, Wr[cva_col<E>(kk)], cbTb + p2 + (h4 << 5), r4, pl);
                        h4 = static_cast<int>((r4 >> 2) & 3u); r4 = rn;
                    }
                    state = st_of(r4, h4);
                }
            }
        }
        __syncwarp();
        // lane l's columns 8l..8l+7 are window steps (127-E-8l-7 .. 127-E-8l) or (255-E-8l-7 .. 255-E-8l)
        const int ll = lane & 15;
        const uint32_t word = (8 * ll <= 127 - E) ? pack_rev8(S1 + 120 - E - 8 * ll) : pack_rev8(S1 + 248 - E - 8 * ll);
        if (lane < 16) codes[(static_cast<size_t>(row / rin) * rout + (row % rin)) * 16 + lane] = static_cast<int32_t>(word);
        __syncwarp();
    }
}

}  // namespace

// per-lane codebook words: tab[lane * 16 + p] = cb[64p + sr1] | cb[64p + sr2] << 16
torch::Tensor codebook_words(torch::Tensor cb) {
    auto cpu = cb.to(torch::kCPU).contiguous();
    auto tab = torch::empty({32 * 16}, torch::dtype(torch::kInt32));
    const uint16_t* c = reinterpret_cast<const uint16_t*>(cpu.data_ptr<at::Half>());
    int32_t* o = tab.data_ptr<int32_t>();
    for (int lane = 0; lane < 32; ++lane) {
        const int h = lane >> 3, j = lane & 7, l = (j & 3) | ((j & 4) << 1), sr1 = 16 * h + l, sr2 = sr1 + 4;
        for (int p = 0; p < 16; ++p)
            o[lane * 16 + p] = static_cast<int32_t>(static_cast<uint32_t>(c[64 * p + sr1]) |
                                                    (static_cast<uint32_t>(c[64 * p + sr2]) << 16));
    }
    return tab.to(cb.device());
}


template <bool F32>
static void launch_any(const __half* W, const float* X, const float* STD, const __half* cb, const uint32_t* cbw,
                       int32_t* codes, __nv_bfloat16* sc, int R, int rin, int rout, int dev, int warps, int bps,
                       int R1 = -1, int32_t* codes2 = nullptr, __nv_bfloat16* sc2 = nullptr, int ctx = 64) {
    if (R1 < 0) { R1 = R; codes2 = codes; sc2 = sc; }
    int nsm = 0;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto go = [&](auto kern, int nw, int wsm) {
        const int smem = nw * wsm + 1024 * 2;
#if !defined(__HIP_PLATFORM_AMD__)
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
        const int grid = std::min<int>((R + nw - 1) / nw, nsm * bps);
        kern<<<grid, 32 * nw, smem, stream>>>(W, X, STD, cb, cbw, codes, sc, R, rin, rout, R1, codes2, sc2);
    };
    // ctx > 0: the two-pass search with forward-1 context ctx (64 = bit-exact); ctx < 0: one-pass encoder, E = -ctx
    TORCH_CHECK(ctx == 64 || ctx == 48 || ctx == 32 || ctx == -32 || ctx == -40 || ctx == -48 || ctx == -64,
                "encoder variant: ctx in {64 (exact), 48, 32} or one-pass E = -ctx in {32, 40, 48, 64}");
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int NW = 2; // 35 KiB LDS on wave32; four waves would need 68 KiB.
#else
    constexpr int NW = 4;
#endif
    if (ctx == 64) go(viterbi_kernel<NW, F32, 64>, NW, WARP_SMEM);
    else if (ctx == 48) go(viterbi_kernel<NW, F32, 48>, NW, WARP_SMEM);
    else if (ctx == 32) go(viterbi_kernel<NW, F32, 32>, NW, WARP_SMEM);
    else if (ctx == -32) go(cva_kernel<NW, F32, 32>, NW, CVA_WARP_SMEM);
    else if (ctx == -40) go(cva_kernel<NW, F32, 40>, NW, CVA_WARP_SMEM);
    else if (ctx == -48) go(cva_kernel<NW, F32, 48>, NW, CVA_WARP_SMEM);
    else go(cva_kernel<NW, F32, 64>, NW, CVA_WARP_SMEM);
    (void)warps;
}

// fp16 rows in -> codes [R,16] (same contract as the Triton quantize, for testing)
torch::Tensor viterbi_encode(torch::Tensor W, torch::Tensor cb, torch::Tensor cbw, int64_t warps, int64_t bps, int64_t ctx) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kHalf && W.is_contiguous() && W.size(-1) == T, "W [R,128] fp16");
    TORCH_CHECK(cb.dtype() == torch::kHalf && cb.numel() == 1024 && cbw.dtype() == torch::kInt32 && cbw.numel() == 512, "cb/cbw");
    const int R = static_cast<int>(W.numel() / T);
    auto codes = torch::empty({R, 16}, W.options().dtype(torch::kInt32));
    if (R) launch_any<false>(reinterpret_cast<const __half*>(W.data_ptr<at::Half>()), nullptr, nullptr,
                             reinterpret_cast<const __half*>(cb.data_ptr<at::Half>()),
                             reinterpret_cast<const uint32_t*>(cbw.data_ptr<int32_t>()), codes.data_ptr<int32_t>(),
                             nullptr, R, R, R, W.get_device(), static_cast<int>(warps), static_cast<int>(bps), -1, nullptr,
                             nullptr, static_cast<int>(ctx));
    return codes;
}

// fused seal: residual X [G*rin, 128] fp32 + std [G*rin] fp32 -> codes into codes_out rows (g*rout + r) [.,16] int32 and
// bf16(std/2) into scale_out rows (g*rout + r); G groups (heads) of rin rows each; outputs may be store views.
void seal_encode_into(torch::Tensor X, torch::Tensor STD, torch::Tensor cb, torch::Tensor cbw, torch::Tensor codes_out,
                      torch::Tensor scale_out, int64_t rin, int64_t rout, int64_t warps, int64_t bps, int64_t ctx) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat && X.is_contiguous() && X.size(-1) == T, "X [R,128] fp32 contiguous");
    const bool own_std = STD.numel() == 0;                    // one-pass encoder only: row std computed in the kernel
    TORCH_CHECK(!own_std || ctx < 0, "in-kernel std is only for the one-pass encoder (ctx < 0)");
    TORCH_CHECK(own_std || (STD.dtype() == torch::kFloat && STD.is_contiguous() && STD.numel() == X.numel() / T), "std [R] fp32");
    TORCH_CHECK(codes_out.dtype() == torch::kInt32 && codes_out.is_contiguous(), "codes_out int32 contiguous");
    TORCH_CHECK(scale_out.dtype() == torch::kBFloat16 && scale_out.is_contiguous(), "scale_out bf16 contiguous");
    const int R = static_cast<int>(X.numel() / T);
    TORCH_CHECK(R % rin == 0 && codes_out.numel() >= (R / rin) * rout * 16 && scale_out.numel() >= (R / rin) * rout, "row map");
    if (R) launch_any<true>(nullptr, X.data_ptr<float>(), own_std ? nullptr : STD.data_ptr<float>(),
                            reinterpret_cast<const __half*>(cb.data_ptr<at::Half>()),
                            reinterpret_cast<const uint32_t*>(cbw.data_ptr<int32_t>()), codes_out.data_ptr<int32_t>(),
                            reinterpret_cast<__nv_bfloat16*>(scale_out.data_ptr<at::BFloat16>()), R,
                            static_cast<int>(rin), static_cast<int>(rout), X.get_device(), static_cast<int>(warps),
                            static_cast<int>(bps), -1, nullptr, nullptr, static_cast<int>(ctx));
}

// K and V of one layer in ONE launch: X = [K residual rows ; V residual rows], std likewise; K rows (the first R1)
// go to (kc, ks), V rows to (vc, vs); both with the same head mapping (rin rows per head in, rout rows per head out).
void seal_encode_kv(torch::Tensor X, torch::Tensor STD, torch::Tensor cb, torch::Tensor cbw, torch::Tensor kc,
                    torch::Tensor ks, torch::Tensor vc, torch::Tensor vs, int64_t rin, int64_t rout, int64_t warps,
                    int64_t bps, int64_t ctx) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat && X.is_contiguous() && X.size(-1) == T, "X [2R,128] fp32");
    const bool own_std = STD.numel() == 0;                    // one-pass encoder only: row std computed in the kernel
    TORCH_CHECK(!own_std || ctx < 0, "in-kernel std is only for the one-pass encoder (ctx < 0)");
    TORCH_CHECK(own_std || (STD.dtype() == torch::kFloat && STD.is_contiguous() && STD.numel() == X.numel() / T), "std");
    for (auto* t : {&kc, &vc}) TORCH_CHECK(t->dtype() == torch::kInt32 && t->is_contiguous(), "codes int32");
    for (auto* t : {&ks, &vs}) TORCH_CHECK(t->dtype() == torch::kBFloat16 && t->is_contiguous(), "scales bf16");
    const int R = static_cast<int>(X.numel() / T);
    TORCH_CHECK(R % 2 == 0 && (R / 2) % rin == 0, "K and V halves");
    if (R) launch_any<true>(nullptr, X.data_ptr<float>(), own_std ? nullptr : STD.data_ptr<float>(),
                            reinterpret_cast<const __half*>(cb.data_ptr<at::Half>()),
                            reinterpret_cast<const uint32_t*>(cbw.data_ptr<int32_t>()), kc.data_ptr<int32_t>(),
                            reinterpret_cast<__nv_bfloat16*>(ks.data_ptr<at::BFloat16>()), R, static_cast<int>(rin),
                            static_cast<int>(rout), X.get_device(), static_cast<int>(warps), static_cast<int>(bps), R / 2,
                            vc.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(vs.data_ptr<at::BFloat16>()),
                            static_cast<int>(ctx));
}

// ---- Fused prologue: int4 block mean + residual for whole blocks of one side (K or V), bit-exact with the
// reference block mean. x: rotated bf16 [G, rows, 128] with group stride gstride (elements); nb blocks of 16 rows per
// group. One warp per (group, block), 4 channels per lane:
//   mu = pairwise fp32 sum over the 16 rows, * (1/16)
//   mus = bf16(amax|mu| * fp32(1/7)) (a CPU-scalar '/ 7' is a reciprocal multiply);
//   q = mu / max(fp32(mus), 1e-30); u = clamp(rint(q) + 8, 0, 15); mu_hat = mus * (u - 8)
__global__ void block_mean_residual_kernel(const __nv_bfloat16* __restrict__ x, long gstride, int nb, int G,
                                           float* __restrict__ base, uint8_t* __restrict__ u_out,
                                           __nv_bfloat16* __restrict__ mus_out) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= G * nb) return;
    const int g = warp / nb, blk = warp % nb;
    const __nv_bfloat16* xb = x + g * gstride + static_cast<long>(blk) * 16 * T + lane * 4;
    float v[16][4];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const uint2 raw = *reinterpret_cast<const uint2*>(xb + r * T);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        v[r][0] = __low2float(lo); v[r][1] = __high2float(lo); v[r][2] = __low2float(hi); v[r][3] = __high2float(hi);
    }
    float mu[4], amax = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float l1[8], l2[4], l3[2];
#pragma unroll
        for (int i = 0; i < 8; ++i) l1[i] = __fadd_rn(v[2 * i][c], v[2 * i + 1][c]);
#pragma unroll
        for (int i = 0; i < 4; ++i) l2[i] = __fadd_rn(l1[2 * i], l1[2 * i + 1]);
        l3[0] = __fadd_rn(l2[0], l2[1]); l3[1] = __fadd_rn(l2[2], l2[3]);
        mu[c] = __fmul_rn(__fadd_rn(l3[0], l3[1]), 0.0625f);
        amax = fmaxf(amax, fabsf(mu[c]));
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(ROW_MASK, amax, o));
    // torch's '/ 7' with a CPU-scalar divisor is a reciprocal multiply: amax * fp32(1/7) (BinaryDivTrueKernel)
    const __nv_bfloat16 mus = row_bf16(__fmul_rn(amax, 1.0f / 7.0f));
    const float musf = __bfloat162float(mus);
    const float den = fmaxf(musf, 1e-30f);
    float mh[4];
    uint32_t upk = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float q = rintf(__fdiv_rn(mu[c], den)) + 8.0f;
        q = fminf(fmaxf(q, 0.0f), 15.0f);
        const uint32_t uu = static_cast<uint32_t>(q);
        upk |= uu << (8 * c);
        mh[c] = __fmul_rn(musf, static_cast<float>(uu) - 8.0f);
    }
    reinterpret_cast<uint32_t*>(u_out + static_cast<long>(warp) * T)[lane] = upk;
    if (lane == 0) mus_out[warp] = mus;
    float* ob = base + (static_cast<long>(g) * nb * 16 + static_cast<long>(blk) * 16) * T + lane * 4;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        float4 o;
        o.x = __fsub_rn(v[r][0], mh[0]); o.y = __fsub_rn(v[r][1], mh[1]);
        o.z = __fsub_rn(v[r][2], mh[2]); o.w = __fsub_rn(v[r][3], mh[3]);
        *reinterpret_cast<float4*>(ob + r * T) = o;
    }
}

// x: bf16 tensor whose group g, row r, channel c element is at data + g*gstride + r*128 + c (e.g. kr[:, 128:128+S])
void block_mean_residual(torch::Tensor x, int64_t gstride, int64_t nb, torch::Tensor base, torch::Tensor u, torch::Tensor mus) {
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.stride(-1) == 1 && x.size(-1) == T, "x bf16 [..,128]");
    TORCH_CHECK(base.dtype() == torch::kFloat && base.is_contiguous() && u.dtype() == torch::kUInt8 && u.is_contiguous() &&
                mus.dtype() == torch::kBFloat16 && mus.is_contiguous(), "outputs");
    const int G = static_cast<int>(x.size(0));
    const int warps = G * static_cast<int>(nb);
    if (!warps) return;
    const int threads = 256, blocks = (warps * 32 + threads - 1) / threads;
    block_mean_residual_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), gstride, static_cast<int>(nb), G,
        base.data_ptr<float>(), u.data_ptr<uint8_t>(), reinterpret_cast<__nv_bfloat16*>(mus.data_ptr<at::BFloat16>()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("codebook_words", &codebook_words, "per-lane packed codebook pairs");
    m.def("viterbi_encode", &viterbi_encode, "SealKV CPTC-4 Viterbi encoder (fp16 rows); ctx 64 = bit-exact",
          py::arg("W"), py::arg("cb"), py::arg("cbw"), py::arg("warps"), py::arg("bps"), py::arg("ctx") = 64);
    m.def("seal_encode_into", &seal_encode_into, "fused normalise + Viterbi + pack + store (fp32 residual)");
    m.def("seal_encode_kv", &seal_encode_kv, "K and V of one layer in one launch");
    m.def("block_mean_residual", &block_mean_residual, "exact int4_block_mean + residual (fp32) for whole blocks");
}
