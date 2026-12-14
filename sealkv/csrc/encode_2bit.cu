// SealKV 2-bit prefill encoder for the CPTC trellis (L=10, K=2, T=128: 256 states x 4 predecessors, the same
// 1024-entry codebook as K=4). The two-pass search (ctx 64) is bit-exact with the reference Viterbi search. The
// encoder also fuses the residual normalisation (sf = 2/std, xn = fp16(x * sf), scale = bf16(std/2)) and the K2
// (natural) or V2 (permuted) code packing, and writes straight into the store rows.
//   cost of state s = fma_rn_f16(d, d, a[pred]), d = sub_rn_f16(W, cb[s]); the minimum is over the 4 predecessors,
//   lowest predecessor on ties. Forward pass 1 (perm1, a = 0) gives the argmin (lowest index); a half backtrace
//   gives the middle state; forward pass 2 (perm2, a = inf except the middle state) is traced back from there.
//   symbol = state & 3.
// Forward steps store 2-bit decisions (64 B per step) rather than 256 fp16 metrics (512 B), so each backtrace step
// is one shared-memory lookup.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

#include "encoder_intrinsics.h"

constexpr int T = 128, SR = 256, ENT = SR * 2, DECB = 64;
constexpr int WARP_SMEM = 2 * ENT + T * DECB + T * 2 + T;    // 2 metric buffers + decisions + W row + states: 9600 B
// metric layout: state s at half index L(s) = 4 * (s & 63) + (s >> 6).
// lane (m0 = lane & 15, g = lane >> 4) owns states s(i, j) = 4 m0 + i + 64 j, i in {2g, 2g+1}, j = 0..3:
//   predecessors 64p + m0 + 16j sit at L = 4 m0 + 64 j + p (4 contiguous halves per j),
//   its new metrics s(i, j) go to L = 4 (4 m0 + i) + j (4 contiguous halves per i).

__device__ __forceinline__ __half2 u2h(uint32_t v) { __half2 r; *reinterpret_cast<uint32_t*>(&r) = v; return r; }
__device__ __forceinline__ uint32_t h2u(__half2 v) { return *reinterpret_cast<uint32_t*>(&v); }

template <bool DEC = true>
__device__ __forceinline__ void fstep2(const unsigned char* __restrict__ Ain, unsigned char* __restrict__ Aout,
                                       unsigned char* __restrict__ Dout, __half w, const uint32_t (&cbw)[16], int m0,
                                       int g, int lane) {
    uint2 av[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) av[j] = *reinterpret_cast<const uint2*>(Ain + 8 * m0 + 128 * j);
    const __half2 W2 = __half2half2(w);
    uint32_t mlo = 0, mhi = 0, mlo2 = 0, mhi2 = 0, dec = 0;
    __half2 mj[4];
    uint32_t ij[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __half2 c[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __half2 d = __hsub2(W2, u2h(cbw[4 * j + p]));
            const uint32_t ap = (p < 2) ? av[j].x : av[j].y;
            const __half2 a = (p & 1) ? __high2half2(u2h(ap)) : __low2half2(u2h(ap));
            c[p] = __hfma2(d, d, a);
        }
        const __half2 m01 = row_min2(c[0], c[1]), m23 = row_min2(c[2], c[3]);
        const uint32_t i01 = row_lt_mask(c[1], c[0]) & 0x00010001u;
        const uint32_t i23 = (row_lt_mask(c[3], c[2]) & 0x00010001u) | 0x00020002u;
        const uint32_t lt = row_lt_mask(m23, m01);
        mj[j] = row_min2(m01, m23);
        ij[j] = (lt & i23) | (~lt & i01);
    }
    // new metrics: state i = 2g (low halves) -> 4 halves j = 0..3 at L = 4 (4 m0 + 2g) + j; i = 2g+1 (high halves) next
    mlo = __byte_perm(h2u(mj[0]), h2u(mj[1]), 0x5410); mlo2 = __byte_perm(h2u(mj[2]), h2u(mj[3]), 0x5410);
    mhi = __byte_perm(h2u(mj[0]), h2u(mj[1]), 0x7632); mhi2 = __byte_perm(h2u(mj[2]), h2u(mj[3]), 0x7632);
    uint4 o; o.x = mlo; o.y = mlo2; o.z = mhi; o.w = mhi2;           // L(4m0+2g)..+3, then L(4m0+2g+1)..+3: contiguous
    *reinterpret_cast<uint4*>(Aout + 8 * (4 * m0 + 2 * g)) = o;
    // decisions: bit 2 * ((i & 1) * 4 + j)
    if constexpr (DEC) {
        const uint32_t t = ij[0] | (ij[1] << 2) | (ij[2] << 4) | (ij[3] << 6);
        dec = (t & 0xFFu) | ((t >> 8) & 0xFF00u);
        *reinterpret_cast<uint16_t*>(Dout + 2 * lane) = static_cast<uint16_t>(dec);
    }
}

// state s -> predecessor state via the decisions of its step (warp-uniform)
__device__ __forceinline__ int back2(const unsigned char* __restrict__ Dt, int s) {
    const int i = s & 3, owner = ((s >> 2) & 15) + 16 * (i >> 1);
    const int bit = 2 * ((i & 1) * 4 + (s >> 6));
    const int p = (static_cast<int>(*reinterpret_cast<const uint16_t*>(Dt + 2 * owner)) >> bit) & 3;
    return 64 * p + (s >> 2);
}

__device__ __forceinline__ int Lpos(int s) { return 4 * (s & 63) + (s >> 6); }

template <int WARPS, bool F32, bool KNAT>
__global__ void __launch_bounds__(32 * WARPS)
viterbi2_kernel(const __half* __restrict__ W, const float* __restrict__ X, const float* __restrict__ STD,
                const uint32_t* __restrict__ cbw_tab, const int* __restrict__ vperm, int32_t* __restrict__ codes_out,
                __nv_bfloat16* __restrict__ scale_out, int R, int rin, int rout) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned char* A0 = smem + warp * WARP_SMEM;
    unsigned char* A1 = A0 + ENT;
    unsigned char* DEC = A0 + 2 * ENT;
    __half* Wr = reinterpret_cast<__half*>(DEC + T * DECB);
    unsigned char* S1 = DEC + T * DECB + T * 2;
    const int m0 = lane & 15, g = lane >> 4;
    uint32_t cbw[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) cbw[q] = __ldg(cbw_tab + lane * 16 + q);
    int vp[4] = {0, 0, 0, 0};
    if (!KNAT && lane < 8) {
#pragma unroll
        for (int b = 0; b < 4; ++b) vp[b] = vperm[4 * lane + b];
    }
    const __half hinf = __ushort_as_half(0x7C00), hzero = __ushort_as_half(0);
    for (int row = blockIdx.x * WARPS + warp; row < R; row += gridDim.x * WARPS) {
        if constexpr (F32) {
            const float sd = STD[row];
            const float sf = 2.0f / sd;
            const float4 v = reinterpret_cast<const float4*>(X + static_cast<size_t>(row) * T)[lane];
            __half2 lo = __halves2half2(row_scale_half(v.x, sf), row_scale_half(v.y, sf));
            __half2 hi = __halves2half2(row_scale_half(v.z, sf), row_scale_half(v.w, sf));
            uint2 pk; pk.x = h2u(lo); pk.y = h2u(hi);
            reinterpret_cast<uint2*>(Wr)[lane] = pk;
            if (lane == 0) scale_out[static_cast<size_t>(row / rin) * rout + (row % rin)] = row_bf16(sd / 2.0f);
        } else {
            reinterpret_cast<uint2*>(Wr)[lane] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(row) * T)[lane];
        }
        reinterpret_cast<uint4*>(A0)[lane] = make_uint4(0u, 0u, 0u, 0u);      // a = 0 (512 B = 32 lanes x 16 B)
        __syncwarp();
        // forward1: t = 0..63 column 63 - t (no decisions kept), t = 64..127 column 191 - t (decisions at t - 64)
#pragma unroll 1
        for (int t = 0; t < 64; t += 2) {
            fstep2(A0, A1, DEC, Wr[63 - t], cbw, m0, g, lane); __syncwarp();
            fstep2(A1, A0, DEC, Wr[62 - t], cbw, m0, g, lane); __syncwarp();
        }
#pragma unroll 1
        for (int t = 64; t < 128; t += 2) {
            fstep2(A0, A1, DEC + (t - 64) * DECB, Wr[191 - t], cbw, m0, g, lane); __syncwarp();
            fstep2(A1, A0, DEC + (t - 63) * DECB, Wr[190 - t], cbw, m0, g, lane); __syncwarp();
        }
        // terminal argmin over the 256 states (lowest index on ties): lane's 8 states
        uint32_t best = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int s = 4 * m0 + 2 * g + ii + 64 * j;
                const uint32_t k = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(A0 + 2 * Lpos(s))) << 16) | s;
                best = min(best, k);
            }
        int state = static_cast<int>(__reduce_min_sync(ROW_MASK, best) & 0xFFFFu);
        for (int t = 127; t >= 64; --t) state = back2(DEC + (t - 64) * DECB, state);
        const int mid = state;
        __syncwarp();
        // forward2 from a = inf except mid; t = 0..127 column 127 - t, decisions at t
        {
            uint4 o;
            uint32_t* ow = &o.x;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int l0 = 8 * lane + 2 * q, l1 = l0 + 1;               // half positions of this lane's 16 bytes
                const int s0 = 64 * (l0 & 3) + (l0 >> 2), s1 = 64 * (l1 & 3) + (l1 >> 2);   // L^-1
                ow[q] = h2u(__halves2half2(s0 == mid ? hzero : hinf, s1 == mid ? hzero : hinf));
            }
            reinterpret_cast<uint4*>(A0)[lane] = o;
        }
        __syncwarp();
#pragma unroll 1
        for (int t = 0; t < 128; t += 2) {
            fstep2(A0, A1, DEC + t * DECB, Wr[127 - t], cbw, m0, g, lane); __syncwarp();
            fstep2(A1, A0, DEC + (t + 1) * DECB, Wr[126 - t], cbw, m0, g, lane); __syncwarp();
        }
        // full backtrace from mid: S1[t] = state after step t (its low 2 bits = symbol of column 127 - t)
        state = mid;
        for (int t = 127; t >= 0; --t) {
            if (lane == 0) S1[t] = static_cast<unsigned char>(state);
            state = back2(DEC + t * DECB, state);
        }
        __syncwarp();
        // pack: symbol of column d = S1[127 - d] & 3
        int32_t* dst = codes_out + (static_cast<size_t>(row / rin) * rout + (row % rin)) * 8;
        if (lane < 8) {
            uint32_t word = 0u;
            if constexpr (KNAT) {                 // K2: symbol d -> word d / 16, bits 2 (d % 16)
#pragma unroll
                for (int q = 0; q < 16; ++q) word |= (static_cast<uint32_t>(S1[127 - (16 * lane + q)]) & 3u) << (2 * q);
            } else {                              // V2: storage byte p = logical byte vperm[p] = sym[4c..4c+3]
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int c = vp[b];
                    uint32_t lb = 0u;
#pragma unroll
                    for (int q = 0; q < 4; ++q) lb |= (static_cast<uint32_t>(S1[127 - (4 * c + q)]) & 3u) << (2 * q);
                    word |= lb << (8 * b);
                }
            }
            dst[lane] = static_cast<int32_t>(word);
        }
        __syncwarp();
    }
}


// pack one row's 2-bit symbols (sym of column d = S1[kof(d)] & 3) into dst[0..7]
template <bool KNAT, int E>
__device__ __forceinline__ void pack2(const unsigned char* S1, int32_t* dst, int lane, const int (&vp)[4]) {
    auto kof = [](int d) { return (E == 0) ? 127 - d : ((d <= 127 - E) ? 127 - E - d : 255 - E - d); };
    if (lane < 8) {
        uint32_t word = 0u;
        if constexpr (KNAT) {
#pragma unroll
            for (int q = 0; q < 16; ++q) word |= (static_cast<uint32_t>(S1[kof(16 * lane + q)]) & 3u) << (2 * q);
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int c = vp[b];
                uint32_t lb = 0u;
#pragma unroll
                for (int q = 0; q < 4; ++q) lb |= (static_cast<uint32_t>(S1[kof(4 * c + q)]) & 3u) << (2 * q);
                word |= lb << (8 * b);
            }
        }
        dst[lane] = static_cast<int32_t>(word);
    }
}

// One-pass tail-biting encoder (circular Viterbi with E warm-up columns). It is not bit-exact with the two-pass
// search above; the trellis, codebook, numerics and code layout are the same. E warm-up steps run from a = 0, then
// a 128-step window whose columns wrap at column 127 - E. A backtrace from the best end state gives a start state;
// a second backtrace from it must close on itself (tail-biting). If it does not, one constrained window pass runs.
template <int E>
__device__ __forceinline__ void window2(unsigned char* A0, unsigned char* A1, unsigned char* DEC, const __half* Wr,
                                        const uint32_t (&cbw)[16], int m0, int g, int lane) {
#pragma unroll 1
    for (int k = 0; k < 128; k += 2) {
        const int c0 = (k <= 127 - E) ? 127 - E - k : 255 - E - k;
        const int c1 = (k + 1 <= 127 - E) ? 126 - E - k : 254 - E - k;
        fstep2<true>(A0, A1, DEC + k * DECB, Wr[c0], cbw, m0, g, lane); __syncwarp();
        fstep2<true>(A1, A0, DEC + (k + 1) * DECB, Wr[c1], cbw, m0, g, lane); __syncwarp();
    }
}

template <int WARPS, bool F32, bool KNAT, int E>
__global__ void __launch_bounds__(32 * WARPS)
cva2_kernel(const __half* __restrict__ W, const float* __restrict__ X, const float* __restrict__ STD,
            const uint32_t* __restrict__ cbw_tab, const int* __restrict__ vperm, int32_t* __restrict__ codes_out,
            __nv_bfloat16* __restrict__ scale_out, int R, int rin, int rout) {
    static_assert(E % 2 == 0 && E >= 2 && E <= 126, "warm-up length");
    extern __shared__ __align__(16) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned char* A0 = smem + warp * WARP_SMEM;
    unsigned char* A1 = A0 + ENT;
    unsigned char* DEC = A0 + 2 * ENT;
    __half* Wr = reinterpret_cast<__half*>(DEC + T * DECB);
    unsigned char* S1 = DEC + T * DECB + T * 2;
    const int m0 = lane & 15, g = lane >> 4;
    uint32_t cbw[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) cbw[q] = __ldg(cbw_tab + lane * 16 + q);
    int vp[4] = {0, 0, 0, 0};
    if (!KNAT && lane < 8) {
#pragma unroll
        for (int b = 0; b < 4; ++b) vp[b] = vperm[4 * lane + b];
    }
    const __half hinf = __ushort_as_half(0x7C00), hzero = __ushort_as_half(0);
    for (int row = blockIdx.x * WARPS + warp; row < R; row += gridDim.x * WARPS) {
        if constexpr (F32) {
            const float sd = STD[row];
            const float sf = 2.0f / sd;
            const float4 v = reinterpret_cast<const float4*>(X + static_cast<size_t>(row) * T)[lane];
            __half2 lo = __halves2half2(row_scale_half(v.x, sf), row_scale_half(v.y, sf));
            __half2 hi = __halves2half2(row_scale_half(v.z, sf), row_scale_half(v.w, sf));
            uint2 pk; pk.x = h2u(lo); pk.y = h2u(hi);
            reinterpret_cast<uint2*>(Wr)[lane] = pk;
            if (lane == 0) scale_out[static_cast<size_t>(row / rin) * rout + (row % rin)] = row_bf16(sd / 2.0f);
        } else {
            reinterpret_cast<uint2*>(Wr)[lane] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(row) * T)[lane];
        }
        reinterpret_cast<uint4*>(A0)[lane] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();
#pragma unroll 1
        for (int t = 0; t < E; t += 2) {
            fstep2<false>(A0, A1, DEC, Wr[127 - t], cbw, m0, g, lane); __syncwarp();
            fstep2<false>(A1, A0, DEC, Wr[126 - t], cbw, m0, g, lane); __syncwarp();
        }
        window2<E>(A0, A1, DEC, Wr, cbw, m0, g, lane);
        uint32_t best = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int s = 4 * m0 + 2 * g + ii + 64 * j;
                const uint32_t kk = (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(A0 + 2 * Lpos(s))) << 16) | s;
                best = min(best, kk);
            }
        int state = static_cast<int>(__reduce_min_sync(ROW_MASK, best) & 0xFFFFu);
        for (int k = 127; k >= 0; --k) state = back2(DEC + k * DECB, state);            // BT1 -> s0
        int cur = state;
        bool ok = false;
#pragma unroll 1
        for (int it = 0; it < 2 && !ok; ++it) {                                          // BT2, BT3
            state = cur;
            for (int k = 127; k >= 0; --k) {
                if (lane == 0) S1[k] = static_cast<unsigned char>(state);
                state = back2(DEC + k * DECB, state);
            }
            ok = (state == cur);
            cur = state;
        }
        if (!ok) {                                                                       // constrained fallback from cur
            const int mst = cur;
            __syncwarp();
            uint4 o;
            uint32_t* ow = &o.x;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int l0 = 8 * lane + 2 * q, l1 = l0 + 1;
                const int s0 = 64 * (l0 & 3) + (l0 >> 2), s1 = 64 * (l1 & 3) + (l1 >> 2);
                ow[q] = h2u(__halves2half2(s0 == mst ? hzero : hinf, s1 == mst ? hzero : hinf));
            }
            reinterpret_cast<uint4*>(A0)[lane] = o;
            __syncwarp();
            window2<E>(A0, A1, DEC, Wr, cbw, m0, g, lane);
            state = mst;
            for (int k = 127; k >= 0; --k) {
                if (lane == 0) S1[k] = static_cast<unsigned char>(state);
                state = back2(DEC + k * DECB, state);
            }
        }
        __syncwarp();
        pack2<KNAT, E>(S1, codes_out + (static_cast<size_t>(row / rin) * rout + (row % rin)) * 8, lane, vp);
        __syncwarp();
    }
}

}  // namespace

// per-lane codebook pairs: tab[lane * 16 + 4j + p] = cb[256p + 4m0 + 2g + 64j] | cb[256p + 4m0 + 2g + 1 + 64j] << 16
torch::Tensor codebook_words2(torch::Tensor cb) {
    auto cpu = cb.to(torch::kCPU).contiguous();
    auto tab = torch::empty({32 * 16}, torch::dtype(torch::kInt32));
    const uint16_t* c = reinterpret_cast<const uint16_t*>(cpu.data_ptr<at::Half>());
    int32_t* o = tab.data_ptr<int32_t>();
    for (int lane = 0; lane < 32; ++lane) {
        const int m0 = lane & 15, g = lane >> 4;
        for (int j = 0; j < 4; ++j)
            for (int p = 0; p < 4; ++p) {
                const int s = 256 * p + 4 * m0 + 2 * g + 64 * j;
                o[lane * 16 + 4 * j + p] = static_cast<int32_t>(static_cast<uint32_t>(c[s]) | (static_cast<uint32_t>(c[s + 1]) << 16));
            }
    }
    return tab.to(cb.device());
}

template <bool F32, bool KNAT>
static void launch2(const __half* W, const float* X, const float* STD, const uint32_t* cbw, const int* vperm, int32_t* codes,
                    __nv_bfloat16* sc, int R, int rin, int rout, int dev, int bps, int ctx) {
    int nsm = 0;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    constexpr int NW = 4;
    const int smem = NW * WARP_SMEM;
    auto go = [&](auto kern) {
#if !defined(__HIP_PLATFORM_AMD__)
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#endif
        const int grid = std::min<int>((R + NW - 1) / NW, nsm * bps);
        kern<<<grid, 32 * NW, smem, c10::cuda::getCurrentCUDAStream()>>>(W, X, STD, cbw, vperm, codes, sc, R, rin, rout);
    };
    // ctx 64: the two-pass search (bit-exact); ctx < 0: the one-pass encoder with E = -ctx warm-up columns
    TORCH_CHECK(ctx == 64 || ctx == -32 || ctx == -48 || ctx == -64 || ctx == -96,
                "2-bit encoder variant: 64 (exact) or one-pass E = -ctx in {32, 48, 64, 96}");
    if (ctx == 64) go(viterbi2_kernel<NW, F32, KNAT>);
    else if (ctx == -32) go(cva2_kernel<NW, F32, KNAT, 32>);
    else if (ctx == -48) go(cva2_kernel<NW, F32, KNAT, 48>);
    else if (ctx == -64) go(cva2_kernel<NW, F32, KNAT, 64>);
    else go(cva2_kernel<NW, F32, KNAT, 96>);
}

// fp16 rows -> 2-bit codes [R, 8] int32 (layout: 0 = K2 natural, 1 = V2 permuted with vperm)
torch::Tensor viterbi2_encode(torch::Tensor W, torch::Tensor cbw, torch::Tensor vperm, int64_t layout, int64_t bps, int64_t ctx) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kHalf && W.is_contiguous() && W.size(-1) == T, "W [R,128] fp16");
    const int R = static_cast<int>(W.numel() / T);
    auto codes = torch::empty({R, 8}, W.options().dtype(torch::kInt32));
    const auto* w = reinterpret_cast<const __half*>(W.data_ptr<at::Half>());
    const auto* cw = reinterpret_cast<const uint32_t*>(cbw.data_ptr<int32_t>());
    if (R) {
        if (layout == 0) launch2<false, true>(w, nullptr, nullptr, cw, nullptr, codes.data_ptr<int32_t>(), nullptr, R, R, R, W.get_device(), static_cast<int>(bps), static_cast<int>(ctx));
        else launch2<false, false>(w, nullptr, nullptr, cw, vperm.data_ptr<int>(), codes.data_ptr<int32_t>(), nullptr, R, R, R, W.get_device(), static_cast<int>(bps), static_cast<int>(ctx));
    }
    return codes;
}

// fused: residual X [G*rin,128] fp32 + std [G*rin] -> codes into codes_out rows (g*rout + r) [.,8], bf16(std/2) scales
void seal2_encode_into(torch::Tensor X, torch::Tensor STD, torch::Tensor cbw, torch::Tensor vperm, torch::Tensor codes_out,
                       torch::Tensor scale_out, int64_t rin, int64_t rout, int64_t layout, int64_t bps, int64_t ctx) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat && X.is_contiguous() && X.size(-1) == T, "X [R,128] fp32");
    TORCH_CHECK(STD.dtype() == torch::kFloat && STD.is_contiguous() && STD.numel() == X.numel() / T, "std");
    TORCH_CHECK(codes_out.dtype() == torch::kInt32 && codes_out.is_contiguous() && scale_out.dtype() == torch::kBFloat16 &&
                scale_out.is_contiguous(), "outputs");
    const int R = static_cast<int>(X.numel() / T);
    TORCH_CHECK(R % rin == 0 && codes_out.numel() >= (R / rin) * rout * 8 && scale_out.numel() >= (R / rin) * rout, "row map");
    const auto* cw = reinterpret_cast<const uint32_t*>(cbw.data_ptr<int32_t>());
    auto* sc = reinterpret_cast<__nv_bfloat16*>(scale_out.data_ptr<at::BFloat16>());
    if (R) {
        if (layout == 0) launch2<true, true>(nullptr, X.data_ptr<float>(), STD.data_ptr<float>(), cw, nullptr, codes_out.data_ptr<int32_t>(), sc, R, static_cast<int>(rin), static_cast<int>(rout), X.get_device(), static_cast<int>(bps), static_cast<int>(ctx));
        else launch2<true, false>(nullptr, X.data_ptr<float>(), STD.data_ptr<float>(), cw, vperm.data_ptr<int>(), codes_out.data_ptr<int32_t>(), sc, R, static_cast<int>(rin), static_cast<int>(rout), X.get_device(), static_cast<int>(bps), static_cast<int>(ctx));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("codebook_words2", &codebook_words2, "per-lane packed codebook pairs for the 2-bit encoder");
    m.def("viterbi2_encode", &viterbi2_encode, "SealKV CPTC-2 Viterbi encoder (fp16 rows); ctx 64 = bit-exact",
          py::arg("W"), py::arg("cbw"), py::arg("vperm"), py::arg("layout"), py::arg("bps"), py::arg("ctx") = 64);
    m.def("seal2_encode_into", &seal2_encode_into, "fused normalise + 2-bit Viterbi + K2/V2 pack + store (fp32 residual)",
          py::arg("X"), py::arg("STD"), py::arg("cbw"), py::arg("vperm"), py::arg("codes_out"), py::arg("scale_out"),
          py::arg("rin"), py::arg("rout"), py::arg("layout"), py::arg("bps"), py::arg("ctx") = 64);
}
