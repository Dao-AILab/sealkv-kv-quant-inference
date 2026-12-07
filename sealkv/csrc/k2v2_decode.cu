#include <cstdlib>
#include <algorithm>
// SealKV fused decode-attention kernel (K2V2 width): both K and V are coded at two bits per value instead of four.
// The INT4 block-mean mma terms, the online softmax, the balanced schedule, the dense head and tail segments and the
// epilogue are the same as in the K4V4 kernel (k4v4_decode.cu in this directory).
//
// What changes, and why it is nearly free:
//   * A K or V token is 128 symbols x 2 bits = 8 int32 words (32 B) instead of 16 (64 B), so
//     the sealed middle costs far less per token per head than bf16, and the stage slot shrinks
//     from 4224 to 2176 B, which buys pipeline depth in the shared-memory budget.
//   * With K=2 the 10-bit trellis state of dim d is the CONTIGUOUS bit window [2d, 2d+10) of
//     the token's 256-bit symbol stream -- the same sliding-window rule the 4-bit path uses, at
//     a 2-bit step.
//   * K's codec (sealkv/codec3.py) keeps the NATURAL dim order: a token is 8 int32 words and
//     symbol d sits in word d/16 at bits 2*(d%16), so the QK path reads a lane's 32 head dims
//     as the two consecutive words already adjacent in that layout -- no storage permutation is
//     needed for K, unlike V.
//   * V's codec (sealkv/codec2.py) stores the 32 logical bytes of a token permuted (a logical
//     byte = 4 dims; storage halfword h holds logical bytes (h&7)+16*(h>>3) and that +8) so
//     that ONE ldmatrix.x4.trans per 16-token block delivers every lane exactly the bytes its
//     mma A-fragments need. K and V now have the same word count (NWORD == VWORD == 8), so the
//     two lane maps line up and share the same lookup and staging code.
//
// The codebook lookup, the segmentation and the rest of the mechanism are as in the K4V4 kernel: the replicated
// table, the three-instruction lookup, and dense/quantized segments with S % 32 == 0 and S >= 416.

#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cfloat>
#include <cstdint>

namespace {

constexpr int HDIM = 128;
// the K role is coded at 2 bits/value on the same L=10 trellis, so a token is
// 8 int32 words and symbol d sits in word d/16 at bits 2*(d%16) -- the NATURAL dim order
// (sealkv/codec3.py), exactly the 2-bit analogue of the 4-bit contract. No storage
// permutation: the QK path reads a lane's 32 head dims 32*wsel..32*wsel+31 as the two
// CONSECUTIVE words 2*wsel and 2*wsel+1, which the natural layout already places together.
constexpr int NWORD = HDIM * 2 / 32;   // 8 int32 K codes per token (2 bits/value)
// 128 dims x 2 bits = 8 int32 V words per token. A logical byte is 4 dims. Storage halfword h holds logical bytes
// (h&7)+16*(h>>3) and that +8.
constexpr int VWORD = HDIM * 2 / 32;  // 8
constexpr int NLUT = 1024;
constexpr int LUT_U32 = NLUT * 32;        // replicated table, in u32
constexpr int LUT_BYTES = LUT_U32 * 4;    // 131072
constexpr int SMEM_CAP = 232448;          // usable dynamic shared per SM
constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG_INF = -__builtin_huge_valf();

// ---------------------------------------------------------------- ptx helpers

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// OFF rides both address operands as a PTX immediate. The staging loop walks a
// fixed byte stride on the shared and the global side alike, so handing the
// stride to the addressing mode is the difference between one base register and
// a fresh LEA/IADD pair per step.
template <int OFF>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src,
                                           bool pred) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %2, 0;\n"
      "  @p cp.async.cg.shared.global [%0+%3], [%1+%3], 16, 16;\n"
      "  @!p cp.async.cg.shared.global [%0+%3], [%1+%3], 16, 0; }\n" ::"r"(dst),
      "l"(src), "r"((int)pred), "n"(OFF));
}

// The predicated form above costs two LDGSTS -- ptxas emits the zero-fill arm as
// a second instruction, not as a predicate on the first -- plus the setp. Whole
// blocks that lie strictly inside the KV range need none of that.
template <int OFF>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%2], 16;\n" ::"r"(dst),
               "l"(src), "n"(OFF));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// mean-record reads. The records are read-only for the kernel's life
// and every lane of a quad reads within one 144 B record, so .nc is right.
__device__ __forceinline__ void ldg128(const uint32_t *p, uint32_t (&r)[4]) {
  asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "l"(p));
}
__device__ __forceinline__ void ldg64(const uint32_t *p, uint32_t &r0,
                                      uint32_t &r1) {
  asm volatile("ld.global.nc.v2.b32 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "l"(p));
}
__device__ __forceinline__ uint32_t ldg32(const uint32_t *p) {
  uint32_t r;
  asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}
// one 128 B line into L2, per lane (CCTL.E.PF2); no register lands,
// nothing to wait on. The bulk form (cp.async.bulk.prefetch.L2) takes uniform
// operands, and since nothing here is provably warp-uniform to ptxas it wraps
// every issue in an R2UR loop of ~10 instructions; ten lanes issuing one line
// each cost one predicated instruction and cover the same 8-record batch.
__device__ __forceinline__ void prefetch_l2(const uint32_t *p) {
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}
// The 8-record K-mean batch starting at record `rec`: 1152 B, at most ten
// lines. Addresses are clamped to the head's last record so no lane presents
// an address past the tensor.
__device__ __forceinline__ void prefetch_batch(const uint32_t *mean_g, int rec,
                                               int nrec, int lane) {
  const int off = min(rec * 36 + lane * 32, nrec * 36 - 1);
  if (lane < 10) prefetch_l2(mean_g + off);
}

template <int OFF>
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t addr, uint32_t &r0,
                                                  uint32_t &r1, uint32_t &r2,
                                                  uint32_t &r3) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr), "n"(OFF));
}

// `i` is the induction variable of a fully unrolled loop, so it is a literal in every copy and exactly one arm
// survives. The K path reads two consecutive words per lane.
template <int OFF>
__device__ __forceinline__ void lds64(uint32_t addr, uint32_t &r0, uint32_t &r1) {
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2+%3];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr), "n"(OFF));
}

template <int STRIDE, int BIAS, int I, int N>
__device__ __forceinline__ void lds64_at(uint32_t base, int i, uint32_t &r0,
                                         uint32_t &r1) {
  if constexpr (I < N) {
    if (i == I) lds64<STRIDE * I + BIAS>(base, r0, r1);
    else lds64_at<STRIDE, BIAS, I + 1, N>(base, i, r0, r1);
  }
}

template <int STRIDE, int BIAS, int I, int N>
__device__ __forceinline__ void ldmatrix_at(uint32_t base, int i,
                                            uint32_t (&r)[4]) {
  if constexpr (I < N) {
    if (i == I)
      ldmatrix_x4_trans<STRIDE * I + BIAS>(base, r[0], r[1], r[2], r[3]);
    else
      ldmatrix_at<STRIDE, BIAS, I + 1, N>(base, i, r);
  }
}

// QK reads only d[0] and d[1] (a1/a3 are zero), so eight of the sixteen M rows are dead. Occupancy is pinned by
// __launch_bounds__, so registers below that cap give no benefit.
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], uint32_t a0,
                                             uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint32_t b0,
                                             uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Same mma with the A fragment's odd slots left unallocated. Their rows (8..15) are discarded, and mma rows do not
// mix, so their contents cannot reach a live output. An uninitialized PTX register avoids the per-iteration zero
// re-materialization that passing 0u costs.
__device__ __forceinline__ void mma_m16n8k16_a02(float (&d)[4], uint32_t a0,
                                                 uint32_t a2, uint32_t b0,
                                                 uint32_t b1) {
  asm volatile(
      "{ .reg .b32 zz1, zz3;\n"
      "  mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,zz1,%5,zz3}, {%6,%7}, {%0,%1,%2,%3};\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a2), "r"(b0), "r"(b1));
}

// the PV-mean update is a rank-NB (<= 2) product, so its k dimension is
// 8 wide: m16n8k8 takes a 2-register A fragment (rows g / g+8, k = 2wsel, +1) and a
// 1-register B. That is exactly the live set -- no zero registers have to be
// copied into an aligned quad the way a k16 tile would demand.
__device__ __forceinline__ void mma_m16n8k8(float (&d)[4], uint32_t a0,
                                            uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
}
// (x & m) | o in one LOP3 -- m and o are per-lane registers, which is how
// lanes that own no mean k-slot produce constant fragments with no branch.
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t x, uint32_t m,
                                                uint32_t o) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(x), "r"(m), "r"(o));
  return r;
}
__device__ __forceinline__ float bf16lo_f32(uint32_t w) {
  return __uint_as_float(w << 16);
}
__device__ __forceinline__ float bf16hi_f32(uint32_t w) {
  return __uint_as_float(w & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 w2 = __float22bfloat162_rn(make_float2(lo, hi));
  return *reinterpret_cast<const uint32_t *>(&w2);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t out;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
  return out;
}

__device__ __forceinline__ float ex2(float x) {
  float r;
  // .ftz: without it ptxas wraps every MUFU.EX2 in FSETP + two predicated
  // FMULs to handle arguments below -126 (9 exps per stage, 27 instructions).
  // Every argument here is <= 0 and a result under 2^-126 is a p (or alpha)
  // that bf16 rounding of the output cannot see, so flushing it is free.
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float lg2(float x) {
  float r;
  asm("lg2.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float rsum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// --------------------------------------------------------- balanced schedule
//
// The BLOCK_N-token stages of every (b, h) are laid end to end, b-major then h. Each warp of the grid takes a
// contiguous run of that line, counted in cost units (see cost_of). A run may cross (b, h) boundaries; the warp then
// runs one softmax per segment, each with its own prologue and epilogue.
// A segment that is a whole (b, h) writes O directly. A partial segment is held by consecutive warps, and a warp has
// at most two partial segments (its first and its last). Piece storage is two slots per warp: Op[2w + slot][R][HDIM]
// and Lse[2w + slot][R]. The warp holding the last piece publishes {w0, np, slot-of-w0} to PTab[(b, h)], and
// sealkv_reduce_kernel merges from there. np == 1 means the output is already in O.
constexpr int HEAD_TOK = 128;  // dense sink tokens (see the kernel's note)
constexpr int TAIL_TOK = 256;  // dense ring tokens
#ifndef SEALKV_DENSE_W
#define SEALKV_DENSE_W 1
#endif
#ifndef SEALKV_QUANT_W
#define SEALKV_QUANT_W 1
#endif
constexpr int DENSE_W = SEALKV_DENSE_W;  // cost of a dense stage
constexpr int QUANT_W = SEALKV_QUANT_W;  // cost of a sealed stage
// SlotMap (nullable) maps a batch row to its store slot; the per-slot context length is in SeqLens[slot].
// Q, O and PTab are indexed by batch row.
__device__ __forceinline__ int slot_of(const int *SlotMap, int b) {
  return (SlotMap != nullptr) ? __ldg(SlotMap + b) : b;
}
template <int BLOCK_N>
__device__ __forceinline__ int nst_of(const int *SeqLens, const int *SlotMap,
                                      int S_host, int b) {
  const int SV =
      (SeqLens != nullptr) ? __ldg(SeqLens + slot_of(SlotMap, b)) : S_host;
  return ((SV + 31) & ~31) / BLOCK_N;
}
// Cost of a (b, h) with nst stages (nst == 0 for an absent sequence).
template <int BLOCK_N>
__device__ __forceinline__ int cost_of(int nst) {
  constexpr int ND = (HEAD_TOK + TAIL_TOK) / BLOCK_N;
  if (nst <= ND) return nst * DENSE_W;  // short context: dense stages only
  return nst * QUANT_W + ND * (DENSE_W - QUANT_W);
}
// First stage whose cost-start is >= c, for 0 <= c <= cost_of(nst).
template <int BLOCK_N>
__device__ __forceinline__ int cost_to_stage(int c, int nst) {
  constexpr int NH = HEAD_TOK / BLOCK_N, NT = TAIL_TOK / BLOCK_N;
  if (nst <= NH + NT) return min(nst, (c + DENSE_W - 1) / DENSE_W);  // all dense
  const int nq = nst - NH - NT;  // sealed stages
  if (c <= NH * DENSE_W) return (c + DENSE_W - 1) / DENSE_W;
  c -= NH * DENSE_W;
  if (c <= nq * QUANT_W) return NH + (c + QUANT_W - 1) / QUANT_W;
  c -= nq * QUANT_W;
  return min(nst, NH + nq + (c + DENSE_W - 1) / DENSE_W);
}
__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
template <int BLOCK_N>
__device__ __forceinline__ int total_cost(const int *SeqLens, const int *SlotMap,
                                          int S_host, int B, int Hkv, int lane) {
  int T = 0;
  for (int b0 = 0; b0 < B; b0 += 32) {
    const int bb = b0 + lane;
    T += warp_sum_i(
        bb < B ? cost_of<BLOCK_N>(nst_of<BLOCK_N>(SeqLens, SlotMap, S_host, bb))
               : 0);
  }
  return T * Hkv;
}
struct Seg {
  int b, h, c0, nst, cost, pre;  // (b, h); the cost offset of idx inside it;
                                 // its stage count and cost; the line
                                 // position of its cost 0
};
// The (b, h) holding line position idx < T. One warp-scan pass over the
// batch, B / 32 iterations, all results warp-uniform.
template <int BLOCK_N>
__device__ __forceinline__ Seg locate(const int *SeqLens, const int *SlotMap,
                                      int S_host, int B, int Hkv, int lane,
                                      int idx) {
  Seg sg = {0, 0, 0, 0, 1, 0};
  int cum = 0;
  for (int b0 = 0; b0 < B; b0 += 32) {
    const int bb = b0 + lane;
    const int v = (bb < B ? cost_of<BLOCK_N>(
                                nst_of<BLOCK_N>(SeqLens, SlotMap, S_host, bb))
                          : 0) *
                  Hkv;
    int inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += t;
    }
    const int tot = __shfl_sync(0xffffffffu, inc, 31);
    if (cum + tot > idx) {  // warp-uniform
      // first lane whose inclusive prefix passes idx; a zero-length sequence
      // cannot be picked because its prefix equals its predecessor's.
      const int l = __ffs(__ballot_sync(0xffffffffu, cum + inc > idx)) - 1;
      const int vl = __shfl_sync(0xffffffffu, v, l);
      const int pre_b = cum + __shfl_sync(0xffffffffu, inc, l) - vl;
      constexpr int ND = (HEAD_TOK + TAIL_TOK) / BLOCK_N;
      sg.b = b0 + l;
      sg.cost = vl / Hkv;
      sg.nst = (sg.cost <= ND * DENSE_W)
                   ? sg.cost / DENSE_W
                   : (sg.cost - ND * (DENSE_W - QUANT_W)) / QUANT_W;
      const int off = idx - pre_b;
      sg.h = off / sg.cost;
      sg.c0 = off - sg.h * sg.cost;
      sg.pre = pre_b + sg.h * sg.cost;
      return sg;
    }
    cum += tot;
  }
  return sg;  // unreachable for idx < T
}
// The stage window a warp whose run ends at line position wend takes from
// the (b, h) located at its current position.
struct SegWin {
  int s, seglen, segcost;  // first stage, stage count (may be 0), cost taken
  bool last;               // holds the (b, h)'s final cost unit
};
template <int BLOCK_N>
__device__ __forceinline__ SegWin seg_window(const Seg &sg, int wend) {
  SegWin sw;
  const int e = min(sg.cost, wend - sg.pre);
  sw.s = cost_to_stage<BLOCK_N>(sg.c0, sg.nst);
  sw.seglen = cost_to_stage<BLOCK_N>(e, sg.nst) - sw.s;
  sw.segcost = e - sg.c0;
  sw.last = (e == sg.cost);
  return sw;
}

// ------------------------------------------------------------------- the LUT
//
// `sh` slides the 10-bit window of (cur:nxt) to bits 7..16, which is where the
// table's index field sits once the lane replica occupies bits 2..6. For value
// j of a word that is sh = 47 - 4j; only j >= 4 can reach into `nxt`, and for
// j <= 3 the funnel degenerates to a plain right shift by 15 - 4j.
// Not volatile: the table is written once in the prologue and is read-only after the __syncthreads.
__device__ __forceinline__ uint32_t lut_at(uint32_t slot) {
  uint32_t v;
  asm("ld.shared.b32 %0, [%1 + 1024];\n" : "=r"(v) : "r"(slot));
  return v;
}
__device__ __forceinline__ uint32_t lut_slot(uint32_t t, uint32_t lane4) {
  uint32_t a;
  asm("lop3.b32 %0, %1, 0x1FF80, %2, 0xEA;\n" : "=r"(a) : "r"(t), "r"(lane4));
  return a;
}
// A left shift is issued as IMAD (FMA pipe) rather than SHF, to offload the ALU pipe. Right shifts stay as SHF.
__device__ __forceinline__ uint32_t mullo(uint32_t a, uint32_t m) {
  uint32_t d;
  asm("mul.lo.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(m));
  return d;
}

// One shift-class base serves four consecutive symbols. lut_slot keeps result bits 7..16, and value p needs its
// field at bit 2p there, so the four values p0 .. p0-3 are the same base slid up by 0, 2, 4 and 6 bits. A left shift
// is a mul.lo on the FMA pipe. Per 32-bit word: p = 0..3 use w << 1, p = 4..7 use w >> 7, p = 8..11 use w >> 15,
// and p = 12..15 use funnelshift_r(w, next, 23), the only values that cross the word.
template <int G>
__device__ __forceinline__ uint32_t kbase(uint32_t w, uint32_t nxt) {
  static_assert(G >= 0 && G <= 3, "four symbol groups per word");
  if constexpr (G == 0) return mullo(w, 2u);            // symbols 0..3
  else if constexpr (G == 1) return w >> 7;             // symbols 4..7
  else if constexpr (G == 2) return w >> 15;            // symbols 8..11
  else return __funnelshift_r(w, nxt, 23);              // symbols 12..15, crosses the word
}

// P = distance below the group's top symbol (0 uses the base itself, no instruction).
template <int P>
__device__ __forceinline__ uint32_t klook_g(uint32_t base, uint32_t lane4) {
  static_assert(P >= 0 && P <= 3, "four symbols per base");
  const uint32_t t = (P == 0) ? base : mullo(base, 1u << (2 * P));
  return lut_at(lut_slot(t, lane4));
}

// Two table outputs into one mma operand. build_lut zero-extends the codebook,
// so both halves are known clean and the interleave is just b * 65536 + a --
// one IMAD instead of the PRMT that would otherwise land on the ALU pipe.
// PV stays on the bf16 k16 mma: a tf32 variant doubles the PV mma count and breaks bitwise parity with the bf16 P path.
__device__ __forceinline__ uint32_t pack16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, 65536, %2;\n" : "=r"(d) : "r"(b), "r"(a));
  return d;
}

// Block-wide prologue. Within a warp (w >> 5 is uniform) the global read is a broadcast, and consecutive threads
// write consecutive words, so the stores are conflict-free. NTHREAD is a template parameter so the stride stays an
// immediate. Each entry occupies 32 consecutive words, so every aligned group of four words holds the same value and
// is written as one STS.128.
template <int NTHREAD>
__device__ __forceinline__ void build_lut(uint32_t *smem,
                                          const __nv_bfloat16 *LUT) {
  uint4 *s4 = reinterpret_cast<uint4 *>(smem);
  constexpr int NCH = LUT_U32 / 4;
  for (int c = threadIdx.x; c < NCH; c += NTHREAD) {
    const uint32_t v = (uint32_t)__bfloat16_as_ushort(LUT[c >> 3]);
    s4[c] = make_uint4(v, v, v, v);
  }
  __syncthreads();
}

// SEALKV-V2 lookup. `Wr` packs TWO 16-bit trellis windows: bits 0..15 are the window of
// one logical byte (4 dims) and bits 16..31 the window of the logical byte 8 further on --
// the two the codec's storage permutation puts in one halfword. Value J of window W has
// state = bits [16W + 2J, +10) of Wr, so the index lands at the LUT's bit 7 with a single
// shift: a LEFT shift for the low window (an IMAD, which issues on the FMA pipe the LUT
// path leaves idle) and a RIGHT shift for the high one. The existing mask-or LOP3 and the
// lane-replicated LDS follow unchanged -- 3 instructions per value, as in K4V4, but for
// half the staged bytes.
template <int W, int J>
__device__ __forceinline__ uint32_t vlook2(uint32_t Wr, uint32_t lane4) {
  static_assert(W >= 0 && W <= 1 && J >= 0 && J <= 3, "two windows, four values each");
  const uint32_t t = (W == 0) ? mullo(Wr, 1u << (7 - 2 * J)) : (Wr >> (9 + 2 * J));
  return lut_at(lut_slot(t, lane4));
}

// One PV tile (q, pr): the 16 head dims 32q + 4g + 2pr (+1 on mma row g+8) against the 16
// tokens of the block. RI picks the lane's register pair for this q's group (regs RI and
// RI+2 are the low and high token pair), W picks the window half, J0/J1 the two dims.
template <int QP, int NQP>
__device__ __forceinline__ void pv_tiles(float (&acc)[4][2][4], const uint32_t (&WA)[4],
                                         const uint32_t (&WB)[4], uint32_t wf0,
                                         uint32_t wf1, uint32_t lane4) {
  if constexpr (QP < NQP) {
    constexpr int Q = QP >> 1, PR = QP & 1;
    constexpr int RI = Q >> 1, W = Q & 1, J0 = 2 * PR, J1 = 2 * PR + 1;
    const uint32_t a0 = pack16(vlook2<W, J0>(WA[RI], lane4), vlook2<W, J0>(WB[RI], lane4));
    const uint32_t a1 = pack16(vlook2<W, J1>(WA[RI], lane4), vlook2<W, J1>(WB[RI], lane4));
    const uint32_t a2 =
        pack16(vlook2<W, J0>(WA[RI + 2], lane4), vlook2<W, J0>(WB[RI + 2], lane4));
    const uint32_t a3 =
        pack16(vlook2<W, J1>(WA[RI + 2], lane4), vlook2<W, J1>(WB[RI + 2], lane4));
    mma_m16n8k16(acc[Q][PR], a0, a1, a2, a3, wf0, wf1);
    pv_tiles<QP + 1, NQP>(acc, WA, WB, wf0, wf1, lane4);
  }
}

// ------------------------------------------------------------- smem layout

// K codes live as [token][8 words] = 32 B per token, UNSWIZZLED, and that is
// already conflict-free on both sides.
//   write  lane l copies 16 B to word 4*l   -> 512 B contiguous per cp.async instruction
//   read   lane (g, wsel) takes words 8g + 2wsel with ld.shared.v2.b32. LDS.64 is serviced
//          in two phases of 16 lanes; phase one is g = 0..3 x wsel = 0..3, whose word
//          offsets 8g + 2wsel are the 16 distinct even values 0,2,..,30, each covering the
//          two words {x, x+1} -- all 32 banks exactly once. Phase two (g = 4..7) repeats
//          the pattern 32 words later, and 32 words is 0 mod 32 banks. No conflict.
// The 4-bit path needed an XOR swizzle because its ldmatrix-shaped 16 B groups put tokens
// two apart on the same 16 banks; a 32 B token row with a 2-word read has no such clash.
__device__ __forceinline__ int kcode_off(int tok, int wsel) {
  return tok * NWORD + 2 * wsel;
}

// u32 per token of staged codes+scale, for K and V together.
// 8 K words + 8 V words + 1 word of (K, V) bf16 scales = 17 words (68 B) per token, so a 32-token stage slot is
// 2176 B = 17 * 128 B, a multiple of the 128 B LDGSTS wavefront.
constexpr int TOK_U32 = NWORD + VWORD + 1;  // 17 -> 68 B

// per 16-token block the codec stores one 144 B "mean record":
//   words  0..15  kmu   INT4 K block mean, 128 nibbles in the K-mma order
//   words 16..31  vmu   INT4 V block mean, 128 nibbles in the V-mma order
//   word  32      kmus (bf16, low half) | vmus (bf16) << 16
//   words 33..35  zero (pad to 16 B so the record is nine cp.async chunks)
// The records are not staged through shared memory: a stage slot plus the 128 KB codebook fills the 227 KB per-SM
// limit. The means go from global memory straight into registers (see the main loop).
constexpr int MBLK = 16;                  // sealed block, tokens
constexpr int REC_U32 = 36;               // mean record, words
constexpr int REC_VMU = 16, REC_MS = 32;
// The slot is a multiple of 128 B (K2V2: 2176 = 17 * 128), so each warp's cp.async writes cover whole 128 B wavefronts.
template <int BLOCK_N> constexpr int stage_u32() {
  return (BLOCK_N * TOK_U32 + 31) / 32 * 32;
}

// One unrolled step of the K staging loop. At 2 bits a token is 32 B, so lane l carries
// 16 B = half of token t0 + (l>>1) (words 4*(l&1)..), the warp covers 16 tokens = 512 B per
// step, and both the global and the shared address advance by exactly 512 B -- an immediate
// on both operands, no address arithmetic. Identical geometry to stage_vcodes below; only
// the shared destination differs (plain [token][32 B] here, group-major there).
template <int I, int N, bool FULL>
__device__ __forceinline__ void stage_kcodes(uint32_t b_kc, const uint32_t *g_kc,
                                             int t0, int hi, int lane) {
  if constexpr (I < N) {
    if constexpr (FULL) {
      cp_async16<512 * I>(b_kc, g_kc);
    } else {
      const bool p = (unsigned)(t0 + 16 * I + (lane >> 1)) < (unsigned)hi;
      cp_async16<512 * I>(b_kc, g_kc, p);
    }
    stage_kcodes<I + 1, N, FULL>(b_kc, g_kc, t0, hi, lane);
  }
}

// a V token is 32 B = two 16 B halfword groups, and the stage holds a 16-token
// block in token order with an XOR on its 16 B group index. The inverse ldmatrix
// row mapping tiles all 32 banks. Lane l copies GLOBAL chunk l -- token
// t0 + (l>>1), group l&1, i.e. word offset 4*l, so the warp reads 512 B fully coalesced --
// into SMEM word 4*(l ^ ((l>>3)&1)). Both sides advance 512 B per step, so the
// step is an immediate on both address operands, as in the K copy above.
template <int I, int N, bool FULL>
__device__ __forceinline__ void stage_vcodes(uint32_t b_vc, const uint32_t *g_vc,
                                             int t0, int hi, int lane) {
  if constexpr (I < N) {
    if constexpr (FULL) {
      cp_async16<512 * I>(b_vc, g_vc);
    } else {
      const bool p = (unsigned)(t0 + 16 * I + (lane >> 1)) < (unsigned)hi;
      cp_async16<512 * I>(b_vc, g_vc, p);
    }
    stage_vcodes<I + 1, N, FULL>(b_vc, g_vc, t0, hi, lane);
  }
}

// Scales are 2 B per token, so one 4 B chunk carries two tokens. K takes the
// low half of the lane range and V the high half, which keeps the whole warp
// busy at BLOCK_N = 32 instead of idling half of it. That split is per-lane
// constant, so which tensor a lane reads and where it lands in shared are both
// settled in the prologue: NSCHUNK cursors, advanced one block per stage.
// The shared word offset collapses to the chunk index itself -- s_ks + isv*NSZ
// + cc is s_ks + c by construction -- so no select survives on that side.
template <int BLOCK_N>
constexpr int nschunk() {
  return (BLOCK_N + 31) / 32;
}

// FULL means the whole block lies inside [0, hi), which is every block but the
// last one or two. It is warp-uniform, so branching on it costs one predicate
// and no divergence, and it deletes every bound test and every zero-fill arm.
// goff is the lane's 32-bit word cursor into kc AND vc (at 2 bits the two tensors
// share a layout AND a lane map, so ONE offset serves both and the pointers are rebuilt
// here with one IMAD.WIDE each off the kernel parameters); scp are per-lane
// scale pointers. The caller advances all of them by one block per call, so
// the global side of a stage costs no other address arithmetic -- the lane's
// token and word-group offsets are folded in once, before the loop.
template <int BLOCK_N, bool FULL>
__device__ __forceinline__ void fill_stage(
    uint32_t *sc, int soff, int voff, const uint32_t *__restrict__ KC,
    const uint32_t *__restrict__ VC, uint32_t goff,
    const __nv_bfloat16 *const (&scp)[nschunk<BLOCK_N>()],
    const int (&stc)[nschunk<BLOCK_N>()], int n0, int hi, int lane) {
  const uint32_t *kcp = KC + goff;
  const uint32_t *vcp = VC + goff;
  static_assert(BLOCK_N % 16 == 0, "K and V both stage 16 tokens/step at 2 bits");
  uint32_t *s_kc = sc;
  uint32_t *s_vc = sc + BLOCK_N * NWORD;
  uint32_t *s_ks = sc + BLOCK_N * (NWORD + VWORD);

// A window with few quant tokens (and the drain at the end of the middle) walks the cursors past the window's quant
// range. Those cp.async copies are predicated or sized to 0 bytes, but the address is still presented, so it must stay
// inside the tensor. Rewind the base (never n0, which drives the predicates), so all BLOCK_N presented tokens stay in
// [0, SM). The FULL instantiation is unchanged.
  int back = 0;
  if constexpr (!FULL) back = max(n0 - max(hi - BLOCK_N, 0), 0);

  stage_kcodes<0, BLOCK_N / 16, FULL>(smem_u32(s_kc + soff), kcp - back * NWORD,
                                      n0, hi, lane);
  stage_vcodes<0, BLOCK_N / 16, FULL>(smem_u32(s_vc + voff), vcp - back * VWORD,
                                      n0, hi, lane);
#pragma unroll
  for (int i = 0; i < nschunk<BLOCK_N>(); ++i) {
    const int c = lane + 32 * i;
    if (c < BLOCK_N) {
      if constexpr (FULL) {
        // K and V occupy different source tensors. A single 32-lane
        // instruction merges two source packets into one destination wave and
        // causes an LDGSTS bank replay. Issue each half independently.
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %2, %3;\n"
                     "@p cp.async.ca.shared.global [%0], [%1], 4;\n"
                     "@!p cp.async.ca.shared.global [%0], [%1], 4; }\n" ::"r"(
                         smem_u32(s_ks + c)), "l"(scp[i]), "r"(c), "n"(BLOCK_N / 2));
      } else {
        const int rem = hi - (n0 + stc[i]);
        const int sz = rem <= 0 ? 0 : (rem >= 2 ? 4 : 2);
        // back > 0 implies rem <= 0 for every chunk, so sz is 0 whenever the
        // address is the rewound one: the clamp never touches a real read.
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %3, %4;\n"
                     "@p cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                     "@!p cp.async.ca.shared.global [%0], [%1], 4, %2; }\n" ::"r"(
                         smem_u32(s_ks + c)), "l"(scp[i] - back), "r"(sz),
                     "r"(c), "n"(BLOCK_N / 2));
      }
    }
  }
}

}  // namespace

// ---------------------------------------------------------------- main kernel

namespace {

// One warp owns (batch, kv head) and all R = G * qlen query rows of that head: the group's G heads crossed with
// the qlen spec-decode positions, flattened as r = g * qlen + qpos, the row order of a contiguous [B, Hq, qlen, D]
// query. NWARP warps share the block so that they can share the 128 KB codebook.
//
// The m16n8k16 QK tile always computes 16 rows; rows 8..15 are dead (their A slots are left unallocated, see
// mma_m16n8k16_a02), so R <= 8 costs no extra mma. The M16 template parameter is static_assert'ed false.
// KC/KS/VC/VS cover only the quantized middle, tokens [HEAD_TOK, S - TAIL_TOK), as [B, Hkv, S-384, 16] int32 and
// [B, Hkv, S-384] bf16. KH/VH are the dense head [B, Hkv, 128, 128] bf16; KT/VT the dense tail [B, Hkv, 256, 128] bf16.
// S is the total length.

template <int BLOCK_N, int NSTAGE, int NWARP, bool SPLIT, bool M16>
__global__ __launch_bounds__(32 * NWARP, 1) void sealkv_decode_kernel(
    const __nv_bfloat16 *__restrict__ Q, const __nv_bfloat16 *__restrict__ KH,
    const __nv_bfloat16 *__restrict__ VH, const uint32_t *__restrict__ KC,
    const __nv_bfloat16 *__restrict__ KS, const uint32_t *__restrict__ VC,
    const __nv_bfloat16 *__restrict__ VS, const __nv_bfloat16 *__restrict__ KT,
    const __nv_bfloat16 *__restrict__ VT,
    const uint32_t *__restrict__ MEAN,
    const __nv_bfloat16 *__restrict__ LUT, __nv_bfloat16 *__restrict__ O,
    float *__restrict__ Op, float *__restrict__ Lse,
    int *__restrict__ PTab, float qk_scale, int B, int S_host, int SM_alloc,
    int Hkv, int R, int qlen, const int *__restrict__ SeqLens,
    const int *__restrict__ SlotMap) {
  extern __shared__ __align__(16) uint32_t smem[];
  static_assert(!M16, "SealKV kernel: R <= 8 query rows per kv head only");
  constexpr int STAGE_U32 = stage_u32<BLOCK_N>();
  constexpr int NT = BLOCK_N / 8;   // QK tiles of 8 tokens
  constexpr int NB = BLOCK_N / 16;  // PV tiles of 16 tokens == sealed blocks
  static_assert(NB == 1 || NB == 2, "mean staging assumes 1 or 2 blocks per stage");

  // ---- prologue: build the lane-replicated codebook, once per block.
  build_lut<32 * NWARP>(smem, LUT);

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2, wsel = lane & 3;
  const uint32_t lane4 = (uint32_t)(lane << 2);

  const int w = blockIdx.x * NWARP + warp;
  const int HR = Hkv * R;  // query rows per batch element
  // The warp's flattened stage range [wcur, wend) (see locate). The direct kernel (SPLIT == false) is one segment per
  // warp: all of (b, h) = w. Rw is the only schedule constant kept live across the main loop; the segment geometry is
  // re-derived from wcur at each segment start.
  int wcur = 0, wend = 1, Rw = 1;
  if constexpr (SPLIT) {
    const int T = total_cost<BLOCK_N>(SeqLens, SlotMap, S_host, B, Hkv, lane);
    const int W = gridDim.x * NWARP;
    Rw = (T + W - 1) / W;
    wcur = min(w * Rw, T);
    wend = min(wcur + Rw, T);
    if (wcur >= wend) return;
  } else {
    if (w >= B * Hkv) return;
  }

  // A do-while so the direct kernel's single pass is straight-line code.
  do {
  // s / seglen: the segment's first stage and stage count (seglen may be 0 when the run ends inside the dense stage
  // it started in; the segment then only publishes an empty piece). The epilogue re-derives the rest with a second
  // locate, which is cheaper than keeping those values live across the loop.
  int b, h, s = 0, seglen = 0;
  if constexpr (SPLIT) {
    const Seg sg = locate<BLOCK_N>(SeqLens, SlotMap, S_host, B, Hkv, lane, wcur);
    b = sg.b; h = sg.h;
    const SegWin sw = seg_window<BLOCK_N>(sg, wend);
    s = sw.s; seglen = sw.seglen;
  } else {
    b = w / Hkv; h = w - b * Hkv;
  }
  // Per-sequence context length: SeqLens != nullptr reads S from device memory, so a captured graph can replay with a
  // different context length and non-uniform batches; otherwise the host scalar is used. SV is the true context length.
  // S rounds it up to 32 so segment boundaries stay 32-aligned. The (S - SV) <= 31 trailing tokens are masked to -inf.
  // Store slot of this batch row (identity when SlotMap == nullptr).
  const int bs = slot_of(SlotMap, b);
  const int SV = (SeqLens != nullptr) ? SeqLens[bs] : S_host;
  const int S = (SV + 31) & ~31;

  // ---- q, permuted to whatever order the K path delivers head-dim words in.
  // The mma contracts over the head dim, so any permutation is legal as long as
  // both operands agree; qc[i] must be the word K hands back as register i.
  // That is 4*wsel + i, the order of a plain 16 B load.
  uint32_t qc[4][4] = {};
  if (g < R) {
    const __nv_bfloat16 *qrow =
        Q + (static_cast<size_t>(b) * HR + (h * R + g)) * HDIM;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<uint4 *>(qc[i]) =
          *reinterpret_cast<const uint4 *>(qrow + 8 * (4 * wsel + i));
  }
  // The A fragment is a quad in four *consecutive* hardware registers with rows
  // 8..15 dead, and a quad cannot borrow RZ for its middle slots. Only the two
  // live slots are built here; mma_m16n8k16_a02 leaves the other two
  // unallocated, which is what keeps them from costing a move per mma.
  uint32_t qa0[8], qa2[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t sel = (j & 1) ? 0x7632u : 0x5410u;
    qa0[j] = prmt(qc[0][j >> 1], qc[1][j >> 1], sel);
    qa2[j] = prmt(qc[2][j >> 1], qc[3][j >> 1], sel);
  }
  // the K-mean mma contracts q against 128 + u, so its result carries
  // 128 * sum(q) plus the -8 of (u - 8) folded in: 136 * sum(q), with sum(q) over
  // the bf16 q the mma sees. The quad's four lanes each hold 32 dims.
  float k136;
  {
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int w = 0; w < 4; ++w)
        sq += bf16lo_f32(qc[i][w]) + bf16hi_f32(qc[i][w]);
    k136 = 136.f * rsum(sq);
  }

  // The quantized tensors cover only the middle SM = S - 384 tokens; the dense head and tail rows are 128 head dims of
  // bf16, 256 B per token. Frame: S = ceil32(SV); the middle holds max(0, S-384) sealed rows; the dense tail starts at
  // tail0 = max(S-256, 128) and its rows are addressed circularly (frame token n -> ring row (n-128) & 255). Frame
  // tokens past the true length are masked by cut below. Contexts with S < 384 are all dense.
  const int SM = max(S - HEAD_TOK - TAIL_TOK, 0);  // VALID middle length
  const int tail0 = max(S - TAIL_TOK, HEAD_TOK);   // first tail token, frame space
  // SM_alloc = the middle buffer's allocated token stride (>= SM). Decoupling the
  // stride from the valid length lets a fixed-max-SM buffer hold a variable-length
  // (graph-safe) context: reads stay within [0, SM) but rows are SM_alloc apart.
  const size_t bh = static_cast<size_t>(bs) * Hkv + h;  // STORE index (slot, h)
  const __nv_bfloat16 *ks_g = KS + bh * static_cast<size_t>(SM_alloc);
  const __nv_bfloat16 *vs_g = VS + bh * static_cast<size_t>(SM_alloc);
  // mean records, one per 16-token block of the middle.
  const uint32_t *mean_g =
      MEAN + bh * (static_cast<size_t>(SM_alloc / MBLK) * REC_U32);

  // The segment's token window: whole BLOCK_N stages, so a block never
  // straddles a dense/quant boundary (128 and S-256 are multiples of 32).
  const int lo = SPLIT ? s * BLOCK_N : 0;
  const int hi = SPLIT ? lo + seglen * BLOCK_N : S;
  const int span = hi - lo;
  // A split past the end of S owns no tokens: skipping the loop keeps l_i at exactly 0, which the epilogue's empty
  // test turns into Lse = -inf instead of the NaN a fully-masked block would produce. No lo0 rewind is needed: windows
  // are BLOCK_N-aligned and the quant scale rows start at bh*SM with SM even, so cp.async sources stay 4 B aligned.
  const int niter = span <= 0 ? 0 : span / BLOCK_N;
  // The window's quantized sub-range, in quant token space (0 == seq 128). qlo is clamped to the middle's length so
  // that the staging cursors never present an address past the end of kc/vc.
  const int qlo = min(max(lo, HEAD_TOK) - HEAD_TOK, tail0 - HEAD_TOK);
  const int qhi = min(hi, tail0) - HEAD_TOK;  // may be <= qlo: no quant tokens

  // Bottom-right causal alignment for spec decode: the row at query position
  // qpos may attend tokens <= S - qlen + qpos, so `cut` is how many of this
  // warp's tokens the mask chops off the end of [lo, hi). Only the split that
  // owns the last qlen-1 tokens ever has cut > 0, and qlen == 1 makes it 0
  // everywhere, so the decode path pays nothing. The runtime modulo runs once,
  // in the prologue.
  const int qpos = g % qlen;
  // Mask against SV (the true length), not the 32-aligned S: this chops both the
  // spec-decode causal tail AND the (S - SV) padding tokens of the aligned frame.
  const int cut = max(0, hi - (SV - qlen + 1 + qpos));
  // Masking can reach ceil(((qlen-1) + pad)/BLOCK_N) blocks past the tail block,
  // where pad = S - SV <= 31 (so with BLOCK_N=16 it can span two blocks).
  const int itmask =
      niter - 1 - ((qlen - 1 + (S - SV)) + BLOCK_N - 1) / BLOCK_N;

  // ---- shuffle plans, both constant for the whole loop.
  // K: lane l holds words 2*wsel and 2*wsel+1, so the only word it does not have is
  // 2*wsel+2 -- register 0 of the lane one wsel over. That lane's wrap from wsel 3 to 0 is
  // the codec's own wrap from word 7 to word 0 inside the same token, so no separate wrap
  // case survives.
  const int ksrc = (lane & 0x1C) | ((wsel + 1) & 3);
  // V: after ldmatrix.trans lane l holds half c = g of word 4q + (c>>1).
  //
  // A V lookup reads only bits 0..15 of `cur` and only bits 26..31 of `nxt`
  // (the 4-bit path's look_hi<4..7> shifted by 31..19; lut_slot keeps bits 7..16), so `cur`
  // needs no assembly at all -- the ldmatrix register already carries the
  // lane's own half in the low 16 bits. Only the continuation has to be
  // fetched: an even column continues into the high half of the next word
  // (column 2*(c>>1)+3, or column 1 of the next word-group when c>>1 == 3), an
  // odd column into the low half of its own word, which is lane l^4.
  const int e = g >> 1;
  const bool codd = (g & 1) != 0;
  // lane column g owns logical bytes {g, 8+g} (register pair 0/2) and
  // {16+g, 24+g} (1/3) of its two token pairs. Every one of its 10-bit windows continues
  // into the NEXT logical byte, which the codec's storage permutation puts in the SAME
  // slot of column g+1 == lane+4 (mod 32). Column 7 wraps to column 0, where the four
  // continuations (8, 16, 24, 0) sit crossed between that lane's two registers -- a
  // per-lane-constant PRMT selector over the two shuffled registers, so no branch and no
  // divergence, exactly as the K path's wrap from word 15 to word 0.
  const int nsrc = (lane + 4) & 31;
  const uint32_t selc = (g == 7) ? 0x6341u : 0x3210u;

  uint32_t *sc0 = smem + LUT_U32 + warp * (NSTAGE * STAGE_U32);

  float m_i = NEG_INF, l_i = 0.f;
  // PV runs V^T as the mma A operand and P^T as B, so one mma covers 16 head
  // dims instead of 8 and every one of the four D registers is a live output.
  // The row-major form wastes half of D on query rows 8..15 that do not exist.
  float acc[4][2][4] = {};

  // Per-lane staging cursors, walking QUANT token space only: dense blocks
  // never stage. Lane l takes token l >> 2, word group l & 3, and every quant
  // stage advances all four by exactly one block. Windows with no quant
  // tokens (qhi <= qlo) still push the prologue's NSTAGE-1 groups, but every
  // cp.async in them is predicated to src-size 0, so they only zero-fill this
  // warp's own slots and nothing ever waits on them.
  // lane l copies chunk l of the block -- token (l>>1), words 4*(l&1) -- i.e.
  // word offset 4*l on BOTH sides (global is [token][8 words], shared is the same).
  const int soff = 4 * lane;
  // SEALKV-V2 staging cursors. GLOBAL: lane l takes chunk l of the block, i.e. token
  // (l>>1) group (l&1), whose word offset is (l>>1)*VWORD + (l&1)*4 == 4*l -- the warp
  // reads one contiguous 512 B run. SMEM preserves token-major 16 B chunks,
  // with the group permutation inverted by the PV ldmatrix row addresses.
  // XOR the group bit with token bit 2. Each 8-lane copy packet
  // permutes its eight 16-byte chunks inside one 128-byte line. On read,
  // rows 0..3 and 4..7 use opposite group banks, covering all 32 banks.
  const int voff = (lane ^ ((lane >> 3) & 1)) * 4;
  // 32-bit word cursors (host checks the tensors stay under 2^32 words); rebuilt into
  // pointers inside fill_stage.
  // K and V have the same width (NWORD == VWORD) and the same lane map, so the offset (lane >> 1) * NWORD +
  // (lane & 1) * 4 == 4 * lane serves both tensors.
  static_assert(NWORD == VWORD, "the shared K/V code cursor assumes equal code widths");
  uint32_t goff = static_cast<uint32_t>(bh) * (SM_alloc * NWORD) + qlo * NWORD + lane * 4;
  constexpr int NSCH = nschunk<BLOCK_N>();
  const __nv_bfloat16 *scp[NSCH];
  int stc[NSCH];
#pragma unroll
  for (int i = 0; i < NSCH; ++i) {
    const int c = lane + 32 * i;
    const bool isv = c >= BLOCK_N / 2;
    stc[i] = 2 * (isv ? c - BLOCK_N / 2 : c);
    scp[i] = (isv ? vs_g : ks_g) + qlo + stc[i];
  }

  // qb is the sealed-block index of the stage being consumed. K-mean
  // batches are 8 blocks aligned to absolute block index (qb & ~7), so a
  // batch boundary is warp-uniform arithmetic on qb and no stage counter is
  // needed; a window whose first quant block is mid-batch simply computes a
  // few unused columns. own0/own1 are the lane's two batch results, mdot for
  // batch blocks 2 wsel and 2 wsel + 1.
  int qb = qlo / MBLK;
  float own0 = 0.f, own1 = 0.f;
  if (qhi > qlo) prefetch_batch(mean_g, qb & ~7, SM_alloc / MBLK, lane);

  int qn0 = qlo;
#pragma unroll
  for (int s = 0; s < NSTAGE - 1; ++s) {
    fill_stage<BLOCK_N, false>(sc0 + s * STAGE_U32, soff, voff, KC, VC, goff,
                               scp, stc, qn0, qhi, lane);
    cp_async_commit();
    qn0 += BLOCK_N;
    goff += BLOCK_N * NWORD;
#pragma unroll
    for (int i = 0; i < NSCH; ++i) scp[i] += BLOCK_N;
  }

  int cur = 0;
  int n = lo;
  for (int it = 0; it < niter; ++it, n += BLOCK_N) {
    // the segment of this block. n, HEAD_TOK and tail0 are all
    // warp-scalars, so every segment branch below is warp-uniform.
    const bool in_head = n < HEAD_TOK;
    const bool quant = (SM > 0) && !in_head && n < tail0;
    // The dense bases are rebuilt from bh here rather than kept live: 12 of
    // the ~1000 blocks a warp walks are dense, and four 64-bit pointers held
    // across the loop are eight registers this kernel does not have to spare.
    const __nv_bfloat16 *kd = nullptr, *vd = nullptr;
    if (!quant) {
      const size_t row =
          in_head ? bh * (static_cast<size_t>(HEAD_TOK) * HDIM) +
                        static_cast<size_t>(n) * HDIM
                  : bh * (static_cast<size_t>(TAIL_TOK) * HDIM) +
                        static_cast<size_t>((n - HEAD_TOK) & (TAIL_TOK - 1)) *
                            HDIM;
      kd = (in_head ? KH : KT) + row;
      vd = (in_head ? VH : VT) + row;
    }

    const uint32_t *s_vc = nullptr;
    const __nv_bfloat162 *s_vs = nullptr;
    // Rows 8..15 (qk[t][2], qk[t][3]) are dead. They stay allocated and zeroed, because leaving them undefined makes ptxas spill.
    float qk[NT][4];
    // this stage's vmus (loaded in the QK arm, used after the
    // softmax): block 0's in the low half, block 1's in the high half.
    uint32_t vms = 0u;

    if (quant) {
      cp_async_wait<NSTAGE - 2>();
      __syncwarp();

      uint32_t *sc = sc0 + cur * STAGE_U32;
      const uint32_t *s_kc = sc;
      s_vc = sc + BLOCK_N * NWORD;
      const __nv_bfloat162 *s_ks = reinterpret_cast<const __nv_bfloat162 *>(
          sc + BLOCK_N * (NWORD + VWORD));
      s_vs = s_ks + BLOCK_N / 2;

      {
        const int nxt = (cur + NSTAGE - 1) % NSTAGE;
        uint32_t *ns = sc0 + nxt * STAGE_U32;
        // qn0 and qhi are warp-scalars, so this branch is warp-uniform and
        // the two arms never run together.
        if (qn0 >= 0 && qn0 <= qhi - BLOCK_N)
          fill_stage<BLOCK_N, true>(ns, soff, voff, KC, VC, goff, scp, stc,
                                    qn0, qhi, lane);
        else
          fill_stage<BLOCK_N, false>(ns, soff, voff, KC, VC, goff, scp, stc,
                                     qn0, qhi, lane);
        cp_async_commit();
        qn0 += BLOCK_N;
        goff += BLOCK_N * NWORD;
#pragma unroll
        for (int i = 0; i < NSCH; ++i) scp[i] += BLOCK_N;
      }

      // when the next stage opens a K-mean batch, its eight records are pulled into L2 one stage ahead, so the
      // batch's ld.global costs an L2 hit and no register is held across QK. The same lines serve the vmus / vmu loads
      // of the following four stages.
      {
        const int nrec = SM_alloc / MBLK;
        if (((qb + NB) & 7) == 0 && qb + NB < nrec)
          prefetch_batch(mean_g, qb + NB, nrec, lane);
      }

      // ---- QK (quant). Lane (g, wsel) owns head dims 32*wsel..32*wsel+31 of token 8t+g. At 2 bits these are the word
      // pair (2*wsel, 2*wsel+1), read with one LDS.64. The mma needs, for each j, the dims 32*wsel + 8r + j (r = 0..3):
      // r = 0, 1 are symbols j and 8+j of the low word, and r = 2, 3 the same of the high word.
      // Each symbol's 10-bit window must land at result bits 7..16 (lut_slot masks 0x1FF80). One shift-class base
      // serves four consecutive symbols, and the other three are that base slid up by 2, 4 and 6 bits, a mul.lo on the
      // FMA pipe:
      //     symbols  0.. 3   w << 1
      //     symbols  4.. 7   w >> 7
      //     symbols  8..11   w >> 15
      //     symbols 12..15   funnelshift_r(w, next, 23)   <- the only ones that cross words
      // `next` for the high word is word 2*(wsel+1) of the SAME token, i.e. the low word of
      // lane wsel+1; the wsel 3 -> 0 wrap is the codec's own cyclic wrap from word 7 back to
      // word 0 inside the token, and it is the identical ksrc shuffle the 4-bit path used
      // for its word-15 wrap. Per token: 1 LDS.64 + 1 SHFL + 8 bases + 24 mul.lo + 32 lop3
      // + 32 LDS + 16 packs + 8 mma = 32 shift-class ops for 32 symbols.
      const uint32_t kaddr = smem_u32(s_kc + kcode_off(g, wsel));
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        uint32_t kr0, kr1;
        lds64_at<8 * NWORD * 4, 0, 0, NT>(kaddr, t, kr0, kr1);
        const uint32_t nx = __shfl_sync(0xffffffffu, kr0, ksrc);

        qk[t][0] = qk[t][1] = qk[t][2] = qk[t][3] = 0.f;
        // j = 0..3 read symbols j (group 0) and 8+j (group 2); j = 4..7 read symbols j
        // (group 1) and 8+j (group 3). Each half needs only its own four bases, so at most
        // four are live at a time and the word pair can die after the second half's are
        // formed -- three registers fewer than the 4-bit path's k[4] + nx[4].
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {   // NOT `h`: the kv-head index is live to the epilogue
          const uint32_t ba = hf ? kbase<1>(kr0, 0u) : kbase<0>(kr0, 0u);
          const uint32_t bb = hf ? kbase<3>(kr0, kr1) : kbase<2>(kr0, 0u);
          const uint32_t bc = hf ? kbase<1>(kr1, 0u) : kbase<0>(kr1, 0u);
          const uint32_t bd = hf ? kbase<3>(kr1, nx) : kbase<2>(kr1, 0u);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const int j = 4 * hf + jj;
            uint32_t v[4];
            // P = 3 - jj: the group's top symbol is the one with the largest index.
            v[0] = (jj == 3)   ? klook_g<0>(ba, lane4)
                   : (jj == 2) ? klook_g<1>(ba, lane4)
                   : (jj == 1) ? klook_g<2>(ba, lane4)
                               : klook_g<3>(ba, lane4);
            v[1] = (jj == 3)   ? klook_g<0>(bb, lane4)
                   : (jj == 2) ? klook_g<1>(bb, lane4)
                   : (jj == 1) ? klook_g<2>(bb, lane4)
                               : klook_g<3>(bb, lane4);
            v[2] = (jj == 3)   ? klook_g<0>(bc, lane4)
                   : (jj == 2) ? klook_g<1>(bc, lane4)
                   : (jj == 1) ? klook_g<2>(bc, lane4)
                               : klook_g<3>(bc, lane4);
            v[3] = (jj == 3)   ? klook_g<0>(bd, lane4)
                   : (jj == 2) ? klook_g<1>(bd, lane4)
                   : (jj == 1) ? klook_g<2>(bd, lane4)
                               : klook_g<3>(bd, lane4);
            mma_m16n8k16_a02(qk[t], qa0[j], qa2[j], pack16(v[0], v[1]),
                             pack16(v[2], v[3]));
          }
        }
      }

      // K-mean term, one 8-block batch per 8 / NB stages. Column n == g of the mma is block qb + g, and lane (g, wsel)
      // supplies that block's dims {8(4wsel+r) + j}, as the LUT path does. X >> 4s, masked to the low nibble of each
      // half, is the B register for (m, s). D row g, columns 2wsel and 2wsel+1 are blocks 2wsel, 2wsel+1 of the batch;
      // mdot_b = kmus_b * (cm_b - 136 sum q) is shuffled out per stage below. Blocks past the middle's end are clamped
      // to the last record: they are addressed, never consumed.
      // A batch is (re)computed on the window's first quant stage (n == lo,
      // or the head-to-middle step n == HEAD_TOK) and whenever qb crosses an
      // 8-block boundary; all three tests are warp-uniform.
      if ((qb & 7) == 0 || n == lo || n == HEAD_TOK) {
        const int nrec1 = SM_alloc / MBLK - 1;
        const int qbb = qb & ~7;
        uint32_t X[4];
        ldg128(mean_g + static_cast<size_t>(min(qbb + g, nrec1)) * REC_U32 +
                   4 * wsel,
               X);
        const uint32_t ms0 =
            ldg32(mean_g + static_cast<size_t>(min(qbb + 2 * wsel, nrec1)) *
                               REC_U32 + REC_MS);
        const uint32_t ms1 =
            ldg32(mean_g + static_cast<size_t>(min(qbb + 2 * wsel + 1, nrec1)) *
                               REC_U32 + REC_MS);
        float cm[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int m = j >> 2, sft = 4 * (j & 3);
          const uint32_t b0 = lop3_and_or(X[m] >> sft, 0x000F000Fu, 0x43004300u);
          const uint32_t b1 =
              lop3_and_or(X[m + 2] >> sft, 0x000F000Fu, 0x43004300u);
          mma_m16n8k16_a02(cm, qa0[j], qa2[j], b0, b1);
        }
        own0 = bf16lo_f32(ms0) * (cm[0] - k136);
        own1 = bf16lo_f32(ms1) * (cm[1] - k136);
      }
      // This stage's blocks are batch blocks NB*sb .. NB*sb+NB-1, i.e. own0/
      // own1 of the quad lane wsel == sb (NB == 2) or own_{sb&1} of lane
      // wsel == sb >> 1 (NB == 1). sb is warp-uniform.
      float mdot[2];
      {
        const int sb = (qb & 7) / NB;
        if constexpr (NB == 2) {
          mdot[0] = __shfl_sync(0xffffffffu, own0, (lane & ~3) | sb);
          mdot[1] = __shfl_sync(0xffffffffu, own1, (lane & ~3) | sb);
        } else {
          const float o = (sb & 1) ? own1 : own0;
          mdot[0] = __shfl_sync(0xffffffffu, o, (lane & ~3) | (sb >> 1));
          mdot[1] = mdot[0];
        }
      }
      // this stage's vmus, needed right after the softmax.
      {
        const uint32_t *vrec = mean_g + static_cast<size_t>(qb) * REC_U32;
        const uint32_t v0 = ldg32(vrec + REC_MS);
        if constexpr (NB == 2)
          vms = prmt(v0, ldg32(vrec + REC_U32 + REC_MS), 0x7632u);
        else
          vms = v0;
      }

      // K scale, quant blocks only: dense tokens carry no scale at all.
      // the mean dot rides the same FMUL as an FFMA addend -- zero
      // extra instructions per token.
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const float2 s = __bfloat1622float2(s_ks[(8 * t + 2 * wsel) >> 1]);
        const float md = mdot[NB == 2 ? (t >> 1) : 0];
        qk[t][0] = fmaf(qk[t][0], s.x, md);
        qk[t][1] = fmaf(qk[t][1], s.y, md);
      }
      cur = (cur + 1) % NSTAGE;
    } else {
      // ---- QK (dense). HYBRID: K feeds the mma B-fragment straight from
      // global, no staging and no dequant. The load mirrors the Q prologue:
      // lane l takes token 8t+g, dims [32*wsel, 32*wsel+32) as four LDG.128
      // -- per instruction the warp touches 8 consecutive 256 B token rows in
      // 16 B chunks 64 B apart, and the four i's fill in the other halves of
      // the same 32 B sectors, so the rows are streamed exactly once. prmt
      // then splits the halves into the same permuted contraction order the
      // quant path delivers, which is why Q needs no second permutation.
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        uint32_t kk[4][4];
        const __nv_bfloat16 *krow = kd + (8 * t + g) * HDIM + 32 * wsel;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          *reinterpret_cast<uint4 *>(kk[i]) =
              *reinterpret_cast<const uint4 *>(krow + 8 * i);
        qk[t][0] = qk[t][1] = qk[t][2] = qk[t][3] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t sel = (j & 1) ? 0x7632u : 0x5410u;
          const uint32_t b0 = prmt(kk[0][j >> 1], kk[1][j >> 1], sel);
          const uint32_t b1 = prmt(kk[2][j >> 1], kk[3][j >> 1], sel);
          mma_m16n8k16_a02(qk[t], qa0[j], qa2[j], b0, b1);
        }
      }
    }

    // ---- mask, online softmax. Lane l owns tokens 8t+2*wsel and +1 of query
    // row g, so four lanes cover a row and the reduction is two butterflies.
    // qk_scale is deliberately *not* applied yet; it is folded in below, once per lane pair.
    // windows are BLOCK_N-aligned, so no block starts before lo or
    // overruns hi -- only the causal row limit (qlen > 1) can mask anything,
    // and only on blocks >= itmask.
    if (it >= itmask) {
      const int d = span - (it * BLOCK_N + 2 * wsel);
      const int dq = d - cut;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (8 * t >= dq) qk[t][0] = NEG_INF;
        if (8 * t + 1 >= dq) qk[t][1] = NEG_INF;
      }
    }
    float mloc = fmaxf(qk[0][0], qk[0][1]);
#pragma unroll
    for (int t = 1; t < NT; ++t)
      mloc = fmaxf(mloc, fmaxf(qk[t][0], qk[t][1]));
    // Scaling the reduced max, once per block, keeps m_i in the same units as
    // the exp2 argument, so alpha is a plain subtract. Scaling alpha's argument
    // instead would cost a second multiply here and compute 0 * -inf on the
    // first block, where m_i is still -inf.
    // The -FLT_MAX clamp is for a causal row whose split window is entirely
    // masked: every score is -inf, so the unclamped m_new would be -inf and
    // both alpha and p would evaluate ex2(inf - inf) = NaN, which the split
    // reduce then spreads everywhere. Clamped, alpha = ex2(-inf + FLT_MAX) and
    // p = ex2(-inf) are exactly 0, l_i stays exactly 0, and the epilogue's
    // empty test already handles the rest. A fully-masked row needs its
    // window to start past the row's causal limit, which the host's S >= qlen
    // check rules out when the window is all of [0, S) -- so only the SPLIT
    // body pays the FMNMX.
    float m_new = fmaxf(m_i, qk_scale * rmax(mloc));
    if constexpr (SPLIT) m_new = fmaxf(m_new, -FLT_MAX);
    const float alpha = ex2(m_i - m_new);
    const bool grow = m_new > m_i;
    const bool resc = __any_sync(0xffffffffu, grow);

    uint32_t wf[NB][2];
    // the denominator is accumulated per 16-token block, because the
    // per-block sums are also the P^T operand of the V-mean update.
    float psum[NB];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = 8 * t + 2 * wsel;
      const float p0 = ex2(fmaf(qk[t][0], qk_scale, -m_new));
      const float p1 = ex2(fmaf(qk[t][1], qk_scale, -m_new));
      if (t & 1) psum[t >> 1] += p0 + p1;
      else psum[t >> 1] = p0 + p1;
      // The V scale multiply stays in bf16 (HMUL2).
      // dense blocks have no V scale, so their P goes to the mma
      // fragment unscaled; the branch is warp-uniform.
      __nv_bfloat162 w2 = __float22bfloat162_rn(make_float2(p0, p1));
      if (quant) w2 = __hmul2(w2, s_vs[tok >> 1]);
      wf[t >> 1][t & 1] = *reinterpret_cast<const uint32_t *>(&w2);
    }
    // alpha is uniform across the four lanes of a query row, so scaling and summing commute with the cross-lane
    // reduction. Each lane carries its own partial denominator, and the butterfly happens once, in the epilogue. That
    // keeps two serially dependent shuffles out of the loop's critical path.
    float lsum = psum[0];
    if constexpr (NB == 2) lsum += psum[1];
    l_i = fmaf(l_i, alpha, lsum);
    m_i = m_new;

    // acc columns are queries 2*wsel and 2*wsel+1, not the lane's own query g,
    // so the rescale needs those queries' alpha -- and alpha was reduced along
    // g, so it has to come from lanes 4*(2*wsel) and 4*(2*wsel)+4. `resc` is
    // warp-uniform, so the shuffles are safe inside the branch.
    if (resc) {
      const float aa = __shfl_sync(0xffffffffu, alpha, 8 * wsel);
      const float ab = __shfl_sync(0xffffffffu, alpha, 8 * wsel + 4);
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          acc[q][p][0] *= aa;
          acc[q][p][1] *= ab;
          acc[q][p][2] *= aa;
          acc[q][p][3] *= ab;
        }
    }

    if (quant) {
    // the lane's permuted vmu halfword pair 4g+q of each of this
    // stage's blocks (8 B at word 2g), issued in front of the PV so the L2 hit
    // is covered without holding four registers across the softmax.
    uint32_t x0[2], x1[2];
    {
      const uint32_t *vrec = mean_g + static_cast<size_t>(qb) * REC_U32;
      ldg64(vrec + REC_VMU + 2 * g, x0[0], x1[0]);
      if constexpr (NB == 2) {
        ldg64(vrec + REC_U32 + REC_VMU + 2 * g, x0[1], x1[1]);
      } else {
        x0[1] = x1[1] = 0u;
      }
      qb += NB;
    }
    // ---- PV (quant, SEALKV-V2). ONE ldmatrix.x4.trans per 16-token block: matrix
    // j = (group j&1, token half j>>1), so lane (g, wsel) gets
    //   V[0] = group 0 of tokens (2wsel, 2wsel+1)  -> dims 4g.. (q=0) and 32+4g.. (q=1)
    //   V[1] = group 1 of the same pair            -> dims 64+4g.. (q=2), 96+4g.. (q=3)
    //   V[2], V[3] = the same two groups of tokens (8+2wsel, +1)
    // The XOR in each row address matches the staged group permutation, so each
    // of the four matrix phases covers all 32 banks without conflict. A register is
    // [tokA.byte_lo | tokA.byte_hi | tokB.byte_lo | tokB.byte_hi]; one shuffle per
    // register brings the continuation bytes, one PRMT crosses them for column 7, and two
    // more build the (own, cont) 16-bit window pairs that feed four lookups each. The dim
    // -> (lane, register) map is identical to K4V4's, so wf / s_vs / the V-mean mma / the
    // epilogue below are untouched.
    // The V-mean P operand is built here, before the PV rather than with the V-mean term below. ps[] depends only on
    // psum[] and vms, both ready when the softmax loop ends, so placing it ahead of the PV lets the PV's 128 lookups
    // cover its latency.
    float ps[2];
#pragma unroll
    for (int m = 0; m < NB; ++m) {
      float v = psum[m];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      // NB == 1 keeps the raw record word (vmus is its high half already).
      ps[m] = v * bf16hi_f32((NB == 2 && m == 0) ? (vms << 16) : vms);
    }
    if constexpr (NB == 1) ps[1] = 0.f;
    const uint32_t bmask = (wsel < 2) ? 0xFFFFFFFFu : 0u;
    const uint32_t vmask = (wsel == 0) ? 0x000F000Fu : 0u;
    const uint32_t vmag =
        (wsel == 0) ? 0x43004300u : ((wsel == 1) ? 0xC308C308u : 0u);
    const uint32_t pb = pack_bf16x2(ps[0], ps[1]) & bmask;
    const int vtrow = (lane & 7) + 8 * (lane >> 4);
    const int vgroup = ((lane >> 3) & 1) ^ ((vtrow >> 2) & 1);
    const uint32_t vbase = smem_u32(s_vc + vtrow * 8 + vgroup * 4);
#pragma unroll
    for (int m = 0; m < NB; ++m) {
      uint32_t V[4];
      ldmatrix_at<16 * VWORD * 4, 0, 0, NB>(vbase, m, V);
      uint32_t N4[4], WA[4], WB[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) N4[i] = __shfl_sync(0xffffffffu, V[i], nsrc);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t cont = prmt(N4[i], N4[i ^ 1], selc);
        // Interleave own/continuation bytes so each 16-bit half IS a trellis window:
        // bits 0..15 = (logical byte c, c+1) and bits 16..31 = (byte c+8, c+9).
        WA[i] = prmt(V[i], cont, 0x5140u);   // token A: (own.b0, cont.b0, own.b1, cont.b1)
        WB[i] = prmt(V[i], cont, 0x7362u);   // token B: (own.b2, cont.b2, own.b3, cont.b3)
      }
      pv_tiles<0, 8>(acc, WA, WB, wf[m][0], wf[m][1], lane4);
    }
    // V-mean term: out[n][d] += sum_b P_b[n] * vmu_hat_b[d], with P_b[n] = vmus_b * sum_{t in b} p_t[n], as eight
    // m16n8k8 mmas (one per acc tile). The A rows come from the permuted vmu halfwords loaded at the top of the stage,
    // interleaved by PRMT so block 0 is the low half and block 1 the high half. wsel == 1 lanes hold -136 and wsel >= 2
    // lanes hold zero (vmask / vmag); B is the same bf16 (P_0, P_1) pair for wsel < 2. The tile receives
    // sum_b (u_b - 8) P_b, with the 128s cancelled exactly (same bf16 P, fp32 accumulate).
    {
      uint32_t W[4];
      W[0] = prmt(x0[0], x0[1], 0x5410u);
      W[1] = prmt(x0[0], x0[1], 0x7632u);
      W[2] = prmt(x1[0], x1[1], 0x5410u);
      W[3] = prmt(x1[0], x1[1], 0x7632u);
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
          const uint32_t a0 = lop3_and_or(W[q] >> (8 * pr), vmask, vmag);
          const uint32_t a1 = lop3_and_or(W[q] >> (8 * pr + 4), vmask, vmag);
          mma_m16n8k8(acc[q][pr], a0, a1, pb);
        }
    }
    } else {
      // ---- PV (dense). V feeds the mma A fragment straight from global.
      // global. For 16-token block m the lane's A fragment is
      //   a0/a1 = dims d0, d0+1 of tokens 16m + 2*wsel, +1
      //   a2/a3 = dims d0, d0+1 of tokens 16m + 2*wsel + 8, +9
      // with d0 = 32q + 8e + (codd ? 0 : 4) + 2*pr -- so per (m, q) the lane
      // reads dims [d0(pr=0), d0+3] of four token rows as four 8 B loads, and
      // across the warp each (q, token-slot) instruction covers a contiguous,
      // fully-used 64 B run of 8 lanes per token row: coalesced. One prmt per
      // fragment register interleaves the two token rows, exactly as the Q
      // prologue does.
      // Little-endian parity: an even column holds the word's LOW nibbles, so codd carries the +4. This matches the
      // epilogue dbase and the quant PV dim map.
      const int vdb = 8 * e + (codd ? 4 : 0);
#pragma unroll
      for (int m = 0; m < NB; ++m) {
        const __nv_bfloat16 *vt0 = vd + (16 * m + 2 * wsel) * HDIM + vdb;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint2 tA = *reinterpret_cast<const uint2 *>(vt0 + 32 * q);
          const uint2 tB =
              *reinterpret_cast<const uint2 *>(vt0 + 32 * q + HDIM);
          const uint2 tC =
              *reinterpret_cast<const uint2 *>(vt0 + 32 * q + 8 * HDIM);
          const uint2 tD =
              *reinterpret_cast<const uint2 *>(vt0 + 32 * q + 9 * HDIM);
          const uint32_t a0 = prmt(tA.x, tB.x, 0x5410u);
          const uint32_t a1 = prmt(tA.x, tB.x, 0x7632u);
          const uint32_t a2 = prmt(tC.x, tD.x, 0x5410u);
          const uint32_t a3 = prmt(tC.x, tD.x, 0x7632u);
          const uint32_t b0 = prmt(tA.y, tB.y, 0x5410u);
          const uint32_t b1 = prmt(tA.y, tB.y, 0x7632u);
          const uint32_t b2 = prmt(tC.y, tD.y, 0x5410u);
          const uint32_t b3 = prmt(tC.y, tD.y, 0x7632u);
          mma_m16n8k16(acc[q][0], a0, a1, a2, a3, wf[m][0], wf[m][1]);
          mma_m16n8k16(acc[q][1], b0, b1, b2, b3, wf[m][0], wf[m][1]);
        }
      }
    }
  }

  // ---- epilogue. The lane now owns two adjacent head dims, `dbase + 2*pr` and
  // +1, for the two queries 2*wsel and 2*wsel+1 -- but the softmax denominator
  // was reduced along `g`, so a query's l_i has to be fetched from lane 4*query.
  // Every lane holds live dims, so no lane may leave before the shuffles.
  l_i = rsum(l_i);
  const bool empty = (l_i == 0.f);
  const float inv = empty ? 1.f : (1.f / l_i);
  const int qa = 2 * wsel;
  const float ia = __shfl_sync(0xffffffffu, inv, 4 * qa);
  const float ib = __shfl_sync(0xffffffffu, inv, 4 * qa + 4);
  // Little-endian parity flip: an even column holds the word's LOW nibbles
  // (dims 8w+0..3), so `codd` carries the +4 that v1 gave to `!codd`.
  const int dbase = 8 * e + (codd ? 4 : 0);

  // Piece bookkeeping (see the schedule comment). A whole (b, h) goes straight to O; a partial segment lands in this
  // warp's piece slot, and the warp holding the (b, h)'s last piece publishes the merge geometry. All of it is
  // warp-uniform.
  bool direct = !SPLIT;
  int slot = 0, segcost = 1;
  if constexpr (SPLIT) {
    const Seg sg = locate<BLOCK_N>(SeqLens, SlotMap, S_host, B, Hkv, lane, wcur);
    const SegWin sw = seg_window<BLOCK_N>(sg, wend);
    segcost = sw.segcost;
    direct = (sw.s == 0) && (sw.seglen == sg.nst);
    slot = 2 * w + ((wcur != w * Rw) ? 1 : 0);
    if (sw.last && lane == 0) {
      const int w0 = sg.pre / Rw;
      *reinterpret_cast<int4 *>(PTab + 4 * (sg.b * Hkv + sg.h)) =
          make_int4(w0, w - w0 + 1, (w0 * Rw < sg.pre) ? 1 : 0, 0);
    }
  }
  if (!direct && wsel == 0 && g < R)
    Lse[static_cast<size_t>(slot) * R + g] = empty ? NEG_INF : m_i + lg2(l_i);

#pragma unroll
  for (int x = 0; x < 2; ++x) {
    const int qq = qa + x;
    if (qq >= R) break;
    const float sc = x ? ib : ia;
    // Direct scheduling has w == b*Hkv+h. Flatten before widening so
    // b/h need not stay live across decode merely to address output.
    const size_t row = SPLIT ? size_t(b) * HR + (h * R + qq)
                             : size_t(w) * R + qq;
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int pr = 0; pr < 2; ++pr) {
        const int d0 = 32 * q + dbase + 2 * pr;
        const float u = acc[q][pr][x] * sc, v = acc[q][pr][2 + x] * sc;
        if (direct)
          *reinterpret_cast<__nv_bfloat162 *>(O + row * HDIM + d0) =
              __floats2bfloat162_rn(u, v);
        else
          *reinterpret_cast<float2 *>(
              Op + (static_cast<size_t>(slot) * R + qq) * HDIM + d0) =
              make_float2(u, v);
      }
  }

  if constexpr (SPLIT) {
    wcur += segcost;
    // The next segment's prologue refills the stage slots the trailing
    // (empty, but in flight) groups of this one still target.
    cp_async_wait<0>();
    __syncwarp();
  }
  } while (SPLIT && wcur < wend);
}

// merge the pieces of every (b, h) row whose PTab says np > 1. One
// warp per query row, lane l holding dims 4l..4l+3; online in log2 space, as
// the kernel's Lse is m_i + lg2(l_i).
__global__ void sealkv_reduce_kernel(const float *__restrict__ Op,
                                     const float *__restrict__ Lse,
                                     const int *__restrict__ PTab,
                                     __nv_bfloat16 *__restrict__ O, int rows,
                                     int Hkv, int R,
                                     const int *__restrict__ SeqLens,
                                     int S_host,
                                     const int *__restrict__ SlotMap) {
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int HR = Hkv * R;
  const int b = r / HR, rem = r - b * HR, h = rem / R, g = rem - h * R;
  // A zero-length sequence owns no stage, so nobody wrote its PTab row.
  if (((SeqLens != nullptr) ? __ldg(SeqLens + slot_of(SlotMap, b)) : S_host) <= 0)
    return;
  const int4 pt = *reinterpret_cast<const int4 *>(PTab + 4 * (b * Hkv + h));
  const int w0 = pt.x, np = pt.y, fs = pt.z;
  if (np <= 1) return;  // the owning warp wrote O itself
  float m = NEG_INF, l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int p = 0; p < np; ++p) {
    const int slot = 2 * (w0 + p) + (p == 0 ? fs : 0);
    const float lse = __ldg(Lse + static_cast<size_t>(slot) * R + g);
    if (lse == NEG_INF) continue;  // fully masked piece
    const float mn = fmaxf(m, lse);
    const float sc = exp2f(m - mn), wt = exp2f(lse - mn);
    const float4 v = __ldg(reinterpret_cast<const float4 *>(
                               Op + (static_cast<size_t>(slot) * R + g) * HDIM) +
                           lane);
    acc.x = acc.x * sc + wt * v.x;
    acc.y = acc.y * sc + wt * v.y;
    acc.z = acc.z * sc + wt * v.z;
    acc.w = acc.w * sc + wt * v.w;
    l = l * sc + wt;
    m = mn;
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;
  __nv_bfloat162 *o =
      reinterpret_cast<__nv_bfloat162 *>(O + static_cast<size_t>(r) * HDIM) +
      2 * lane;
  o[0] = __floats2bfloat162_rn(acc.x * inv, acc.y * inv);
  o[1] = __floats2bfloat162_rn(acc.z * inv, acc.w * inv);
}

// Merge for small batches. At B * Hkv << W a (b, h) has many pieces, and the one-warp walk above is a chain of
// dependent loads. Here a block of NW warps owns one query row, and warp w takes a contiguous run of pieces. For each
// run of up to 32, lane i loads piece i's LSE and a warp max gives the run's maximum before any Op read, so the
// accumulation needs no per-piece rescale. The NW partials are merged through shared memory. Same result as the walk
// up to fp32 summation order.
template <int NW>
__global__ void __launch_bounds__(NW * 32)
    sealkv_reduce_wide_kernel(const float *__restrict__ Op,
                              const float *__restrict__ Lse,
                              const int *__restrict__ PTab,
                              __nv_bfloat16 *__restrict__ O, int rows, int Hkv,
                              int R, const int *__restrict__ SeqLens,
                              int S_host, const int *__restrict__ SlotMap) {
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int HR = Hkv * R;
  const int b = r / HR, rem = r - b * HR, h = rem / R, g = rem - h * R;
  // Both early exits are uniform over the block (one row per block).
  if (((SeqLens != nullptr) ? __ldg(SeqLens + slot_of(SlotMap, b)) : S_host) <= 0)
    return;
  const int4 pt = *reinterpret_cast<const int4 *>(PTab + 4 * (b * Hkv + h));
  const int w0 = pt.x, np = pt.y, fs = pt.z;
  if (np <= 1) return;  // the owning warp wrote O itself
  const int per = (np + NW - 1) / NW;
  const int p0 = warp * per, p1 = min(np, p0 + per);
  float m = NEG_INF, l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int c0 = p0; c0 < p1; c0 += 32) {
    const int cn = min(32, p1 - c0);
    float lse = NEG_INF;
    if (lane < cn) {
      const int p = c0 + lane;
      const int slot = 2 * (w0 + p) + (p == 0 ? fs : 0);
      lse = __ldg(Lse + static_cast<size_t>(slot) * R + g);
    }
    float cm = lse;
#pragma unroll
    for (int o = 16; o; o >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, o));
    if (cm == NEG_INF) continue;  // warp-uniform: every piece of the run is masked
    const float mn = fmaxf(m, cm);
    const float sc = exp2f(m - mn);  // 0 while m is still NEG_INF
    acc.x *= sc;
    acc.y *= sc;
    acc.z *= sc;
    acc.w *= sc;
    l *= sc;
    m = mn;
    const float wl = exp2f(lse - m);  // 0 for masked pieces and idle lanes
#pragma unroll 8
    for (int i = 0; i < cn; ++i) {
      const float wt = __shfl_sync(0xffffffffu, wl, i);
      const int p = c0 + i;
      const int slot = 2 * (w0 + p) + (p == 0 ? fs : 0);
      const float4 v = __ldg(reinterpret_cast<const float4 *>(
                                 Op + (static_cast<size_t>(slot) * R + g) * HDIM) +
                             lane);
      acc.x = fmaf(wt, v.x, acc.x);
      acc.y = fmaf(wt, v.y, acc.y);
      acc.z = fmaf(wt, v.z, acc.z);
      acc.w = fmaf(wt, v.w, acc.w);
      l += wt;
    }
  }
  __shared__ float sm_m[NW], sm_l[NW];
  __shared__ float4 sm_a[NW][32];
  if (lane == 0) {
    sm_m[warp] = m;
    sm_l[warp] = l;
  }
  sm_a[warp][lane] = acc;
  __syncthreads();
  if (warp != 0) return;
  float M = NEG_INF;
#pragma unroll
  for (int w = 0; w < NW; ++w) M = fmaxf(M, sm_m[w]);
  float L = 0.f;
  float4 A = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    const float mw = sm_m[w];
    const float s = (mw == NEG_INF) ? 0.f : exp2f(mw - M);
    const float4 a = sm_a[w][lane];
    A.x = fmaf(s, a.x, A.x);
    A.y = fmaf(s, a.y, A.y);
    A.z = fmaf(s, a.z, A.z);
    A.w = fmaf(s, a.w, A.w);
    L = fmaf(s, sm_l[w], L);
  }
  const float inv = L > 0.f ? 1.f / L : 0.f;
  __nv_bfloat162 *o =
      reinterpret_cast<__nv_bfloat162 *>(O + static_cast<size_t>(r) * HDIM) +
      2 * lane;
  o[0] = __floats2bfloat162_rn(A.x * inv, A.y * inv);
  o[1] = __floats2bfloat162_rn(A.z * inv, A.w * inv);
}

}  // namespace

// ------------------------------------------------------------------- launcher

namespace {

constexpr int stage_bytes(int block_n, int nstage, int nwarp) {
  return (block_n == 32 ? stage_u32<32>() : stage_u32<16>()) * 4 * nstage * nwarp;
}
constexpr bool fits(int block_n, int nstage, int nwarp) {
  return LUT_BYTES + stage_bytes(block_n, nstage, nwarp) <= SMEM_CAP;
}

int num_sms() {
  static thread_local int n = 0;
  if (!n) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

template <int BLOCK_N, int NSTAGE, int NWARP, bool SPLIT, bool M16>
void launch(const torch::Tensor &q, const torch::Tensor &kh,
            const torch::Tensor &vh, const torch::Tensor &kc,
            const torch::Tensor &ks, const torch::Tensor &vc,
            const torch::Tensor &vs, const torch::Tensor &kt,
            const torch::Tensor &vt, const torch::Tensor &mean,
            const torch::Tensor &lut,
            torch::Tensor &out, float *op, float *lse, int *ptab,
            float qk_scale, int B, int Hkv, int R, int qlen, int S,
            int SM_alloc, bool reduce, const int *seq_lens,
            const int *slot_map) {
  static_assert(fits(BLOCK_N, NSTAGE, NWARP), "stage + codebook exceed shared");
  // Dense blocks must lie in one segment. Segment boundaries are multiples of 32 (the host checks S % 32 == 0), so
  // BLOCK_N > 32 is not allowed.
  static_assert(BLOCK_N <= 32, "hybrid segments are 32-token aligned");
  static_assert(BLOCK_N == 16 || BLOCK_N == 32, "1 or 2 sealed blocks per stage");
  auto fn = sealkv_decode_kernel<BLOCK_N, NSTAGE, NWARP, SPLIT, M16>;
  constexpr int smem = LUT_BYTES + stage_bytes(BLOCK_N, NSTAGE, NWARP);
  static thread_local bool once = false;
  if (!once) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    once = true;
  }
  // Balanced mode: one block per SM (the codebook alone is 128 KB), NWARP warps each.
  const int nblk = SPLIT ? num_sms() : (B * Hkv + NWARP - 1) / NWARP;
  auto stream = c10::cuda::getCurrentCUDAStream();
  fn<<<dim3(nblk), 32 * NWARP, smem, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(kh.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(vh.data_ptr()),
      reinterpret_cast<const uint32_t *>(kc.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(ks.data_ptr()),
      reinterpret_cast<const uint32_t *>(vc.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(vs.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(kt.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(vt.data_ptr()),
      reinterpret_cast<const uint32_t *>(mean.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(lut.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), op, lse, ptab,
      qk_scale, B, S, SM_alloc, Hkv, R, qlen, seq_lens, slot_map);
  if (SPLIT && reduce) {
    const int rows = B * Hkv * R;
    // Use the wide merge once a row has enough pieces. SEALKV_REDUCE_WIDE=0 keeps the one-warp walk everywhere.
    const char *wide_env = std::getenv("SEALKV_REDUCE_WIDE");
    const bool wide_on = wide_env == nullptr || std::atoi(wide_env) != 0;
    const int per_bh = (num_sms() * NWARP) / std::max(1, B * Hkv);
    auto *o_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (wide_on && per_bh >= 48) {
      sealkv_reduce_wide_kernel<8><<<rows, 256, 0, stream>>>(
          op, lse, ptab, o_ptr, rows, Hkv, R, seq_lens, S, slot_map);
    } else if (wide_on && per_bh >= 24) {
      sealkv_reduce_wide_kernel<4><<<rows, 128, 0, stream>>>(
          op, lse, ptab, o_ptr, rows, Hkv, R, seq_lens, S, slot_map);
    } else if (wide_on && per_bh >= 12) {
      sealkv_reduce_wide_kernel<2><<<rows, 64, 0, stream>>>(
          op, lse, ptab, o_ptr, rows, Hkv, R, seq_lens, S, slot_map);
    } else {
      sealkv_reduce_kernel<<<(rows * 32 + 255) / 256, 256, 0, stream>>>(
          op, lse, ptab, o_ptr, rows, Hkv, R, seq_lens, S, slot_map);
    }
  }
}

}  // namespace

int64_t sealkv_base_ok();

void sealkv_decode(torch::Tensor q, torch::Tensor kh, torch::Tensor vh,
                   torch::Tensor kc, torch::Tensor ks, torch::Tensor vc,
                   torch::Tensor vs, torch::Tensor kt, torch::Tensor vt,
                   torch::Tensor mean, torch::Tensor lut, torch::Tensor out,
                   c10::optional<torch::Tensor> op_,
                   c10::optional<torch::Tensor> lse_,
                   c10::optional<torch::Tensor> ptab_, double sm_scale,
                   bool balanced, bool reduce, int64_t block_n, int64_t nstage,
                   int64_t nwarp, int64_t seqlen,
                   c10::optional<torch::Tensor> seq_lens_,
                   c10::optional<torch::Tensor> slot_map_) {
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bf16");
  TORCH_CHECK(kc.scalar_type() == at::kInt && vc.scalar_type() == at::kInt);
  TORCH_CHECK(ks.scalar_type() == at::kBFloat16 &&
                  vs.scalar_type() == at::kBFloat16,
              "scales must be bf16");
  TORCH_CHECK(kh.scalar_type() == at::kBFloat16 &&
                  vh.scalar_type() == at::kBFloat16 &&
                  kt.scalar_type() == at::kBFloat16 &&
                  vt.scalar_type() == at::kBFloat16,
              "dense head/tail must be bf16");
  TORCH_CHECK(lut.scalar_type() == at::kBFloat16 && lut.numel() == NLUT);
  TORCH_CHECK(q.is_contiguous() && kc.is_contiguous() && ks.is_contiguous() &&
              vc.is_contiguous() && vs.is_contiguous() &&
              kh.is_contiguous() && vh.is_contiguous() &&
              kt.is_contiguous() && vt.is_contiguous() &&
              lut.is_contiguous() && out.is_contiguous());
  TORCH_CHECK(q.dim() == 3 || q.dim() == 4,
              "q must be [B, Hq, D] or [B, Hq, qlen, D]");
  const int B = q.size(0), Hq = q.size(1);
  // With slot_map, the store tensors are indexed by slot (leading dim = slot count); without it, slot == batch row.
  const int Bst = slot_map_.has_value() ? (int)kh.size(0) : B;
  const int qlen = q.dim() == 4 ? (int)q.size(2) : 1;
  const int D = (int)q.size(q.dim() - 1);
  const int Hkv = kc.size(1), SM_alloc = kc.size(2);   // buffer stride (>= valid SM)
  // seqlen>0 => actual context (SM buffer may be larger, graph-safe); else legacy
  // (buffer == valid: S = SM_alloc + 384).
  const int SV = (seqlen > 0) ? (int)seqlen : SM_alloc + HEAD_TOK + TAIL_TOK;
  // The kernel rounds each sequence UP to 32 internally (padding masked), so the
  // only host requirement is that the ALIGNED middle fits the buffer.
  const int S = (SV + 31) & ~31;
  const int SM = S - HEAD_TOK - TAIL_TOK;              // aligned middle length
  TORCH_CHECK(D == HDIM && kc.size(3) == NWORD,
              "SEALKV-K2: K codes must be [B, Hkv, SM_alloc, 8] int32 (2 bits/value)");
  TORCH_CHECK(vc.dim() == 4 && vc.size(3) == VWORD,
              "SEALKV-V2: V codes must be [B, Hkv, SM_alloc, 8] int32 (2 bits/value)");
  TORCH_CHECK(SM_alloc % 32 == 0 && SM >= 0 && SM <= SM_alloc,
              "hybrid needs aligned middle (S+31&~31)-384 in [0, SM_alloc], "
              "SM_alloc %32");
  TORCH_CHECK(kh.dim() == 4 && kh.size(0) == Bst && kh.size(1) == Hkv &&
                  kh.size(2) == HEAD_TOK && kh.size(3) == HDIM &&
                  vh.sizes() == kh.sizes(),
              "k/v head must be [B, Hkv, 128, 128] bf16");
  TORCH_CHECK(kt.dim() == 4 && kt.size(0) == Bst && kt.size(1) == Hkv &&
                  kt.size(2) == TAIL_TOK && kt.size(3) == HDIM &&
                  vt.sizes() == kt.sizes(),
              "k/v tail must be [B, Hkv, 256, 128] bf16");
  TORCH_CHECK(ks.dim() == 3 && ks.size(2) == SM_alloc && vs.sizes() == ks.sizes() &&
                  vc.size(0) == kc.size(0) && vc.size(1) == Hkv &&
                  vc.size(2) == SM_alloc,
              "quant scales must be [B, Hkv, SM_alloc]");
  // Per-block mean records.
  TORCH_CHECK(mean.scalar_type() == at::kInt && mean.is_contiguous(),
              "mean must be contiguous int32");
  TORCH_CHECK(kc.size(0) == Bst && ks.size(0) == Bst, "codes/scales leading dim");
  TORCH_CHECK(mean.dim() == 4 && mean.size(0) == Bst && mean.size(1) == Hkv &&
                  mean.size(2) == SM_alloc / MBLK && mean.size(3) == REC_U32,
              "mean must be [B, Hkv, SM_alloc/16, 36] int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(mean.data_ptr()) % 16 == 0);
  TORCH_CHECK(out.sizes() == q.sizes(), "out must match q's shape");
  const int G = Hq / Hkv;
  TORCH_CHECK(G * Hkv == Hq, "needs Hq % Hkv == 0");
  // R = G * qlen flattened query rows per kv head; qlen > 1 is bottom-right
  // causal (query position p attends tokens <= S - qlen + p).
  const int R = G * qlen;
  TORCH_CHECK(R >= 1 && R <= 16, "needs 1 <= G * qlen <= 16, got ", R);
  TORCH_CHECK(S >= qlen, "causal spec decode needs S >= qlen");
  TORCH_CHECK(R <= 8, "SealKV kernel supports G * qlen <= 8, got ", R);
  const bool m16 = false;
  TORCH_CHECK(sm_scale >= 0.0, "sm_scale must be non-negative");
  // The softmax folds the scale into an FFMA whose other operand is the -inf
  // that marks a masked score, so an exactly-zero scale would turn those into
  // NaN. The smallest normal keeps them at -inf and leaves every real score at
  // zero to within 1e-38, which is what sm_scale == 0 asks for anyway: uniform
  // attention over the valid tokens.
  const float qk = sm_scale == 0.0 ? FLT_MIN
                                   : static_cast<float>(sm_scale) * LOG2E;
  // balanced == false: direct kernel, one warp per (b, h). balanced == true: the flattened-stage schedule (see the note
  // above nst_of), which needs op [2*W, R, 128] / lse [2*W, R] fp32 and ptab [B*Hkv*4] int32, with W = 2 * num_sms *
  // nwarp warps. reduce runs the merge kernel (off only to time the main kernel by itself).
  float *op = op_.has_value() ? op_->data_ptr<float>() : nullptr;
  float *lse = lse_.has_value() ? lse_->data_ptr<float>() : nullptr;
  int *ptab = ptab_.has_value() ? ptab_->data_ptr<int>() : nullptr;
  const bool split = balanced;
  if (split) {
    TORCH_CHECK(op && lse && ptab, "balanced mode needs op/lse/ptab buffers");
    const int64_t W = 2LL * num_sms() * nwarp;
    TORCH_CHECK(op_->numel() >= W * R * HDIM && lse_->numel() >= W * R &&
                    ptab_->numel() >= 4LL * B * Hkv &&
                    op_->scalar_type() == at::kFloat &&
                    lse_->scalar_type() == at::kFloat &&
                    ptab_->scalar_type() == at::kInt && op_->is_contiguous() &&
                    lse_->is_contiguous() && ptab_->is_contiguous(),
                "balanced mode: op/lse/ptab too small or wrong dtype");
  }
  // Per-sequence lengths (device int32[B]). When given, each warp reads its own S from device memory. The host `S`
  // above is then only the upper bound used for split sizing and validation (callers pass seqlen = max context).
  const int *seq_lens = nullptr;
  if (seq_lens_.has_value()) {
    const auto &t = *seq_lens_;
    TORCH_CHECK(t.scalar_type() == at::kInt && t.is_contiguous() &&
                    t.dim() == 1 && t.is_cuda() &&
                    t.size(0) >= (slot_map_.has_value() ? (int64_t)kh.size(0) : B),
                "seq_lens must be a contiguous int32 CUDA tensor of shape [B] "
                "(or [slot count] with slot_map)");
    seq_lens = t.data_ptr<int>();
  }
  // Per-batch-row store slot (device int32[>=B]). seq_lens is then indexed by slot and must cover every slot.
  const int *slot_map = nullptr;
  if (slot_map_.has_value()) {
    const auto &t = *slot_map_;
    TORCH_CHECK(t.scalar_type() == at::kInt && t.is_contiguous() &&
                    t.dim() == 1 && t.size(0) >= B && t.is_cuda(),
                "slot_map must be a contiguous int32 CUDA tensor of shape [>=B]");
    TORCH_CHECK(seq_lens_.has_value(), "slot_map needs device seq_lens (per slot)");
    slot_map = t.data_ptr<int>();
  }

#define CASE_(BN, NS, NW, M)                                                 \
  if (block_n == BN && nstage == NS && nwarp == NW) {                        \
    if (split)                                                               \
      launch<BN, NS, NW, true, M>(q, kh, vh, kc, ks, vc, vs, kt, vt, mean,   \
                                  lut, out, op, lse, ptab, qk, B, Hkv, R,   \
                                  qlen, SV, SM_alloc, reduce, seq_lens, slot_map);     \
    else                                                                     \
      launch<BN, NS, NW, false, M>(q, kh, vh, kc, ks, vc, vs, kt, vt, mean,  \
                                   lut, out, op, lse, ptab, qk, B, Hkv, R,  \
                                   qlen, SV, SM_alloc, reduce, seq_lens, slot_map);    \
    return;                                                                  \
  }
#define CASE(BN, NS, NW) CASE_(BN, NS, NW, false)
#define CASE16(BN, NS, NW) CASE_(BN, NS, NW, true)
  (void)m16;
  // (32, 2, 12) is the default configuration: 12 warps x 2 stages x 2176 B of staging fits beside the 128 KB codebook.
  // The balanced schedule makes warps per SM the only occupancy knob. 13 to 15 warps get the 16-warp register budget
  // by allocation granularity, so they can only spill.
  CASE(32, 2, 12)
#ifndef SEALKV_ONLY_DEFAULT_CFG  // -D for quick experimental builds
  // Staging budget: 232448 - 131072 (codebook) = 101376 B. fits() static_asserts the stage sizes.
  // Warps 13 to 15 are not instantiated. Allocation is granular in 4-warp groups, so they get the 16-warp register budget
  // and can only spill. BLOCK_N = 16 reaches 16 warps without spill, so (16, *, 16) is the occupancy step.
  // The 2176 B stage slot leaves room for a 3-stage pipeline at 12 warps (78.3 KB of the 101.4 KB staging budget).
  CASE(32, 3, 12) CASE(32, 4, 10) CASE(32, 5, 8) CASE(32, 4, 8)
  CASE(16, 2, 16) CASE(16, 3, 16) CASE(16, 4, 16) CASE(16, 6, 12)
  CASE(32, 3, 10) CASE(32, 4, 7) CASE(32, 5, 6)
  CASE(16, 4, 12) CASE(16, 5, 12) CASE(16, 6, 10) CASE(16, 7, 8)
  CASE(32, 3, 8) CASE(32, 2, 8) CASE(32, 2, 11) CASE(32, 3, 7) CASE(32, 3, 6)
  CASE(32, 2, 6) CASE(32, 2, 4) CASE(32, 4, 4)
  CASE(16, 2, 12) CASE(16, 3, 12) CASE(16, 4, 10)
  CASE(16, 2, 8) CASE(16, 3, 8) CASE(16, 4, 8)
#endif
#undef CASE
#undef CASE16
#undef CASE_
  TORCH_CHECK(false, "no instantiation for BLOCK_N=", block_n,
              " NSTAGE=", nstage, " NWARP=", nwarp);
}

namespace {
__global__ void smem_base_probe(unsigned *out) {
  extern __shared__ unsigned sm[];
  if (threadIdx.x == 0) out[0] = (unsigned)__cvta_generic_to_shared(sm);
}
}  // namespace

// The three-instruction lookup bakes the shared window's start into the LDS
// immediate, so the host asserts it once instead of paying an add per lookup.
int64_t sealkv_base_ok() {
  auto opt = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto t = torch::zeros({1}, opt);
  cudaFuncSetAttribute(smem_base_probe,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, LUT_BYTES);
  smem_base_probe<<<1, 32, LUT_BYTES, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<unsigned *>(t.data_ptr()));
  return t.cpu().item<int32_t>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sealkv_decode", &sealkv_decode,
        "SealKV (RHT + INT4 block mean + CPTC-4) hybrid GQA decode (CUDA)");
  m.def("sealkv_base_ok", &sealkv_base_ok, "start of the dynamic shared window");
}
