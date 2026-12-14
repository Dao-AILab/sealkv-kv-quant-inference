#include "packed_kv.h"

// Each thread consumes eight neighboring dimensions of one encoded row and writes
// one FP32 checksum. All variants traverse identical rows with identical output traffic.
template <int Bits, bool Value, int Stage>
__global__ void probe(Frame frame, int count, int middle, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int token = i / 16;
    int64_t row = int64_t(token / middle) * frame.sm + token % middle;
    int d = (i % 16) * 8;
    float checksum = 0;
    if constexpr (Stage == 2) {
        frag values = lookup8<Bits, Value>(frame, frame.cb, row, d);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t *record = frame.mean + (row / 16) * 36;
            float mean = mean_scale<Value>(record) * mean_nibble<Value>(record, d + j);
            checksum += float(bf(fmaf(float(values[j]), float((Value ? frame.vs : frame.ks)[row]), mean)));
        }
    } else {
        auto bytes = (Value ? frame.vc : frame.kc) + row * (16 * Bits);
        int b = d * Bits / 8;
        uint32_t word;
        if constexpr (Bits == 4) word = *reinterpret_cast<const uint32_t *>(bytes + b);
        else if constexpr (!Value) word = *reinterpret_cast<const uint16_t *>(bytes + b);
        else word = bytes[byte_position<2, true>(b)] | (bytes[byte_position<2, true>(b + 1)] << 8);
        unsigned extra = bytes[byte_position<Bits, Value>((b + Bits) & (16 * Bits - 1))];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned window = word >> (j * Bits);
            if (j * Bits + 10 > 8 * Bits) window |= extra << (8 * Bits - j * Bits);
            unsigned index = window & 1023;
            if constexpr (Stage == 0) checksum += float(index);
            else checksum += float(frame.cb[index]);
        }
    }
    out[i] = checksum;
}

template <int Bits, bool Value>
static void dispatch(int stage, const Frame &frame, int count, int middle, float *out, hipStream_t stream) {
    int grid = (count + 255) / 256;
    if (stage == 0) probe<Bits, Value, 0><<<grid, 256, 0, stream>>>(frame, count, middle, out);
    if (stage == 1) probe<Bits, Value, 1><<<grid, 256, 0, stream>>>(frame, count, middle, out);
    if (stage == 2) probe<Bits, Value, 2><<<grid, 256, 0, stream>>>(frame, count, middle, out);
}

extern "C" int probe_launch(const uint8_t *codes, const bf *scales, const uint32_t *means,
                            const bf *cb, float *out, int heads, int middle, int capacity,
                            int bits, int value, int stage, hipStream_t stream) {
    Frame f{};
    f.kc = f.vc = codes;
    f.ks = f.vs = scales;
    f.cb = cb;
    f.mean = means;
    f.sm = capacity;
    int count = heads * middle * 16;
    if (bits == 2 && value) dispatch<2, true>(stage, f, count, middle, out, stream);
    if (bits == 2 && !value) dispatch<2, false>(stage, f, count, middle, out, stream);
    if (bits == 4 && value) dispatch<4, true>(stage, f, count, middle, out, stream);
    if (bits == 4 && !value) dispatch<4, false>(stage, f, count, middle, out, stream);
    return hipGetLastError();
}
