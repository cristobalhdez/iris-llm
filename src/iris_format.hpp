#pragma once
// IRIS binary model format v1 (own format) + Q8_0-compatible 8-bit blocks + fp16 helpers.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include <cstdio>

namespace iris {

static constexpr char IRIS_MAGIC[4] = {'I','R','I','S'};
// v2: adds Q3_AFFINE_G128 (3.25 bpw) for opt-in FWHT-rotated MLP gate/up weights.
// v1 files remain fully loadable (loaders accept both version 1 and 2).
static constexpr uint32_t IRIS_VERSION = 2;
static constexpr uint32_t Q8_BLOCK = 32;
static constexpr uint32_t Q4_GROUP = 128;
static constexpr uint32_t Q3_GROUP = 128;

enum class DType : uint32_t { F32 = 0, Q8_0 = 1, Q4_AFFINE_G128 = 2, U16 = 4, Q3_AFFINE_G128 = 5 };

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;        // fp16 scale
    int8_t qs[32];     // int8 values
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");

#pragma pack(push, 1)
struct BlockQ4AffineG128 {
    uint16_t s;        // fp16 scale
    uint16_t m;        // fp16 min/bias
    uint8_t qs[64];    // 128 4-bit nibbles, K16-interleaved packing (see pack_q4_u128)
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4AffineG128) == 68, "Q4 affine G128 block must be 68 bytes");

// ---- fp16 conversion (round-to-nearest-even) ----
inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -25) return (uint16_t)sign;
        uint32_t m = 0x800000u | mant;
        int32_t total_shift = 13 + (-14 - exp); // 14..24
        uint32_t k = m >> total_shift;
        uint32_t rem = m & ((1u << total_shift) - 1u);
        uint32_t half = 1u << (total_shift - 1u);
        if (rem > half || (rem == half && (k & 1u))) k++;
        return (uint16_t)(sign | k); // k may roll into smallest normal
    }
    uint32_t h_exp = (uint32_t)(exp + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x400u) { h_mant = 0; h_exp++; if (h_exp >= 0x1F) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_mant);
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) { float f; std::memcpy(&f, &sign, 4); return f; }
        float v = std::ldexp((float)mant, -24);
        return sign ? -v : v;
    }
    if (exp == 31) {
        uint32_t x = sign | 0x7F800000u | (mant << 13);
        float f; std::memcpy(&f, &x, 4); return f;
    }
    uint32_t x = sign | ((exp + 112u) << 23) | (mant << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}

// ---- Q8_0-compatible block quantization (matches llama.cpp quantize_row_q8_0_ref) ----
inline void quantize_q8_0_row(const float* x, size_t n, std::vector<BlockQ8_0>& out) {
    if (n % Q8_BLOCK != 0) throw std::runtime_error("q8_0 row length not multiple of 32");
    size_t nb = n / Q8_BLOCK;
    size_t base = out.size();
    out.resize(base + nb);
    for (size_t i = 0; i < nb; ++i) {
        const float* v = x + i * Q8_BLOCK;
        float amax = 0.0f;
        for (int j = 0; j < (int)Q8_BLOCK; ++j) {
            float fv = std::isfinite(v[j]) ? v[j] : 0.0f;
            float a = fv < 0 ? -fv : fv;
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        if (!std::isfinite(d) || d < 0.0f) d = 0.0f;
        if (d > 65504.0f) d = 65504.0f;
        uint16_t db = f32_to_fp16(d);
        float d_used = fp16_to_f32(db);
        if (!std::isfinite(d_used) || d_used <= 0.0f) { db = 0; d_used = 0.0f; }
        float id = (d_used > 0.0f) ? (1.0f / d_used) : 0.0f;
        if (!std::isfinite(id)) id = 0.0f;
        BlockQ8_0& blk = out[base + i];
        blk.d = db;
        for (int j = 0; j < (int)Q8_BLOCK; ++j) {
            float fv = std::isfinite(v[j]) ? v[j] : 0.0f;
            float q = fv * id;
            if (!std::isfinite(q)) q = 0.0f;
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            int ri = (int)std::round(q); // roundf: half away from zero
            if (ri > 127) ri = 127;
            if (ri < -127) ri = -127;
            blk.qs[j] = (int8_t)ri;
        }
    }
}

inline void dequantize_q8_0_row(const BlockQ8_0* blocks, size_t nb, float* out) {
    for (size_t i = 0; i < nb; ++i) {
        float d = fp16_to_f32(blocks[i].d);
        for (int j = 0; j < (int)Q8_BLOCK; ++j) out[i * Q8_BLOCK + j] = d * (float)blocks[i].qs[j];
    }
}

inline float round_even_f32(float x) {
    float r = std::floor(x);
    float diff = x - r;
    if (diff > 0.5f) return r + 1.0f;
    if (diff == 0.5f && std::fmod(r, 2.0f) != 0.0f) return r + 1.0f;
    return r;
}
inline float div_rn_f32(float a, float b) { return (float)((double)a / (double)b); }

// Pack 128 nibble values u[0..127] (each 0..15) into 64 bytes:
// per K16 sub-block k: bytes0..3 = u[k+0..3] | u[k+4..7]<<4, bytes4..7 = u[k+8..11] | u[k+12..15]<<4.
inline void pack_q4_nibbles128(const uint8_t* u, uint8_t* out64) {
    for (int k = 0; k < 8; ++k) {
        const uint8_t* q = u + k * 16;
        uint8_t* o = out64 + k * 8;
        for (int b = 0; b < 4; ++b) {
            o[b] = (uint8_t)((q[b] & 0xFu) | ((q[b + 4] & 0xFu) << 4));
            o[4 + b] = (uint8_t)((q[b + 8] & 0xFu) | ((q[b + 12] & 0xFu) << 4));
        }
    }
}
inline void unpack_q4_nibbles128(const uint8_t* in64, uint8_t* u128) {
    for (int k = 0; k < 8; ++k) {
        const uint8_t* i = in64 + k * 8;
        uint8_t* q = u128 + k * 16;
        for (int b = 0; b < 4; ++b) {
            q[b] = i[b] & 0xFu;
            q[b + 4] = (i[b] >> 4) & 0xFu;
            q[b + 8] = i[4 + b] & 0xFu;
            q[b + 12] = (i[4 + b] >> 4) & 0xFu;
        }
    }
}

inline void quantize_q4_affine_g128_row(const float* x, size_t n, std::vector<BlockQ4AffineG128>& out) {
    if (n % Q4_GROUP != 0) throw std::runtime_error("q4 affine row length not multiple of 128");
    size_t ng = n / Q4_GROUP;
    size_t base = out.size();
    out.resize(base + ng);
    uint8_t u[128];
    for (size_t g = 0; g < ng; ++g) {
        const float* v = x + g * Q4_GROUP;
        float f0 = std::isfinite(v[0]) ? v[0] : 0.0f;
        float mn = f0, mx = f0;
        for (int j = 1; j < (int)Q4_GROUP; ++j) {
            float fv = std::isfinite(v[j]) ? v[j] : 0.0f;
            if (fv < mn) mn = fv;
            if (fv > mx) mx = fv;
        }
        double s_d = ((double)mx - (double)mn) / 15.0;
        float s_raw = (!std::isfinite(s_d) || s_d <= 0.0) ? 0.0f : (float)std::min(s_d, 65504.0);
        float m_raw = !std::isfinite(mn) ? 0.0f : std::max(-65504.0f, std::min(65504.0f, mn));
        uint16_t sb = f32_to_fp16(s_raw);
        uint16_t mb = f32_to_fp16(m_raw);
        float s_used = fp16_to_f32(sb);
        float m_used = fp16_to_f32(mb);
        if (!std::isfinite(s_used) || s_used < 0.0f) { sb = 0; s_used = 0.0f; }
        if (!std::isfinite(m_used)) { mb = 0; m_used = 0.0f; }
        BlockQ4AffineG128& blk = out[base + g];
        blk.s = sb;
        blk.m = mb;
        const bool scale_ok = std::isfinite(s_used) && s_used > 0.0f && std::isfinite(m_used);
        for (int j = 0; j < (int)Q4_GROUP; ++j) {
            int q = 0;
            if (scale_ok) {
                float fv = std::isfinite(v[j]) ? v[j] : 0.0f;
                float val = round_even_f32(div_rn_f32(fv - m_used, s_used));
                if (!std::isfinite(val)) val = 0.0f;
                if (val < 0.0f) val = 0.0f;
                if (val > 15.0f) val = 15.0f;
                q = (int)val;
            }
            u[j] = (uint8_t)q;
        }
        pack_q4_nibbles128(u, blk.qs);
    }
}

inline void dequantize_q4_affine_g128_row(const BlockQ4AffineG128* blocks, size_t ng, float* out) {
    uint8_t u[128];
    for (size_t g = 0; g < ng; ++g) {
        float s = fp16_to_f32(blocks[g].s);
        float m = fp16_to_f32(blocks[g].m);
        unpack_q4_nibbles128(blocks[g].qs, u);
        for (int j = 0; j < (int)Q4_GROUP; ++j) out[g * Q4_GROUP + j] = s * (float)u[j] + m;
    }
}

// ---- Q3_AFFINE_G128 (IRIS v2): 52 B per 128-weight block = 3.25 bpw ----
// Layout: fp16 s (scale) + fp16 m (min/bias) + 48 B packed 3-bit weights (0..7).
// Packing: contiguous 3-bit little-endian bitstream; block-local weight v occupies
// bit offset 3*v, spanning data bytes 4..51. Word w (4-byte LE) covers bits 32w..32w+31,
// so the 128 values fill exactly 12 words / 48 bytes. A value straddles two words only
// at bit offsets 30 and 31 of a word (values v with 3v % 32 in {30,31}); the shader
// unpack mirrors this exactly (matmul_q3.comp reads the same straddle rule).
#pragma pack(push, 1)
struct BlockQ3AffineG128 {
    uint16_t s;        // fp16 scale
    uint16_t m;        // fp16 min/bias
    uint8_t qs[48];    // 128 3-bit weights, contiguous LE bitstream (see pack_q3_u128)
};
#pragma pack(pop)
static_assert(sizeof(BlockQ3AffineG128) == 52, "Q3 affine G128 block must be 52 bytes");

// Pack 128 3-bit values u[0..127] (each 0..7) into 48 bytes: value v at bit 3*v.
inline void pack_q3_u128(const uint8_t* u, uint8_t* out48) {
    uint32_t w[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    for (int v = 0; v < 128; ++v) {
        uint32_t bit = (uint32_t)v * 3u;
        uint32_t k = bit >> 5;
        uint32_t sh = bit & 31u;
        w[k] |= (uint32_t)(u[v] & 7u) << sh;
        if (sh >= 30u) w[k + 1] |= (uint32_t)(u[v] & 7u) >> (32u - sh);
    }
    std::memcpy(out48, w, 48);
}
inline void unpack_q3_u128(const uint8_t* in48, uint8_t* u128) {
    uint32_t w[12];
    std::memcpy(w, in48, 48); // host is little-endian; avoids alignment/aliasing UB
    for (int v = 0; v < 128; ++v) {
        uint32_t bit = (uint32_t)v * 3u;
        uint32_t k = bit >> 5;
        uint32_t sh = bit & 31u;
        uint32_t val = w[k] >> sh;
        if (sh >= 30u) val |= w[k + 1] << (32u - sh);
        u128[v] = (uint8_t)(val & 7u);
    }
}

inline void quantize_q3_affine_g128_row(const float* x, size_t n, std::vector<BlockQ3AffineG128>& out) {
    if (n % Q3_GROUP != 0) throw std::runtime_error("q3 affine row length not multiple of 128");
    size_t ng = n / Q3_GROUP;
    size_t base = out.size();
    out.resize(base + ng);
    uint8_t u[128];
    for (size_t g = 0; g < ng; ++g) {
        const float* v = x + g * Q3_GROUP;
        float f0 = std::isfinite(v[0]) ? v[0] : 0.0f;
        float mn = f0, mx = f0;
        for (int j = 1; j < (int)Q3_GROUP; ++j) {
            float fv = std::isfinite(v[j]) ? v[j] : 0.0f;
            if (fv < mn) mn = fv;
            if (fv > mx) mx = fv;
        }
        double s_d = ((double)mx - (double)mn) / 7.0;
        float s_raw = (!std::isfinite(s_d) || s_d <= 0.0) ? 0.0f : (float)std::min(s_d, 65504.0);
        float m_raw = !std::isfinite(mn) ? 0.0f : std::max(-65504.0f, std::min(65504.0f, mn));
        uint16_t sb = f32_to_fp16(s_raw);
        uint16_t mb = f32_to_fp16(m_raw);
        float s_used = fp16_to_f32(sb);
        float m_used = fp16_to_f32(mb);
        if (!std::isfinite(s_used) || s_used < 0.0f) { sb = 0; s_used = 0.0f; }
        if (!std::isfinite(m_used)) { mb = 0; m_used = 0.0f; }
        BlockQ3AffineG128& blk = out[base + g];
        blk.s = sb;
        blk.m = mb;
        const bool scale_ok = std::isfinite(s_used) && s_used > 0.0f && std::isfinite(m_used);
        for (int j = 0; j < (int)Q3_GROUP; ++j) {
            int q = 0;
            if (scale_ok) {
                float fv = std::isfinite(v[j]) ? v[j] : 0.0f;
                float val = round_even_f32(div_rn_f32(fv - m_used, s_used));
                if (!std::isfinite(val)) val = 0.0f;
                if (val < 0.0f) val = 0.0f;
                if (val > 7.0f) val = 7.0f;
                q = (int)val;
            }
            u[j] = (uint8_t)q;
        }
        pack_q3_u128(u, blk.qs);
    }
}

inline void dequantize_q3_affine_g128_row(const BlockQ3AffineG128* blocks, size_t ng, float* out) {
    uint8_t u[128];
    for (size_t g = 0; g < ng; ++g) {
        float s = fp16_to_f32(blocks[g].s);
        float m = fp16_to_f32(blocks[g].m);
        unpack_q3_u128(blocks[g].qs, u);
        for (int j = 0; j < (int)Q3_GROUP; ++j) out[g * Q3_GROUP + j] = s * (float)u[j] + m;
    }
}

// ---- Paired exact block-128 FWHT rotation (Walsh-Hadamard) ----
// Stage order matches the GPU butterfly in src/shaders/fwht_g128.glsl bit-for-bit:
// in-register stages first (offsets 1,2 on 4-wide lanes), then cross-lane stages
// (offsets 4..64), each computing a+b and a-b in fp32. Apply per 128-element block.
//
// Scales are a cancellation PAIR, both exact powers of two (mantissa untouched):
//   weight side:   x' = (H128 x) * FWHT_SCALE_W (2^-3)   [quantizer, CPU]
//   activation:    x' = (H128 x) * FWHT_SCALE_A (2^-4)   [fwht_quantize_q4_act, GPU]
// so y = (W * H/8) * (H/16) x = W * (H^2 / 128) x = W x EXACTLY in real arithmetic —
// the runtime activation rotation cancels the quantized weight rotation with no
// residual factor (a single 1/8 scale on both sides would leave a spurious 2x,
// since 0.125^2 * 128 = 2, and the true orthonormal 1/sqrt(128) is not a power of
// two). The unscaled butterfly squared is exactly H^2 = 128 * I on dyadic inputs.
inline constexpr float FWHT_SCALE_W = 0.125f;  // weight-side rotation scale (2^-3)
inline constexpr float FWHT_SCALE_A = 0.0625f; // activation-side rotation scale (2^-4)

// Unscaled 7-stage butterfly: a <- H128 a (exact on dyadic inputs).
inline void fwht_butterfly128_f32(float* a) {
    // stage offset 1: pairs (0,1) (2,3) (4,5) ... inside each 4-lane register quad
    for (int i = 0; i < 128; i += 2) {
        float t0 = a[i] + a[i + 1];
        float t1 = a[i] - a[i + 1];
        a[i] = t0; a[i + 1] = t1;
    }
    // stage offset 2: pairs (0,2) (1,3) ... inside each 4-lane register quad
    for (int b = 0; b < 128; b += 4) {
        for (int i = b; i < b + 2; ++i) {
            float t0 = a[i] + a[i + 2];
            float t1 = a[i] - a[i + 2];
            a[i] = t0; a[i + 2] = t1;
        }
    }
    // cross-lane stages: offsets 4, 8, 16, 32, 64
    for (int off = 4; off < 128; off <<= 1) {
        for (int b = 0; b < 128; b += 2 * off) {
            for (int i = b; i < b + off; ++i) {
                float t0 = a[i] + a[i + off];
                float t1 = a[i] - a[i + off];
                a[i] = t0; a[i + off] = t1;
            }
        }
    }
}

inline void fwht_rotate128_f32(float* a, float scale) {
    fwht_butterfly128_f32(a);
    // caller-supplied exact power-of-two scale (see FWHT_SCALE_W / FWHT_SCALE_A)
    for (int i = 0; i < 128; ++i) a[i] *= scale;
}

inline bool q3_format_selftest_quiet() {
    // 1) 3-bit pack/unpack roundtrip (all patterns)
    uint8_t u[128], u2[128], p[48];
    for (int i = 0; i < 128; ++i) u[i] = (uint8_t)((i * 5 + 2) % 8);
    pack_q3_u128(u, p);
    unpack_q3_u128(p, u2);
    for (int i = 0; i < 128; ++i) if (u[i] != u2[i]) return false;
    for (int i = 0; i < 128; ++i) u[i] = 7u; // boundary: all max codes
    pack_q3_u128(u, p);
    unpack_q3_u128(p, u2);
    for (int i = 0; i < 128; ++i) if (u2[i] != 7u) return false;
    for (int i = 0; i < 128; ++i) u[i] = (uint8_t)((i % 3) ? 0u : 7u); // straddle stress
    pack_q3_u128(u, p);
    unpack_q3_u128(p, u2);
    for (int i = 0; i < 128; ++i) if (u[i] != u2[i]) return false;
    // 2) deterministic rows: zero, constant, extremes, negative-min, sine, exact linear
    std::vector<float> rows(128 * 6);
    for (int i = 0; i < 128; ++i) {
        rows[0 * 128 + i] = 0.0f;
        rows[1 * 128 + i] = -2.0f;
        rows[2 * 128 + i] = (i & 1) ? 100.0f : -100.0f;
        rows[3 * 128 + i] = (i == 0) ? -1.5f : ((i == 1) ? 2.5f : 0.1f * i - 5.0f);
        rows[4 * 128 + i] = std::sin((float)i * 0.37f) * 4.0f + 0.25f;
        rows[5 * 128 + i] = (float)(i % 8) * 0.25f; // s=0.25 exact f16, m=0, u=i%8 exact
    }
    std::vector<BlockQ3AffineG128> q;
    quantize_q3_affine_g128_row(rows.data(), rows.size(), q);
    if (q.size() != 6) return false;
    std::vector<float> deq(rows.size());
    dequantize_q3_affine_g128_row(q.data(), q.size(), deq.data());
    if (q[0].s != 0 || q[0].m != 0) return false;
    for (int i = 0; i < 128; ++i) if (deq[0 * 128 + i] != 0.0f) return false;
    if (q[1].s != 0 || q[1].m != f32_to_fp16(-2.0f)) return false;
    for (int i = 0; i < 128; ++i) if (deq[128 + i] != -2.0f) return false;
    for (int i = 0; i < 128; ++i) {
        uint32_t gb, rb; std::memcpy(&gb, &deq[5 * 128 + i], 4); std::memcpy(&rb, &rows[5 * 128 + i], 4);
        if (gb != rb) return false;
    }
    uint8_t ux[128];
    unpack_q3_u128(q[2].qs, ux);
    for (int i = 0; i < 128; ++i) if (((i & 1) ? ux[i] != 7 : ux[i] != 0)) return false;
    unpack_q3_u128(q[3].qs, ux);
    int imin = 0, imax = 0;
    for (int i = 1; i < 128; ++i) {
        if (rows[3 * 128 + i] < rows[3 * 128 + imin]) imin = i;
        if (rows[3 * 128 + i] > rows[3 * 128 + imax]) imax = i;
    }
    if (ux[imin] != 0 || ux[imax] != 7) return false;
    for (int r : {3, 4}) for (int i = 0; i < 128; ++i)
        if (!std::isfinite(deq[r * 128 + i])) return false;
    return true;
}

// CPU FWHT selftest: paired-scale design (FWHT_SCALE_W weights / FWHT_SCALE_A
// activations, exact powers of two). Dyadic inputs make every butterfly stage and
// every scale multiply exact in fp32, so the checks below are bit-exact.
inline bool fwht_selftest_quiet() {
    // 1) unscaled butterfly squared = 128 * identity (bit-exact on dyadic values)
    std::vector<float> a(128 * 3), b(128 * 3);
    for (int i = 0; i < 128; ++i) {
        a[0 * 128 + i] = (float)((i % 16) - 8) * 0.25f;
        a[1 * 128 + i] = (i == 0) ? 1.0f : 0.0f;
        a[2 * 128 + i] = (float)(i % 2 ? 96 : -96) * 0.03125f;
        b[i] = a[i]; b[128 + i] = a[128 + i]; b[256 + i] = a[256 + i];
    }
    for (int r = 0; r < 3; ++r) {
        fwht_butterfly128_f32(b.data() + r * 128);
        fwht_butterfly128_f32(b.data() + r * 128);
        for (int i = 0; i < 128; ++i) {
            uint32_t x, y; std::memcpy(&x, &a[r * 128 + i], 4); std::memcpy(&y, &b[r * 128 + i], 4);
            // expect exactly a * 128 (exponent shift, mantissa untouched)
            uint32_t h; float h128 = a[r * 128 + i] * 128.0f; std::memcpy(&h, &h128, 4);
            if (y != h) return false;
            (void)x;
        }
    }
    // 2) cancellation pair: R_w then R_a gives exactly a (bit-exact, dyadic):
    //    (H a / 8) then (H . / 16) = H^2 a / 128 = a — the exact runtime pairing
    std::vector<float> p(128 * 2);
    for (int i = 0; i < 128; ++i) {
        p[i] = (float)((i % 32) - 16) * 0.125f;                       // dyadic
        p[128 + i] = (i == 0) ? 3.0f : ((i == 1) ? -0.75f : 0.0f);    // dyadic sparse
    }
    for (int r = 0; r < 2; ++r) {
        fwht_rotate128_f32(p.data() + r * 128, FWHT_SCALE_W);
        fwht_rotate128_f32(p.data() + r * 128, FWHT_SCALE_A);
        for (int i = 0; i < 128; ++i) {
            uint32_t g, e; float orig = (r == 0 ? (float)((i % 32) - 16) * 0.125f
                                               : (i == 0 ? 3.0f : (i == 1 ? -0.75f : 0.0f)));
            std::memcpy(&g, &p[r * 128 + i], 4); std::memcpy(&e, &orig, 4);
            if (g != e) return false;
        }
    }
    // 3) DC of a constant block isolated by R_w (H c = 128c at coefficient 0, scaled 1/8)
    std::vector<float> d(128, 0.5f);
    fwht_rotate128_f32(d.data(), FWHT_SCALE_W);
    for (int i = 1; i < 128; ++i) if (d[i] != 0.0f) return false;
    if (d[0] != 16.0f * 0.5f) return false;
    // 4) activation-side rotation on a sine row: sum of squares exactly halved
    //    (||H x||^2 = 128 ||x||^2, R_a scales by 1/16 -> 128/256 = 1/2)
    std::vector<float> c(128);
    for (int i = 0; i < 128; ++i) c[i] = std::sin((float)i * 0.13f) * 2.0f + (float)(i % 5 - 2) * 0.125f;
    double e0 = 0.0;
    for (int i = 0; i < 128; ++i) e0 += (double)c[i] * (double)c[i];
    fwht_rotate128_f32(c.data(), FWHT_SCALE_A);
    double e1 = 0.0;
    for (int i = 0; i < 128; ++i) e1 += (double)c[i] * (double)c[i];
    if (std::fabs(e1 - 0.5 * e0) > 1e-6 * (e0 + 1.0)) return false;
    return true;
}

inline bool q4_format_selftest_quiet() {
    // 1) nibble pack/unpack roundtrip
    uint8_t u[128], u2[128], p[64];
    for (int i = 0; i < 128; ++i) u[i] = (uint8_t)((i * 7 + 3) & 15);
    pack_q4_nibbles128(u, p);
    unpack_q4_nibbles128(p, u2);
    for (int i = 0; i < 128; ++i) if (u[i] != u2[i]) return false;
    // 2) deterministic rows: zero, constant, negative-min, extremes, near-zero subnormal, sine, exact linear
    std::vector<float> rows(128 * 7);
    for (int i = 0; i < 128; ++i) {
        rows[0 * 128 + i] = 0.0f;
        rows[1 * 128 + i] = 3.0f;
        rows[2 * 128 + i] = (i == 0) ? -1.5f : ((i == 1) ? 2.5f : 0.1f * i - 5.0f);
        rows[3 * 128 + i] = (i & 1) ? 100.0f : -100.0f;
        rows[4 * 128 + i] = (i == 0) ? 2.0e-8f : 0.0f;
        rows[5 * 128 + i] = std::sin((float)i * 0.37f) * 4.0f + 0.25f;
        rows[6 * 128 + i] = (float)(i % 16) * 0.25f; // s=0.25 exact f16, m=0, u=i%16 exact
    }
    std::vector<BlockQ4AffineG128> q;
    quantize_q4_affine_g128_row(rows.data(), rows.size(), q);
    if (q.size() != 7) return false;
    std::vector<float> deq(rows.size());
    dequantize_q4_affine_g128_row(q.data(), q.size(), deq.data());
    // zero row: s=0, m=0, deq all zero
    if (q[0].s != 0 || q[0].m != 0) return false;
    for (int i = 0; i < 128; ++i) if (deq[0 * 128 + i] != 0.0f) return false;
    // constant row: s=0, m=3, deq exact 3
    if (q[1].s != 0 || q[1].m != f32_to_fp16(3.0f)) return false;
    for (int i = 0; i < 128; ++i) if (deq[128 + i] != 3.0f) return false;
    // near-zero row: f16(s) rounds to 0, m=0, u=0, deq 0
    if (q[4].s != 0 || q[4].m != 0) return false;
    for (int i = 0; i < 128; ++i) if (deq[4 * 128 + i] != 0.0f) return false;
    // linear exact row: full dequant bit-exact equal to input
    for (int i = 0; i < 128; ++i) {
        uint32_t gb, rb; std::memcpy(&gb, &deq[6 * 128 + i], 4); std::memcpy(&rb, &rows[6 * 128 + i], 4);
        if (gb != rb) return false;
    }
    // negative-min row: min element maps to u=0, max element to u=15; extremes row {0,15}
    uint8_t ux[128];
    unpack_q4_nibbles128(q[2].qs, ux);
    int imin = 0, imax = 0;
    for (int i = 1; i < 128; ++i) {
        if (rows[2 * 128 + i] < rows[2 * 128 + imin]) imin = i;
        if (rows[2 * 128 + i] > rows[2 * 128 + imax]) imax = i;
    }
    if (ux[imin] != 0 || ux[imax] != 15) return false;
    unpack_q4_nibbles128(q[3].qs, ux);
    for (int i = 0; i < 128; ++i) if (((i & 1) ? ux[i] != 15 : ux[i] != 0)) return false;
    // general rows finite
    for (int r : {2, 3, 5}) for (int i = 0; i < 128; ++i)
        if (!std::isfinite(deq[r * 128 + i])) return false;
    return true;
}

struct IrisTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    DType dtype;
    uint64_t offset;   // absolute from file start
    uint64_t nbytes;
    uint64_t numel() const {
        uint64_t n = 1;
        for (auto d : dims) {
            if (d != 0 && n > std::numeric_limits<uint64_t>::max() / d)
                throw std::runtime_error("IrisTensorInfo::numel overflow for " + name);
            n *= d;
        }
        return n;
    }
    uint32_t ndim() const { return (uint32_t)dims.size(); }
};

struct IrisHeader {
    uint32_t version = IRIS_VERSION;
    uint32_t n_tensors = 0;
    std::string config_json;
    std::vector<IrisTensorInfo> tensors;
};

// Serialize header + directory (everything before tensor data); sets data_start.
inline std::vector<uint8_t> serialize_iris_header(const IrisHeader& h, uint64_t& data_start) {
    if (h.tensors.size() > (1u << 20))
        throw std::runtime_error("IRIS header ntensors exceeds cap");
    if (h.config_json.size() > (64ull << 20))
        throw std::runtime_error("IRIS header config_json exceeds 64 MiB cap");
    for (const auto& t : h.tensors) {
        if (t.name.size() > 4096u)
            throw std::runtime_error("IRIS header tensor name exceeds 4096 bytes: " + t.name);
        if (t.dims.size() > 8u)
            throw std::runtime_error("IRIS header tensor ndim exceeds 8: " + t.name);
    }
    std::vector<uint8_t> buf;
    auto put = [&](const void* p, size_t n) { const uint8_t* b = (const uint8_t*)p; buf.insert(buf.end(), b, b + n); };
    auto put_u32 = [&](uint32_t v) { put(&v, 4); };
    auto put_u64 = [&](uint64_t v) { put(&v, 8); };

    put(IRIS_MAGIC, 4);
    put_u32(h.version);
    put_u32((uint32_t)h.tensors.size());
    put_u64((uint64_t)h.config_json.size());
    put(h.config_json.data(), h.config_json.size());
    for (auto& t : h.tensors) {
        uint32_t nl = (uint32_t)t.name.size();
        put_u32(nl);
        put(t.name.data(), nl);
        put_u32((uint32_t)t.dims.size());
        for (auto d : t.dims) put_u64(d);
        put_u32((uint32_t)t.dtype);
        put_u64(t.offset);
        put_u64(t.nbytes);
    }
    while (buf.size() % 64 != 0) buf.push_back(0);
    data_start = buf.size();
    return buf;
}

} // namespace iris
