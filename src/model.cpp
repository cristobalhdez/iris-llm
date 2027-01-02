#include "model.hpp"
#include "sampler.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#include <cctype>

namespace iris {

namespace {

struct PC_Matmul { uint32_t T, IN, OUT; float yscale; };
struct PC_RmsNorm { uint32_t rows, H; float eps; uint32_t has_w; };
struct PC_Embed { uint32_t T, H; float scale; };
struct PC_EmbedQ4 { uint32_t T, H; float scale; uint32_t meta_w_off; uint32_t meta_stride_w; uint32_t tiled; };
struct PC_Rope { uint32_t T, NH, D, rope_angles; float base; uint32_t pos0; };
struct PC_RopeRows { uint32_t T, NH, D, rope_angles; float base; uint32_t pos[8]; };
struct PC_KvStoreRows { uint32_t T, NKV, D, seq_stride; uint32_t pos[8]; uint32_t slot[8]; };
struct PC_AttnScores { uint32_t T, NH, NKV, D, seq_kv, pos0, sliding; float scale; uint32_t kv_row_off; };
struct PC_Softmax { uint32_t rows, n, NH, pos0, sliding; };
struct PC_AttnValue { uint32_t T, NH, NKV, D, seq_kv, pos0, sliding; uint32_t kv_row_off; };
struct PC_DecAttn { uint32_t pos0, seq_kv, sliding, splits, NKV, NH; float scale; uint32_t q_t; uint32_t kv_row_off; };
struct PC_DecCombine { uint32_t splits, NH, D, out_t; };
struct PC_DecAttnTbatch { uint32_t pos0, seq_kv, sliding, splits_max, NKV, NH, T; float scale; uint32_t kv_row_off; };
struct PC_DecAttnTbatchV2 { uint32_t pos0, seq_kv, sliding, splits_max, NKV, NH, T; float scale; uint32_t kv_row_off, max_splits; };
struct PC_DecCombineTbatch { uint32_t splits_max, NH, D, pos0, seq_kv, sliding, T, max_splits; };
struct PC_FA2 { uint32_t T, seq_kv, pos0, sliding, ntiles, score_stride; float scale; uint32_t kv_row_off; };
struct PC_FA2Online { uint32_t T, seq_kv, pos0, sliding, ntiles; float scale; uint32_t kv_row_off; };
struct PC_Gelu { uint32_t n; };
struct PC_GeluPle { uint32_t n, dim, ple_stride, lay_off; };
struct PC_Add { uint32_t n; };
struct PC_Gather { uint32_t T, IN, K, Kpad; };
struct PC_Side { uint32_t T, IN, OUT, K, Kpad, debug; };
struct PC_GeluQ4 { uint32_t T, IN, write_yf; };
struct PC_Scale { uint32_t n; float s; };
struct PC_Combine { uint32_t n; float s; uint32_t out_stride; uint32_t tok_stride; uint32_t tok_off; };
struct PC_Softcap { uint32_t n; float cap; };
struct PC_DflashCapture { uint32_t N, H, tap, ntaps, row_off; };
struct PC_DraftAttn { uint32_t T, NH, NKV, seq_ctx, pos0, swa; float scale; uint32_t ctx_min; };
struct PC_QuantQ8 { uint32_t T, IN; };
struct PC_AddRms { uint32_t rows, H; float eps; };
struct PC_AddRmsQ4 { uint32_t rows, H; float eps; uint32_t write_yn; };
struct PC_RmsNormAdd { uint32_t rows, H; float eps; uint32_t has_w; float post_scale; };
struct PC_AddScaleRmsQ4 { uint32_t rows, H; float eps; uint32_t write_yn; float post_scale; };
struct PC_AddScaleRmsQ8 { uint32_t rows, H; float eps; float post_scale; };
struct PC_RmsQuantQ4 { uint32_t rows, H; float eps; uint32_t write_y; };
struct PC_RmsQuantQ8 { uint32_t rows, H; float eps; };
struct PC_QuantQ4 { uint32_t T, IN; };
struct PC_Q4 { uint32_t T, IN, OUT; float yscale; uint32_t meta_w_off; uint32_t meta_stride_w; uint32_t tiled; };
struct PC_Q3 { uint32_t T, IN, OUT; float yscale; };
struct PC_Q4Sparse { uint32_t T, IN, OUT; float yscale; uint32_t meta_w_off; uint32_t meta_stride_w; uint32_t tiled; float eps; uint32_t exact_zero; uint32_t stats_on; };
struct PC_Q4GateUpSparse { uint32_t T, IN, OUT; float yscale; uint32_t meta_g_off; uint32_t meta_u_off; uint32_t meta_stride_w; uint32_t tiled; float eps; uint32_t exact_zero; uint32_t stats_on; };
struct PC_GeluCompact { uint32_t n; float eps; uint32_t exact_zero; };
struct PC_Q4SparseDown { uint32_t IN; uint32_t OUT; uint32_t meta_off_w; uint32_t stats_on; };
struct PC_GateUpGelu { uint32_t T, IN, OUT; float yscale; uint32_t meta_w_off_g, meta_w_off_u, meta_stride_w, tiled; };
struct PC_F32ToF16 { uint32_t npairs, dst_word_off; };
struct PC_QkvNormRope { uint32_t T, NH, D; float eps; uint32_t has_w, rope_angles; float base; uint32_t pos0, write_x, write_kv16, dst_word_off; };
struct PC_KvRopeShift { uint32_t T, NH, D, rope_angles; float base; int32_t delta; uint32_t src_word_off, dst_word_off; };
struct PC_RmsAddQuantQ4 { uint32_t rows, H; float eps; };
struct PC_Argmax { uint32_t rows, vocab, mask_en, mask_words, mask_row0, margin_off; };

void pread_all(int fd, void* buf, size_t n, uint64_t off) {
    char* p = (char*)buf;
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, (off_t)off);
        if (r <= 0) throw std::runtime_error("pread failed in model load");
        p += r; off += (uint64_t)r; n -= (size_t)r;
    }
}

inline void put_u16le(uint8_t* p, uint16_t v) { p[0] = (uint8_t)(v & 0xFF); p[1] = (uint8_t)(v >> 8); }

inline bool env_on(const char* n) { const char* e = std::getenv(n); return e && e[0] != '\0' && e[0] != '0'; }
// Strict positive integer env (unset/empty/non-numeric/<=0 => def). Clamped to avoid overflow.
inline int env_int_min1(const char* n, int def = 1) {
    const char* e = std::getenv(n);
    if (!e || e[0] == '\0') return def;
    char* end = nullptr;
    long v = std::strtol(e, &end, 10);
    if (end == e || v <= 0) return def;
    if (v > 1000000L) v = 1000000L;
    return (int)v;
}
inline bool str_ends_with(const std::string& s, const char* suf) { size_t n = std::strlen(suf); return s.size() >= n && s.compare(s.size() - n, n, suf) == 0; }
inline uint64_t q4_tiled_group_off(uint64_t row, uint64_t g, uint64_t ng) {
    return ((((row >> 6) * ng + g) * 64ull + (row & 63ull)) * 64ull);
}
#if defined(__x86_64__) || defined(__i386__)
#include <nmmintrin.h>
__attribute__((target("sse4.2")))
static uint32_t q4_crc_update_impl(uint32_t crc, const uint8_t* p, size_t n) {
    while (n >= 8 && (((uintptr_t)p) & 7u) != 0u) { crc = (uint32_t)_mm_crc32_u8(crc, *p++); --n; }
    while (n >= 8) { uint64_t v; std::memcpy(&v, p, 8); crc = (uint32_t)_mm_crc32_u64(crc, v); p += 8; n -= 8; }
    while (n > 0) { crc = (uint32_t)_mm_crc32_u8(crc, *p++); --n; }
    return crc;
}
#else
static uint32_t q4_crc_update_impl(uint32_t crc, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) { crc ^= p[i]; for (int k=0;k<8;++k) crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1); }
    return crc;
}
#endif
inline uint32_t q4_crc_update(uint32_t crc, const uint8_t* p, size_t n) { return q4_crc_update_impl(crc, p, n); }
struct FdGuard { int fd = -1; ~FdGuard() { if (fd >= 0) ::close(fd); } void close() { if (fd >= 0) { ::close(fd); fd = -1; } } };
static uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::runtime_error(std::string("uint64 overflow in ") + what);
    return a * b;
}
static uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* what) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        throw std::runtime_error(std::string("uint64 overflow in ") + what);
    return a + b;
}
static void load_q4_tensor(int fd, uint64_t src_off, uint64_t rows, uint64_t row_elems, VkBuf& b, bool tiled) {
    if (rows == 0 || row_elems == 0) throw std::runtime_error("Q4 tensor has zero dim");
    if (row_elems % Q4_GROUP != 0) throw std::runtime_error("Q4 row not multiple of 128");
    uint64_t ng = row_elems / Q4_GROUP;
    if (ng == 0) throw std::runtime_error("Q4 tensor has zero groups");
    uint64_t nib_row = row_elems / 2;
    if (nib_row % 16u != 0u) throw std::runtime_error("Q4 nibble row not 16B aligned");
    uint64_t meta_stride = ((ng * 4u) + 15u) & ~15ull;
    uint64_t nib_bytes = rows * nib_row;
    uint64_t meta_bytes = rows * meta_stride;
    uint64_t dbytes = nib_bytes + meta_bytes;
    if (b.bytes < dbytes || !b.mapped) throw std::runtime_error("Q4 buffer too small for layout");
    const uint64_t src_row_bytes = ng * sizeof(BlockQ4AffineG128);
    const uint64_t rows_per_chunk = std::max<uint64_t>(1, (64ull << 20) / src_row_bytes);
    std::vector<uint8_t> raw;
    uint64_t r0 = 0;
    while (r0 < rows) {
        uint64_t nr = std::min(rows_per_chunk, rows - r0);
        raw.resize(nr * src_row_bytes);
        pread_all(fd, raw.data(), raw.size(), src_off + r0 * src_row_bytes);
        for (uint64_t rr = 0; rr < nr; ++rr) {
            uint64_t row = r0 + rr;
            const uint8_t* src = raw.data() + rr * src_row_bytes;
            uint8_t* dmeta = (uint8_t*)b.mapped + nib_bytes + row * meta_stride;
            if (meta_stride > ng * 4u) std::memset(dmeta, 0, meta_stride);
            for (uint64_t g = 0; g < ng; ++g) {
                const uint8_t* grp = src + g * sizeof(BlockQ4AffineG128);
                uint64_t noff = tiled ? q4_tiled_group_off(row, g, ng) : (row * nib_row + g * 64u);
                std::memcpy((uint8_t*)b.mapped + noff, grp + 4, 64);
                uint32_t mw = (uint32_t)(grp[0] | (grp[1] << 8)) | ((uint32_t)(grp[2] | (grp[3] << 8)) << 16);
                std::memcpy(dmeta + g * 4, &mw, 4);
            }
        }
        r0 += nr;
    }
    b.ir_dtype = (uint32_t)DType::Q4_AFFINE_G128;
    b.q4_nib_off = 0;
    b.q4_meta_off = nib_bytes;
    b.q4_meta_stride = meta_stride;
    b.q4_tiled = tiled;
    b.q4_tile_rows = tiled ? (uint32_t)rows : 0u;
}
static void build_q4_down_T(const VkBuf& src, uint64_t rows, uint64_t row_elems, VkBuf& dst) {
    // Exact column transpose of Q4 affine G128 weight [OUT=rows, IN=row_elems] with zero
    // re-quantization error (reuses original 4-bit nibbles and original (s, m) fp16 pairs).
    // nib[(og * IN + k) * 64 + (ol >> 1)] packs u[og*128 + ol, k] (even ol in low nibble).
    // meta[(og * ng_k + kg) * 128 + ol] stores packed fp16(s) | (fp16(m) << 16).
    if ((rows % 128u) != 0u || (row_elems % 128u) != 0u)
        throw std::runtime_error("build_q4_down_T requires OUT%128==0 and IN%128==0");
    const uint64_t ng_o = rows / 128u;
    const uint64_t ng_k = row_elems / 128u;
    const uint64_t nib_row = row_elems / 2u;
    const uint64_t nib_bytes = ng_o * row_elems * 64ull;
    const uint64_t meta_bytes = ng_o * ng_k * 128ull * 4ull;
    if (dst.bytes < nib_bytes + meta_bytes || !dst.mapped || !src.mapped)
        throw std::runtime_error("build_q4_down_T buffer too small or unmapped");
    const uint8_t* sbase = (const uint8_t*)src.mapped;
    const uint8_t* smeta = sbase + src.q4_meta_off;
    uint8_t* dnib = (uint8_t*)dst.mapped;
    uint32_t* dmeta = (uint32_t*)(dnib + nib_bytes);
    std::memset(dnib, 0, nib_bytes);
    uint8_t u[128];
    for (uint64_t og = 0; og < ng_o; ++og) {
        const uint64_t og_nib_off = og * row_elems * 64ull;
        for (uint64_t kg = 0; kg < ng_k; ++kg) {
            const uint64_t k_base = kg * 128ull;
            uint32_t* dm = dmeta + (og * ng_k + kg) * 128ull;
            for (uint64_t ol = 0; ol < 128ull; ++ol) {
                const uint64_t row = og * 128ull + ol;
                const uint64_t noff = src.q4_tiled ? q4_tiled_group_off(row, kg, ng_k) : (row * nib_row + kg * 64ull);
                unpack_q4_nibbles128(sbase + noff, u);
                const uint64_t byte_in_col = ol >> 1u;
                const uint8_t shift = (uint8_t)((ol & 1u) << 2u);
                uint8_t* col_base = dnib + og_nib_off + k_base * 64ull + byte_in_col;
                for (uint64_t j = 0; j < 128ull; ++j) {
                    col_base[j * 64ull] |= (uint8_t)(u[j] << shift);
                }
                uint32_t mw = 0;
                std::memcpy(&mw, smeta + row * src.q4_meta_stride + kg * 4ull, 4);
                dm[ol] = mw;
            }
        }
    }
    dst.ir_dtype = (uint32_t)DType::Q4_AFFINE_G128;
    dst.q4_nib_off = 0;
    dst.q4_meta_off = nib_bytes;
    dst.q4_meta_stride = 128ull * 4ull;
    dst.q4_tiled = false;
}
static uint32_t q4_canonical_crc(const VkBuf& b, uint64_t rows, uint64_t row_elems, uint32_t crc) {
    uint64_t ng = row_elems / Q4_GROUP, nib_row = row_elems / 2;
    const uint8_t* base = (const uint8_t*)b.mapped;
    const uint8_t* meta = base + b.q4_meta_off;
    for (uint64_t o = 0; o < rows; ++o) {
        for (uint64_t g = 0; g < ng; ++g) {
            uint64_t noff = b.q4_tiled ? q4_tiled_group_off(o, g, ng) : (o * nib_row + g * 64u);
            crc = q4_crc_update(crc, base + noff, 64);
            crc = q4_crc_update(crc, meta + o * b.q4_meta_stride + g * 4, 4);
        }
    }
    return crc;
}

} // namespace


static bool selftest_q8_wmma(VkCtx& ctx, Pipeline& pipe, bool bm16 = false) {
    auto run_case = [&](int T, int IN, int OUT, float yscale) -> bool {
        const int nb = IN / 32;
        std::vector<uint32_t> Wv((size_t)OUT * nb * 9), Xv((size_t)T * nb * 9);
        auto fill = [&](std::vector<uint32_t>& v, int rows, int seed) {
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    size_t base = ((size_t)r * nb + b) * 9;
                    int mode = (r + seed) % 7;
                    uint16_t sbits;
                    if (mode == 1) sbits = 0x0000u;      // zero scale row
                    else if (mode == 2) sbits = 0x0001u; // min positive subnormal f16
                    else if (mode == 3) sbits = 0x03FFu; // max subnormal f16
                    else sbits = f32_to_fp16(0.01f + 0.002f * (float)((r * 7 + b * 3 + seed) % 13));
                    v[base] = (uint32_t)sbits;
                    for (int w = 0; w < 8; ++w) {
                        uint32_t word = 0;
                        for (int k = 0; k < 4; ++k) {
                            int idx = b * 32 + w * 4 + k;
                            int val = ((r * 37 + idx * 101 + seed * 13) % 255) - 127;
                            word |= (uint32_t)(val & 0xFF) << (8 * k);
                        }
                        v[base + 1 + w] = word;
                    }
                }
            }
        };
        fill(Wv, OUT, 1);
        fill(Xv, T, 2);
        auto qval = [&](const std::vector<uint32_t>& v, int row, int b, int i) -> int {
            size_t base = ((size_t)row * nb + b) * 9;
            uint32_t word = v[base + 1 + i / 4];
            int q = (int)((word >> (8 * (i % 4))) & 0xFFu);
            if (q >= 128) q -= 256;
            return q;
        };
        auto scale = [&](const std::vector<uint32_t>& v, int row, int b) -> float {
            size_t base = ((size_t)row * nb + b) * 9;
            return fp16_to_f32((uint16_t)(v[base] & 0xFFFFu));
        };
        std::vector<float> ref((size_t)T * OUT);
        for (int t = 0; t < T; ++t)
            for (int o = 0; o < OUT; ++o) {
                float acc = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    int sumi = 0;
                    for (int i = 0; i < 32; ++i) sumi += qval(Xv, t, b, i) * qval(Wv, o, b, i);
                    acc = std::fmaf(float(sumi), scale(Wv, o, b) * scale(Xv, t, b), acc);
                }
                ref[(size_t)t * OUT + o] = acc * yscale;
            }
        VkBuf bw = ctx.create_buffer(Wv.size() * 4, true);
        VkBuf bx = ctx.create_buffer(Xv.size() * 4, true);
        VkBuf by = ctx.create_buffer(ref.size() * 4, true);
        ctx.upload(bw, Wv.data(), Wv.size() * 4);
        ctx.upload(bx, Xv.data(), Xv.size() * 4);
        PC_Matmul pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale};
        {
            Cmd cmd(ctx);
            cmd.dispatch(pipe, {&bw, &bx, &by}, &pc, sizeof(pc),
                         (uint32_t)((OUT + 63) / 64), (uint32_t)((T + (bm16 ? 15 : 127)) / (bm16 ? 16 : 128)), 1);
            cmd.submit_wait();
        }
        std::vector<float> got(ref.size());
        ctx.download(by, got.data(), got.size() * 4);
        int bad = 0; float maxerr = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t gb, rb;
            std::memcpy(&gb, &got[i], 4);
            std::memcpy(&rb, &ref[i], 4);
            if (gb != rb) {
                ++bad;
                float e = std::fabs(got[i] - ref[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        std::fprintf(stderr, "  q8 %s self-test (T=%d IN=%d OUT=%d yscale=%.2f): %s (mismatch=%d maxerr=%g)\n",
                     bm16 ? "wmma16" : "wmma", T, IN, OUT, yscale, bad == 0 ? "PASS" : "FAIL", bad, maxerr);
        ctx.destroy_buffer(bw); ctx.destroy_buffer(bx); ctx.destroy_buffer(by);
        return bad == 0;
    };
    bool ok1 = run_case(32, 128, 64, 1.0f);
    bool ok2 = run_case(136, 256, 128, 0.75f);
    if (bm16) {
        ok1 = ok1 && run_case(1, 256, 64, 1.0f) && run_case(5, 2560, 512, 0.75f)
                   && run_case(8, 5120, 37, 0.5f) && run_case(16, 12800, 64, 1.0f)
                   && run_case(17, 1024, 37, 1.0f);
    }
    return ok1 && ok2;
}

static bool selftest_q8_tbatch(VkCtx& ctx, Pipeline& pipe) {
    auto run_case = [&](int T, int IN, int OUT, float yscale) -> bool {
        const int nb = IN / 32;
        std::vector<uint32_t> Wv((size_t)OUT * nb * 9), Xv((size_t)T * nb * 9);
        auto fill = [&](std::vector<uint32_t>& v, int rows, int seed) {
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    size_t base = ((size_t)r * nb + b) * 9;
                    int mode = (r + seed) % 7;
                    uint16_t sbits;
                    if (mode == 1) sbits = 0x0000u;
                    else if (mode == 2) sbits = 0x0001u;
                    else if (mode == 3) sbits = 0x03FFu;
                    else sbits = f32_to_fp16(0.01f + 0.002f * (float)((r * 7 + b * 3 + seed) % 13));
                    v[base] = (uint32_t)sbits;
                    for (int w = 0; w < 8; ++w) {
                        uint32_t word = 0;
                        for (int k = 0; k < 4; ++k) {
                            int idx = b * 32 + w * 4 + k;
                            int val = ((r * 37 + idx * 101 + seed * 13) % 255) - 127;
                            word |= (uint32_t)(val & 0xFF) << (8 * k);
                        }
                        v[base + 1 + w] = word;
                    }
                }
            }
        };
        fill(Wv, OUT, 1);
        fill(Xv, T, 2);
        auto qval = [&](const std::vector<uint32_t>& v, int row, int b, int i) -> int {
            size_t base = ((size_t)row * nb + b) * 9;
            uint32_t word = v[base + 1 + i / 4];
            int q = (int)((word >> (8 * (i % 4))) & 0xFFu);
            if (q >= 128) q -= 256;
            return q;
        };
        auto scale = [&](const std::vector<uint32_t>& v, int row, int b) -> float {
            size_t base = ((size_t)row * nb + b) * 9;
            return fp16_to_f32((uint16_t)(v[base] & 0xFFFFu));
        };
        std::vector<float> ref((size_t)T * OUT, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int o = 0; o < OUT; ++o) {
                float acc = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    int sumi = 0;
                    for (int i = 0; i < 32; ++i) sumi += qval(Wv, o, b, i) * qval(Xv, t, b, i);
                    float dw = scale(Wv, o, b);
                    float dx = scale(Xv, t, b);
                    float sd = dw * dx;
                    acc = std::fmaf((float)sumi, sd, acc);
                }
                ref[(size_t)t * OUT + o] = acc * yscale;
            }
        }
        VkBuf bw = ctx.create_buffer(Wv.size() * 4, true);
        VkBuf bx = ctx.create_buffer(Xv.size() * 4, true);
        VkBuf by = ctx.create_buffer(ref.size() * 4, true);
        std::memcpy(bw.mapped, Wv.data(), Wv.size() * 4);
        std::memcpy(bx.mapped, Xv.data(), Xv.size() * 4);
        {
            Cmd cmd(ctx);
            PC_Matmul pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale};
            cmd.dispatch(pipe, {&bw, &bx, &by}, &pc, sizeof(pc),
                         (uint32_t)((OUT + 7) / 8), 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> got(ref.size());
        ctx.download(by, got.data(), got.size() * 4);
        int bad = 0; float maxerr = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t gb, rb;
            std::memcpy(&gb, &got[i], 4); std::memcpy(&rb, &ref[i], 4);
            if (gb != rb) { ++bad; float e = std::fabs(got[i] - ref[i]); if (e > maxerr) maxerr = e; }
        }
        std::fprintf(stderr, "  q8 tbatch selftest (T=%d IN=%d OUT=%d yscale=%.2f): %s (mismatch=%d maxerr=%g)\n",
                     T, IN, OUT, yscale, bad == 0 ? "PASS" : "FAIL", bad, maxerr);
        ctx.destroy_buffer(bw); ctx.destroy_buffer(bx); ctx.destroy_buffer(by);
        return bad == 0;
    };
    bool ok = true;
    ok = run_case(2, 256, 64, 1.0f) && ok;
    ok = run_case(5, 2560, 512, 0.75f) && ok;
    ok = run_case(6, 5120, 37, 0.5f) && ok;
    ok = run_case(7, 12800, 64, 1.0f) && ok;
    ok = run_case(8, 1024, 37, 1.0f) && ok;
    ok = run_case(3, 96, 37, 0.75f) && ok;
    return ok;
}
static bool selftest_q4(VkCtx& ctx, Pipeline& pquant, Pipeline& pmm, bool wmma, Pipeline* ptb = nullptr, bool wmma16 = false, bool bn128 = false, bool tiled = false, bool wmma64 = false, bool bk32 = false, Pipeline* pvs = nullptr, bool bk64 = false) {
    auto run_case = [&](int T, int IN, int OUT, float yscale, uint32_t swz = 0u) -> bool {
        const int ng = IN / 128;
        std::vector<float> Wf((size_t)OUT * IN), Xf((size_t)T * IN);
        for (int o = 0; o < OUT; ++o) {
            for (int g = 0; g < ng; ++g) {
                float* dst = Wf.data() + (size_t)o * IN + (size_t)g * 128;
                int mode = (o * 3 + g + 5) % 7;
                for (int i = 0; i < 128; ++i) {
                    if (mode == 0) dst[i] = 0.0f;
                    else if (mode == 1) dst[i] = 3.0f;
                    else if (mode == 2) dst[i] = (i == 0) ? 1.0e-4f : 0.0f; // s_raw~6.7e-6 -> true f16 subnormal
                    else if (mode == 3) dst[i] = (i == 0) ? -1.5f : ((i == 1) ? 2.5f : 0.1f * i - 5.0f);
                    else dst[i] = (((float)((i * 37 + o * 101 + g * 11 + 7) % 71)) - 35.0f) * 0.11f + 0.07f;
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < ng; ++g) {
                float* dst = Xf.data() + (size_t)t * IN + (size_t)g * 128;
                int mode = (t * 5 + g + 3) % 5;
                for (int i = 0; i < 128; ++i) {
                    if (mode == 0) dst[i] = 0.0f;
                    else if (mode == 1) dst[i] = 3.0f;
                    else if (mode == 2) dst[i] = -(0.5f + 0.03f * i);
                    else if (mode == 3) dst[i] = 1.0e-3f * (float)((i % 9) - 4) * 0.25f; // d_x~7.9e-6 true f16 subnormal
                    else dst[i] = std::sin((float)i * 0.13f + (float)t + (float)g) * 2.0f + (float)(i % 7 - 3) * 0.2f;
                }
            }
        }
        // host weight quantization into split planes
        std::vector<BlockQ4AffineG128> allq((size_t)OUT * ng), qrow;
        uint64_t nib_row = (uint64_t)IN / 2;
        uint64_t meta_stride = (((uint64_t)ng * 4u) + 15u) & ~15ull;
        uint64_t tile_rows = tiled ? (((uint64_t)(OUT + 63) / 64ull) * 64ull) : (uint64_t)OUT;
        uint64_t nib_total = tile_rows * nib_row;
        uint64_t meta_total = (uint64_t)OUT * meta_stride;
        std::vector<uint8_t> wplanes(nib_total + meta_total, 0);
        for (int o = 0; o < OUT; ++o) {
            qrow.clear();
            quantize_q4_affine_g128_row(Wf.data() + (size_t)o * IN, IN, qrow);
            for (int g = 0; g < ng; ++g) {
                allq[(size_t)o * ng + g] = qrow[g];
                uint64_t noff = tiled ? q4_tiled_group_off((uint64_t)o, (uint64_t)g, (uint64_t)ng)
                                      : ((uint64_t)o * nib_row + (uint64_t)g * 64ull);
                std::memcpy(wplanes.data() + noff, qrow[g].qs, 64);
                uint32_t mw = (uint32_t)qrow[g].s | ((uint32_t)qrow[g].m << 16);
                std::memcpy(wplanes.data() + nib_total + (size_t)o * meta_stride + (size_t)g * 4, &mw, 4);
            }
        }
        // host activation quantization (pinned recipe) + expected split planes
        std::vector<int8_t> qbytes((size_t)T * IN);
        std::vector<uint32_t> ameta((size_t)T * ng);
        std::vector<float> adx((size_t)T * ng);
        std::vector<int> asx((size_t)T * ng);
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < ng; ++g) {
                const float* src = Xf.data() + (size_t)t * IN + (size_t)g * 128;
                float amax = 0.0f;
                for (int i = 0; i < 128; ++i) { float a = std::fabs(src[i]); if (a > amax) amax = a; }
                float d = 0.0f, id = 0.0f;
                if (amax != 0.0f) { d = div_rn_f32(amax, 127.0f); id = div_rn_f32(127.0f, amax); }
                int Sx = 0;
                for (int i = 0; i < 128; ++i) {
                    int q = 0;
                    if (amax != 0.0f) {
                        float r = round_even_f32(src[i] * id);
                        if (r < -127.0f) r = -127.0f;
                        if (r > 127.0f) r = 127.0f;
                        q = (int)r;
                    }
                    qbytes[(size_t)t * IN + (size_t)g * 128 + i] = (int8_t)q;
                    Sx += q;
                }
                uint32_t dbits = (uint32_t)f32_to_fp16(d);
                ameta[(size_t)t * ng + g] = dbits | ((uint32_t)(uint16_t)(int16_t)Sx << 16);
                adx[(size_t)t * ng + g] = fp16_to_f32((uint16_t)dbits);
                asx[(size_t)t * ng + g] = Sx;
            }
        }
        // host pinned reference output
        std::vector<float> ref((size_t)T * OUT);
        uint8_t u[128];
        for (int t = 0; t < T; ++t) {
            for (int o = 0; o < OUT; ++o) {
                float acc = 0.0f;
                for (int g = 0; g < ng; ++g) {
                    const BlockQ4AffineG128& blk = allq[(size_t)o * ng + g];
                    unpack_q4_nibbles128(blk.qs, u);
                    const int8_t* qb = qbytes.data() + (size_t)t * IN + (size_t)g * 128;
                    int U = 0;
                    for (int i = 0; i < 128; ++i) U += (int)qb[i] * (int)u[i];
                    float s = fp16_to_f32(blk.s);
                    float m = fp16_to_f32(blk.m);
                    float dx = adx[(size_t)t * ng + g];
                    float sd = s * dx;
                    float md = m * dx;
                    acc = std::fmaf((float)U, sd, acc);
                    acc = std::fmaf((float)asx[(size_t)t * ng + g], md, acc);
                }
                ref[(size_t)t * OUT + o] = acc * yscale;
            }
        }
        VkBuf bw = ctx.create_buffer(wplanes.size(), true);
        VkBuf bx = ctx.create_buffer(Xf.size() * 4, true);
        VkBuf bqd = ctx.create_buffer((size_t)T * IN, true);
        VkBuf bqm = ctx.create_buffer((size_t)T * ng * 4, true);
        VkBuf by = ctx.create_buffer(ref.size() * 4, true);
        VkBuf by2;
        if (pvs) by2 = ctx.create_buffer(ref.size() * 4, true);
        std::memcpy(bw.mapped, wplanes.data(), wplanes.size());
        ctx.upload(bx, Xf.data(), Xf.size() * 4);
        {
            Cmd cmd(ctx);
            PC_QuantQ4 pq{(uint32_t)T, (uint32_t)IN};
            cmd.dispatch(pquant, {&bx, &bqd, &bqm}, &pq, sizeof(pq), (uint32_t)(T * ng), 1, 1);
            cmd.submit_wait();
        }
        int qbad = 0;
        {
            std::vector<uint8_t> gotq((size_t)T * IN);
            std::vector<uint32_t> gotm((size_t)T * ng);
            ctx.download(bqd, gotq.data(), gotq.size());
            ctx.download(bqm, gotm.data(), gotm.size() * 4);
            if (std::memcmp(gotq.data(), qbytes.data(), qbytes.size()) != 0) ++qbad;
            if (std::memcmp(gotm.data(), ameta.data(), ameta.size() * 4) != 0) ++qbad;
        }
        {
            Cmd cmd(ctx);
            PC_Q4 pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                     (uint32_t)(nib_total / 4), (uint32_t)(meta_stride / 4),
                     (uint32_t)((swz << 8u) | (tiled ? 1u : 0u))};
            if (wmma16) {
                uint32_t bn = bn128 ? 128u : 64u;
                cmd.dispatch(pmm, {&bw, &bw, &bqd, &bqm, &by}, &pc, sizeof(pc),
                             (uint32_t)((OUT + (int)bn - 1) / (int)bn), (uint32_t)((T + 15) / 16), 1);
            } else if (wmma64) {
                uint32_t bn = bn128 ? 128u : 64u;
                cmd.dispatch(pmm, {&bw, &bw, &bqd, &bqm, &by}, &pc, sizeof(pc),
                             (uint32_t)((OUT + (int)bn - 1) / (int)bn), (uint32_t)((T + 63) / 64), 1);
            } else if (wmma) {
                cmd.dispatch(pmm, {&bw, &bw, &bqd, &bqm, &by}, &pc, sizeof(pc),
                             (uint32_t)((OUT + 63) / 64), (uint32_t)((T + 127) / 128), 1);
            } else {
                cmd.dispatch(pmm, {&bw, &bw, &bqd, &bqm, &by}, &pc, sizeof(pc),
                             (uint32_t)((OUT + 7) / 8), (uint32_t)T, 1);
            }
            if (pvs) {
                // Reference BM128 kernel (matmul_q4_wmma) on the exact same inputs/output shape.
                // pvs is not swizzle-aware: strip the packed group_n bits from pc.tiled.
                PC_Q4 pcref = pc;
                pcref.tiled = tiled ? 1u : 0u;
                cmd.dispatch(*pvs, {&bw, &bw, &bqd, &bqm, &by2}, &pcref, sizeof(pcref),
                             (uint32_t)((OUT + 63) / 64), (uint32_t)((T + 127) / 128), 1);
            }
            cmd.submit_wait();
        }
        std::vector<float> got(ref.size());
        ctx.download(by, got.data(), got.size() * 4);
        int bad = 0; float maxerr = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t gb, rb;
            std::memcpy(&gb, &got[i], 4);
            std::memcpy(&rb, &ref[i], 4);
            if (gb != rb) {
                ++bad;
                float e = std::fabs(got[i] - ref[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        const char* lbl = bk64 ? (tiled ? "tiled wmma_bk64" : "wmma_bk64")
                        : bk32 ? (tiled ? "tiled wmma_bk32" : "wmma_bk32")
                        : tiled ? ((wmma64 && bn128) ? "tiled wmma64_bn128" : "tiled")
                        : ((wmma64 && bn128) ? "wmma64_bn128"
                        : (bn128 ? "wmma16_bn128" : (wmma16 ? "wmma16" : (wmma64 ? "wmma64" : (wmma ? "wmma" : "decode")))));
        std::fprintf(stderr, "  q4 %s selftest (T=%d IN=%d OUT=%d yscale=%.2f): %s (qact_bad=%d, y_mismatch=%d maxerr=%g)\n",
                     lbl, T, IN, OUT, yscale,
                     (qbad == 0 && bad == 0) ? "PASS" : "FAIL", qbad, bad, maxerr);
        int eqbad = 0; float eqmaxerr = 0.0f;
        if (pvs) {
            std::vector<float> got2(got.size());
            ctx.download(by2, got2.data(), got2.size() * 4);
            for (size_t i = 0; i < got.size(); ++i) {
                uint32_t ga, gb;
                std::memcpy(&ga, &got[i], 4);
                std::memcpy(&gb, &got2[i], 4);
                if (ga != gb) {
                    ++eqbad;
                    float e = std::fabs(got[i] - got2[i]);
                    if (e > eqmaxerr) eqmaxerr = e;
                }
            }
            std::fprintf(stderr, "  q4 %s vs wmma_bm128 (T=%d IN=%d OUT=%d yscale=%.2f): %s (vs_bm128_mismatch=%d maxerr=%g)\n",
                         lbl, T, IN, OUT, yscale, eqbad == 0 ? "PASS" : "FAIL", eqbad, eqmaxerr);
        }
        int tbad = 0; float tmaxerr = 0.0f;
        if (ptb && !wmma) {
            // grouped accumulation reference: partial[t][gi] over g = gi, gi+8, ...; final sum gi=0..7
            std::vector<float> ref_tb((size_t)T * OUT, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int o = 0; o < OUT; ++o) {
                    float part[8] = {0,0,0,0,0,0,0,0};
                    for (int g = 0; g < ng; ++g) {
                        const BlockQ4AffineG128& blk = allq[(size_t)o * ng + g];
                        unpack_q4_nibbles128(blk.qs, u);
                        const int8_t* qb = qbytes.data() + (size_t)t * IN + (size_t)g * 128;
                        int U = 0;
                        for (int i = 0; i < 128; ++i) U += (int)qb[i] * (int)u[i];
                        float s = fp16_to_f32(blk.s);
                        float m = fp16_to_f32(blk.m);
                        float dx = adx[(size_t)t * ng + g];
                        float sd = s * dx;
                        float md = m * dx;
                        float& a = part[g & 7];
                        a = std::fmaf((float)U, sd, a);
                        a = std::fmaf((float)asx[(size_t)t * ng + g], md, a);
                    }
                    float tot = 0.0f;
                    for (int gi = 0; gi < 8; ++gi) tot += part[gi];
                    ref_tb[(size_t)t * OUT + o] = tot * yscale;
                }
            }
            Cmd cmd(ctx);
            PC_Q4 pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                     (uint32_t)(nib_total / 4), (uint32_t)(meta_stride / 4), tiled ? 1u : 0u};
            cmd.dispatch(*ptb, {&bw, &bw, &bqd, &bqm, &by}, &pc, sizeof(pc),
                         (uint32_t)((OUT + 31) / 32), 1, 1);
            cmd.submit_wait();
            std::vector<float> got2(ref_tb.size());
            ctx.download(by, got2.data(), got2.size() * 4);
            float scale_ref = std::max(1.0f, std::fabs(yscale) * 10.0f);
            for (size_t i = 0; i < ref_tb.size(); ++i) {
                float e = std::fabs(got2[i] - ref_tb[i]);
                if (e > 2.0e-4f * scale_ref) {
                    ++tbad;
                    if (e > tmaxerr) tmaxerr = e;
                }
            }
            std::fprintf(stderr, "  q4 tbatch selftest (T=%d IN=%d OUT=%d yscale=%.2f): %s (mismatch=%d maxerr=%g)\n",
                         T, IN, OUT, yscale, tbad == 0 ? "PASS" : "FAIL", tbad, tmaxerr);
        }
        ctx.destroy_buffer(bw); ctx.destroy_buffer(bx); ctx.destroy_buffer(bqd);
        ctx.destroy_buffer(bqm); ctx.destroy_buffer(by);
        if (pvs) ctx.destroy_buffer(by2);
        return qbad == 0 && bad == 0 && tbad == 0 && eqbad == 0;
    };
    bool ok = true;
    if (!wmma && !(wmma64 && bn128)) {
        ok = run_case(1, 128, 64, 1.0f) && ok;
        ok = run_case(1, 256, 64, 1.0f) && ok;
        ok = run_case(1, 2560, 512, 0.75f) && ok;
        ok = run_case(2, 256, 64, 1.0f) && ok;
        ok = run_case(1, 10240, 256, 1.0f) && ok;
        if (ptb) {
            ok = run_case(5, 2560, 512, 1.0f) && ok;
            ok = run_case(6, 10240, 64, 1.0f) && ok;
            ok = run_case(7, 128, 37, 0.5f) && ok;
            ok = run_case(8, 1024, 37, 0.75f) && ok;
        }
    } else if (wmma16) {
        ok = run_case(1, 256, 64, 1.0f) && ok;
        ok = run_case(2, 256, 64, 1.0f) && ok;
        ok = run_case(3, 256, 37, 0.75f) && ok;
        ok = run_case(4, 2560, 512, 1.0f) && ok;
        ok = run_case(5, 2560, 512, 1.0f) && ok;
        ok = run_case(6, 10240, 64, 1.0f) && ok;
        ok = run_case(7, 128, 37, 0.5f) && ok;
        ok = run_case(8, 1024, 37, 0.75f) && ok;
        ok = run_case(16, 128, 64, 1.0f) && ok;
        ok = run_case(17, 256, 37, 0.75f) && ok;
    } else if (wmma64) {
        ok = run_case(2, 128, 64, 1.0f) && ok;
        ok = run_case(5, 2560, 512, 1.0f) && ok;
        ok = run_case(8, 10240, 128, 0.75f) && ok;
        ok = run_case(17, 256, 37, 0.5f) && ok;
        ok = run_case(33, 2560, 64, 1.0f) && ok;
        ok = run_case(64, 128, 64, 1.0f) && ok;
        ok = run_case(65, 128, 128, 0.75f) && ok;
        if (bn128) {
            ok = run_case(17, 10240, 128, 0.75f) && ok;
            ok = run_case(64, 2560, 256, 1.0f) && ok;
            ok = run_case(65, 2560, 37, 0.5f) && ok;
        }
    } else {
        ok = run_case(32, 128, 64, 1.0f) && ok;
        ok = run_case(136, 256, 128, 0.75f) && ok;
        if (tiled) ok = run_case(129, 256, 128, 0.5f) && ok;
        ok = run_case(5, 2560, 512, 1.0f) && ok;
        if (bk32) {
            ok = run_case(65, 256, 64, 1.0f) && ok;
            ok = run_case(300, 2560, 512, 0.75f) && ok;
            // L2 M-grouped swizzle (group_n=6; grid_n=8 / grid_n=2 include a partial group).
            ok = run_case(300, 2560, 512, 0.75f, 6u) && ok;
            ok = run_case(136, 256, 128, 0.75f, 6u) && ok;
        }
    }
    return ok;
}

// ---- IRIS_FUSE_VERIFY_GATE_UP selftests (opt-in, default OFF) ----
// Bit-exact device-vs-device check of the BM=16 BN=32 prefetch kernel against the
// already host-pinned matmul_q4_wmma16 (bitdiff=0 across T, IN, OUT incl. OUT tail).
static bool selftest_q4_bn32(VkCtx& ctx, Pipeline& pquant, Pipeline& pbn32, Pipeline& pref, bool tiled) {
    auto run_case = [&](int T, int IN, int OUT, float yscale) -> bool {
        const int ng = IN / 128;
        std::vector<float> Wf((size_t)OUT * IN), Xf((size_t)T * IN);
        for (int o = 0; o < OUT; ++o)
            for (int i = 0; i < IN; ++i)
                Wf[(size_t)o * IN + i] = (((float)((i * 37 + o * 101 + 7) % 71)) - 35.0f) * 0.11f + 0.07f;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < IN; ++i)
                Xf[(size_t)t * IN + i] = std::sin((float)i * 0.13f + (float)t) * 2.0f + (float)(i % 7 - 3) * 0.2f;
        uint64_t nib_row = (uint64_t)IN / 2;
        uint64_t meta_stride = (((uint64_t)ng * 4u) + 15u) & ~15ull;
        uint64_t tile_rows = tiled ? (((uint64_t)(OUT + 63) / 64ull) * 64ull) : (uint64_t)OUT;
        uint64_t nib_total = tile_rows * nib_row;
        uint64_t meta_total = (uint64_t)OUT * meta_stride;
        std::vector<uint8_t> wplanes(nib_total + meta_total, 0);
        std::vector<BlockQ4AffineG128> qrow;
        for (int o = 0; o < OUT; ++o) {
            qrow.clear();
            quantize_q4_affine_g128_row(Wf.data() + (size_t)o * IN, IN, qrow);
            for (int g = 0; g < ng; ++g) {
                uint64_t noff = tiled ? q4_tiled_group_off((uint64_t)o, (uint64_t)g, (uint64_t)ng)
                                      : ((uint64_t)o * nib_row + (uint64_t)g * 64ull);
                std::memcpy(wplanes.data() + noff, qrow[g].qs, 64);
                uint32_t mw = (uint32_t)qrow[g].s | ((uint32_t)qrow[g].m << 16);
                std::memcpy(wplanes.data() + nib_total + (size_t)o * meta_stride + (size_t)g * 4, &mw, 4);
            }
        }
        struct LocalBufGuard {
            VkCtx* c;
            VkBuf* b;
            ~LocalBufGuard() { if (c && b) c->destroy_buffer(*b); }
        };
        VkBuf bw = ctx.create_buffer(wplanes.size(), true); LocalBufGuard g_w{&ctx, &bw};
        VkBuf bx = ctx.create_buffer(Xf.size() * 4, true); LocalBufGuard g_x{&ctx, &bx};
        VkBuf bqd = ctx.create_buffer((size_t)T * IN, true); LocalBufGuard g_qd{&ctx, &bqd};
        VkBuf bqm = ctx.create_buffer((size_t)T * ng * 4, true); LocalBufGuard g_qm{&ctx, &bqm};
        VkBuf by_ref = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_yr{&ctx, &by_ref};
        VkBuf by_new = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_yn{&ctx, &by_new};
        std::memcpy(bw.mapped, wplanes.data(), wplanes.size());
        ctx.upload(bx, Xf.data(), Xf.size() * 4);
        {
            Cmd cmd(ctx);
            PC_QuantQ4 pq{(uint32_t)T, (uint32_t)IN};
            cmd.dispatch(pquant, {&bx, &bqd, &bqm}, &pq, sizeof(pq), (uint32_t)(T * ng), 1, 1);
            PC_Q4 pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                     (uint32_t)(nib_total / 4), (uint32_t)(meta_stride / 4), tiled ? 1u : 0u};
            cmd.dispatch(pref, {&bw, &bw, &bqd, &bqm, &by_ref}, &pc, sizeof(pc),
                         (uint32_t)((OUT + 63) / 64), (uint32_t)((T + 15) / 16), 1);
            cmd.dispatch(pbn32, {&bw, &bw, &bqd, &bqm, &by_new}, &pc, sizeof(pc),
                         (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 15) / 16), 1);
            cmd.submit_wait();
        }
        std::vector<float> gr((size_t)T * OUT), gnv((size_t)T * OUT);
        ctx.download(by_ref, gr.data(), gr.size() * 4);
        ctx.download(by_new, gnv.data(), gnv.size() * 4);
        int bitdiff = 0;
        float maxerr = 0.0f;
        for (size_t i = 0; i < gr.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &gr[i], 4);
            std::memcpy(&b, &gnv[i], 4);
            if (a != b) {
                ++bitdiff;
                float e = std::fabs(gr[i] - gnv[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        std::fprintf(stderr, "  q4 wmma16_pf_bn32 vs wmma16 selftest (T=%d IN=%d OUT=%d yscale=%.2f %s): %s (bitdiff=%d maxerr=%g)\n",
                     T, IN, OUT, yscale, tiled ? "tiled" : "rowmajor",
                     bitdiff == 0 ? "PASS" : "FAIL", bitdiff, maxerr);
        return bitdiff == 0;
    };
    bool ok = true;
    ok = run_case(2, 256, 64, 1.0f) && ok;
    ok = run_case(5, 256, 37, 0.75f) && ok;
    ok = run_case(8, 2560, 256, 1.0f) && ok;
    ok = run_case(16, 512, 37, 1.0f) && ok;
    return ok;
}

// Bit-exact check of the BM=16 BN=32 fused verify gate+up+gelu+L2-quant kernel (y, QD, QM, CNT)
// against unfused matmul_q4_wmma16 (w.gate, w.up) + gelu_mul_quant_q4 (write_yf=1).
static bool selftest_verify_gate_up_l2q(VkCtx& ctx, Pipeline& pquant, Pipeline& pfuse_v,
                                        Pipeline& pmm16, Pipeline& pgeluq4, VkBuf& tab, bool tiled) {
    const int IN = 256, OUT = 256;
    const int ng_in = IN / 128;
    const int ng_out = OUT / 128;
    auto build_w = [&](int seed, std::vector<uint8_t>& wplanes, uint64_t& nib_total, uint64_t& meta_stride) {
        uint64_t nib_row = (uint64_t)IN / 2;
        meta_stride = (((uint64_t)ng_in * 4u) + 15u) & ~15ull;
        uint64_t tile_rows = tiled ? (((uint64_t)(OUT + 63) / 64ull) * 64ull) : (uint64_t)OUT;
        nib_total = tile_rows * nib_row;
        uint64_t meta_total = (uint64_t)OUT * meta_stride;
        wplanes.assign(nib_total + meta_total, 0);
        std::vector<float> Wf((size_t)OUT * IN);
        for (int o = 0; o < OUT; ++o)
            for (int i = 0; i < IN; ++i) {
                int idx = o * IN + i;
                Wf[(size_t)idx] = (((float)((idx * 37 + seed * 101 + 13) % 199)) - 99.0f) * 0.013f;
            }
        std::vector<BlockQ4AffineG128> qrow;
        for (int o = 0; o < OUT; ++o) {
            qrow.clear();
            quantize_q4_affine_g128_row(Wf.data() + (size_t)o * IN, IN, qrow);
            for (int g = 0; g < ng_in; ++g) {
                uint64_t noff = tiled ? q4_tiled_group_off((uint64_t)o, (uint64_t)g, (uint64_t)ng_in)
                                      : ((uint64_t)o * nib_row + (uint64_t)g * 64ull);
                std::memcpy(wplanes.data() + noff, qrow[g].qs, 64);
                uint32_t mw = (uint32_t)qrow[g].s | ((uint32_t)qrow[g].m << 16);
                std::memcpy(wplanes.data() + nib_total + (size_t)o * meta_stride + (size_t)g * 4, &mw, 4);
            }
        }
    };
    std::vector<uint8_t> wg, wu;
    uint64_t nib_g = 0, nib_u = 0, ms_g = 0, ms_u = 0;
    build_w(3, wg, nib_g, ms_g);
    build_w(4, wu, nib_u, ms_u);
    struct LocalBufGuard {
        VkCtx* c;
        VkBuf* b;
        ~LocalBufGuard() { if (c && b) c->destroy_buffer(*b); }
    };
    VkBuf bwg = ctx.create_buffer(wg.size(), true); LocalBufGuard g_wg{&ctx, &bwg};
    VkBuf bwu = ctx.create_buffer(wu.size(), true); LocalBufGuard g_wu{&ctx, &bwu};
    std::memcpy(bwg.mapped, wg.data(), wg.size());
    std::memcpy(bwu.mapped, wu.data(), wu.size());
    bool ok_all = true;
    const int Ts[5] = {2, 5, 8, 15, 16};
    const float ys[2] = {1.0f, 0.75f};
    for (int yi = 0; yi < 2; ++yi) {
        for (int ti = 0; ti < 5; ++ti) {
            const int T = Ts[ti];
            const float yscale = ys[yi];
            std::vector<float> Xf((size_t)T * IN);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < IN; ++i) {
                    int idx = t * IN + i;
                    // Row 1 all-zero exercises the amax == 0.0 quantization path.
                    Xf[(size_t)idx] = (t == 1) ? 0.0f
                        : (std::sin((float)idx * 0.067f + 0.2f) * 1.9f + (float)((idx * 17) % 19 - 9) * 0.04f);
                }
            const size_t cnt_words = (size_t)ng_out;
            VkBuf bx = ctx.create_buffer(Xf.size() * 4, true); LocalBufGuard g_x{&ctx, &bx};
            VkBuf bqd_in = ctx.create_buffer((size_t)T * IN, true); LocalBufGuard g_qdi{&ctx, &bqd_in};
            VkBuf bqm_in = ctx.create_buffer((size_t)T * ng_in * 4, true); LocalBufGuard g_qmi{&ctx, &bqm_in};
            VkBuf by_new = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_yn{&ctx, &by_new};
            VkBuf bqd_new = ctx.create_buffer((size_t)T * OUT, true); LocalBufGuard g_qdn{&ctx, &bqd_new};
            VkBuf bqm_new = ctx.create_buffer((size_t)T * ng_out * 4, true); LocalBufGuard g_qmn{&ctx, &bqm_new};
            VkBuf bcnt = ctx.create_buffer(cnt_words * 4, true); LocalBufGuard g_cnt{&ctx, &bcnt};
            VkBuf by_ref = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_yr{&ctx, &by_ref};
            VkBuf bg_ref = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_gr{&ctx, &bg_ref};
            VkBuf bu_ref = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_ur{&ctx, &bu_ref};
            VkBuf bqd_ref = ctx.create_buffer((size_t)T * OUT, true); LocalBufGuard g_qdr{&ctx, &bqd_ref};
            VkBuf bqm_ref = ctx.create_buffer((size_t)T * ng_out * 4, true); LocalBufGuard g_qmr{&ctx, &bqm_ref};
            std::memset(bcnt.mapped, 0, bcnt.bytes);
            std::memset(by_new.mapped, 0x55, by_new.bytes);
            std::memset(bqd_new.mapped, 0x55, bqd_new.bytes);
            std::memset(bqm_new.mapped, 0x55, bqm_new.bytes);
            ctx.upload(bx, Xf.data(), Xf.size() * 4);
            {
                Cmd cmd(ctx);
                PC_QuantQ4 pq_in{(uint32_t)T, (uint32_t)IN};
                cmd.dispatch(pquant, {&bx, &bqd_in, &bqm_in}, &pq_in, sizeof(pq_in), (uint32_t)(T * ng_in), 1, 1);
                PC_GateUpGelu pg{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                                 (uint32_t)(nib_g / 4), (uint32_t)(nib_u / 4), (uint32_t)(ms_g / 4),
                                 tiled ? 1u : 0u};
                // Dispatch twice back-to-back to verify the 4-WG arrival counter self-resets.
                cmd.dispatch(pfuse_v, {&bwg, &bwg, &bwu, &bwu, &bqd_in, &bqm_in, &by_new, &tab, &bqd_new, &bqm_new, &bcnt},
                             &pg, sizeof(pg), (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 15) / 16), 1, true);
                cmd.dispatch(pfuse_v, {&bwg, &bwg, &bwu, &bwu, &bqd_in, &bqm_in, &by_new, &tab, &bqd_new, &bqm_new, &bcnt},
                             &pg, sizeof(pg), (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 15) / 16), 1, true);
                PC_Q4 pcg{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                          (uint32_t)(nib_g / 4), (uint32_t)(ms_g / 4), tiled ? 1u : 0u};
                cmd.dispatch(pmm16, {&bwg, &bwg, &bqd_in, &bqm_in, &bg_ref}, &pcg, sizeof(pcg),
                             (uint32_t)((OUT + 63) / 64), (uint32_t)((T + 15) / 16), 1, true);
                PC_Q4 pcu = pcg;
                pcu.meta_w_off = (uint32_t)(nib_u / 4);
                pcu.meta_stride_w = (uint32_t)(ms_u / 4);
                cmd.dispatch(pmm16, {&bwu, &bwu, &bqd_in, &bqm_in, &bu_ref}, &pcu, sizeof(pcu),
                             (uint32_t)((OUT + 63) / 64), (uint32_t)((T + 15) / 16), 1, true);
                PC_GeluQ4 pgq{(uint32_t)T, (uint32_t)OUT, 1u};
                cmd.dispatch(pgeluq4, {&bg_ref, &bu_ref, &tab, &bqd_ref, &bqm_ref, &by_ref},
                             &pgq, sizeof(pgq), (uint32_t)(T * ng_out), 1, 1, true);
                cmd.submit_wait();
            }
            std::vector<float> yn((size_t)T * OUT), yr((size_t)T * OUT);
            std::vector<uint8_t> qdn((size_t)T * OUT), qdr((size_t)T * OUT);
            std::vector<uint32_t> qmn((size_t)T * ng_out), qmr((size_t)T * ng_out);
            std::vector<uint32_t> cnt_out(cnt_words);
            ctx.download(by_new, yn.data(), yn.size() * 4);
            ctx.download(by_ref, yr.data(), yr.size() * 4);
            ctx.download(bqd_new, qdn.data(), qdn.size());
            ctx.download(bqd_ref, qdr.data(), qdr.size());
            ctx.download(bqm_new, qmn.data(), qmn.size() * 4);
            ctx.download(bqm_ref, qmr.data(), qmr.size() * 4);
            ctx.download(bcnt, cnt_out.data(), cnt_out.size() * 4);
            int by_bad = 0, qd_bad = 0, qm_bad = 0, cnt_bad = 0;
            for (size_t i = 0; i < yn.size(); ++i) {
                uint32_t a, b;
                std::memcpy(&a, &yn[i], 4);
                std::memcpy(&b, &yr[i], 4);
                if (a != b) ++by_bad;
            }
            for (size_t i = 0; i < qdn.size(); ++i) if (qdn[i] != qdr[i]) ++qd_bad;
            for (size_t i = 0; i < qmn.size(); ++i) if (qmn[i] != qmr[i]) ++qm_bad;
            for (size_t i = 0; i < cnt_out.size(); ++i) if (cnt_out[i] != 0u) ++cnt_bad;
            bool ok = (by_bad == 0 && qd_bad == 0 && qm_bad == 0 && cnt_bad == 0);
            std::fprintf(stderr, "  q4 wmma16 gate_up_gelu_l2q selftest (T=%d IN=%d OUT=%d yscale=%.2f %s): %s (y=%d qd=%d qm=%d cnt=%d)\n",
                         T, IN, OUT, yscale, tiled ? "tiled" : "rowmajor",
                         ok ? "PASS" : "FAIL", by_bad, qd_bad, qm_bad, cnt_bad);
            ok_all = ok_all && ok;
        }
    }
    return ok_all;
}

// ---- IRIS_FWHT_Q3 selftests (opt-in, fail-closed) ----
// selftest_fwht: GPU fwht_rt.comp applies the shared 128-butterfly twice at
// FWHT_SCALE_A (0.0625) — exact fp32 arithmetic gives Y = X/2 bit-exactly on dyadic
// inputs. Compared bit-for-bit against the CPU reference (fwht_rotate128_f32 with
// the same scale, twice), so a pass proves the GPU butterfly is stage-matched to
// the quantizer-side butterfly (the pairing that makes the rotations cancel).
static bool selftest_fwht(VkCtx& ctx, Pipeline& prt) {
    const int G = 6;
    std::vector<float> Xf((size_t)G * 128);
    for (int g = 0; g < G; ++g) {
        for (int i = 0; i < 128; ++i) {
            float v;
            switch (g) {
                case 0: v = 0.0f; break;
                case 1: v = 3.0f; break;
                case 2: v = (float)((i % 16) - 8) * 0.25f; break;
                case 3: v = (i % 2 ? 96.0f : -96.0f) * 0.03125f; break;
                case 4: v = std::sin((float)i * 0.13f) * 2.0f + (float)(i % 5 - 2) * 0.125f; break;
                default: v = (i == 0) ? 1.0e-8f : ((i == 1) ? -2.0f : 0.25f * (float)(i % 5)); break;
            }
            Xf[(size_t)g * 128 + i] = v;
        }
    }
    // CPU reference: same double rotation the kernel performs (exact on dyadic rows)
    std::vector<float> ref = Xf;
    for (int g = 0; g < G; ++g) {
        fwht_rotate128_f32(ref.data() + (size_t)g * 128, FWHT_SCALE_A);
        fwht_rotate128_f32(ref.data() + (size_t)g * 128, FWHT_SCALE_A);
    }
    VkBuf bx = ctx.create_buffer(Xf.size() * 4, true);
    VkBuf by = ctx.create_buffer(Xf.size() * 4, true);
    ctx.upload(bx, Xf.data(), Xf.size() * 4);
    {
        Cmd cmd(ctx);
        cmd.dispatch(prt, {&bx, &by}, nullptr, 0, (uint32_t)G, 1, 1);
        cmd.submit_wait();
    }
    std::vector<float> got(Xf.size());
    ctx.download(by, got.data(), got.size() * 4);
    ctx.destroy_buffer(bx); ctx.destroy_buffer(by);
    int bad = 0; float maxerr = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        int g = (int)(i / 128);
        if (g == 4) {
            float e = std::fabs(got[i] - ref[i]);
            if (e > 2.0e-5f) { ++bad; if (e > maxerr) maxerr = e; }
        } else {
            uint32_t gb, rb; std::memcpy(&gb, &got[i], 4); std::memcpy(&rb, &ref[i], 4);
            if (gb != rb) { ++bad; float e = std::fabs(got[i] - Xf[i]); if (e > maxerr) maxerr = e; }
        }
    }
    std::fprintf(stderr, "    fwht_rt: %d/%zu mismatches (maxerr=%g)\n", bad, got.size(), maxerr);
    return bad == 0;
}

// selftest_q3: fwht_quantize_q4_act planes must be bit-exact vs the CPU reference
// (CPU FWHT in iris_format.hpp -> pinned amax recipe), and matmul_q3 must be
// bit-exact vs the CPU pinned fma-chain reference on the same quantized data.
static bool selftest_q3(VkCtx& ctx, Pipeline& pquant, Pipeline& pmm) {
    auto run_case = [&](int T, int IN, int OUT, float yscale) -> bool {
        const int ng = IN / 128;
        std::vector<float> Wf((size_t)OUT * IN), Xf((size_t)T * IN);
        for (int o = 0; o < OUT; ++o) {
            for (int g = 0; g < ng; ++g) {
                float* dst = Wf.data() + (size_t)o * IN + (size_t)g * 128;
                int mode = (o * 3 + g + 5) % 7;
                for (int i = 0; i < 128; ++i) {
                    if (mode == 0) dst[i] = 0.0f;
                    else if (mode == 1) dst[i] = 3.0f;
                    else if (mode == 2) dst[i] = (i == 0) ? 1.0e-4f : 0.0f;
                    else if (mode == 3) dst[i] = (i == 0) ? -1.5f : ((i == 1) ? 2.5f : 0.1f * i - 5.0f);
                    else dst[i] = (((float)((i * 37 + o * 101 + g * 11 + 7) % 71)) - 35.0f) * 0.11f + 0.07f;
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < ng; ++g) {
                float* dst = Xf.data() + (size_t)t * IN + (size_t)g * 128;
                int mode = (t * 5 + g + 3) % 5;
                for (int i = 0; i < 128; ++i) {
                    if (mode == 0) dst[i] = 0.0f;
                    else if (mode == 1) dst[i] = 3.0f;
                    else if (mode == 2) dst[i] = -(0.5f + 0.03f * i);
                    else if (mode == 3) dst[i] = 1.0e-3f * (float)((i % 9) - 4) * 0.25f;
                    else dst[i] = std::sin((float)i * 0.13f + (float)t + (float)g) * 2.0f + (float)(i % 7 - 3) * 0.2f;
                }
            }
        }
        // host Q3 weight quantization (52 B blocks, verbatim GPU layout)
        uint64_t wrow_words = (uint64_t)ng * 13ull;
        std::vector<uint8_t> wbytes((size_t)OUT * ng * 52, 0);
        std::vector<BlockQ3AffineG128> allq((size_t)OUT * ng), qrow;
        for (int o = 0; o < OUT; ++o) {
            qrow.clear();
            quantize_q3_affine_g128_row(Wf.data() + (size_t)o * IN, IN, qrow);
            for (int g = 0; g < ng; ++g) {
                allq[(size_t)o * ng + g] = qrow[g];
                std::memcpy(wbytes.data() + ((size_t)o * wrow_words + (size_t)g * 13) * 4, &qrow[g], 52);
            }
        }
        // host activation reference: CPU FWHT (identical stage order) then pinned amax recipe
        std::vector<int8_t> qbytes((size_t)T * IN);
        std::vector<uint32_t> ameta((size_t)T * ng);
        std::vector<float> adx((size_t)T * ng);
        std::vector<int> asx((size_t)T * ng);
        std::vector<float> blk(128);
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < ng; ++g) {
                std::memcpy(blk.data(), Xf.data() + (size_t)t * IN + (size_t)g * 128, 128 * sizeof(float));
                fwht_rotate128_f32(blk.data(), FWHT_SCALE_A); // activation-side scale (matches fwht_quantize_q4_act)
                const float* src = blk.data();
                float amax = 0.0f;
                for (int i = 0; i < 128; ++i) { float a = std::fabs(src[i]); if (a > amax) amax = a; }
                float d = 0.0f, id = 0.0f;
                if (amax != 0.0f) { d = div_rn_f32(amax, 127.0f); id = div_rn_f32(127.0f, amax); }
                int Sx = 0;
                for (int i = 0; i < 128; ++i) {
                    int q = 0;
                    if (amax != 0.0f) {
                        float r = round_even_f32(src[i] * id);
                        if (r < -127.0f) r = -127.0f;
                        if (r > 127.0f) r = 127.0f;
                        q = (int)r;
                    }
                    qbytes[(size_t)t * IN + (size_t)g * 128 + i] = (int8_t)q;
                    Sx += q;
                }
                uint32_t dbits = (uint32_t)f32_to_fp16(d);
                ameta[(size_t)t * ng + g] = dbits | ((uint32_t)(uint16_t)(int16_t)Sx << 16);
                adx[(size_t)t * ng + g] = fp16_to_f32((uint16_t)dbits);
                asx[(size_t)t * ng + g] = Sx;
            }
        }
        // host pinned reference output
        std::vector<float> ref((size_t)T * OUT);
        uint8_t u[128];
        for (int t = 0; t < T; ++t) {
            for (int o = 0; o < OUT; ++o) {
                float acc = 0.0f;
                for (int g = 0; g < ng; ++g) {
                    const BlockQ3AffineG128& blkq = allq[(size_t)o * ng + g];
                    unpack_q3_u128(blkq.qs, u);
                    const int8_t* qb = qbytes.data() + (size_t)t * IN + (size_t)g * 128;
                    int U = 0;
                    for (int i = 0; i < 128; ++i) U += (int)qb[i] * (int)u[i];
                    float s = fp16_to_f32(blkq.s);
                    float m = fp16_to_f32(blkq.m);
                    float dx = adx[(size_t)t * ng + g];
                    float sd = s * dx;
                    float md = m * dx;
                    acc = std::fmaf((float)U, sd, acc);
                    acc = std::fmaf((float)asx[(size_t)t * ng + g], md, acc);
                }
                ref[(size_t)t * OUT + o] = acc * yscale;
            }
        }
        VkBuf bw = ctx.create_buffer(wbytes.size(), true);
        VkBuf bx = ctx.create_buffer(Xf.size() * 4, true);
        VkBuf bqd = ctx.create_buffer((size_t)T * IN, true);
        VkBuf bqm = ctx.create_buffer((size_t)T * ng * 4, true);
        VkBuf by = ctx.create_buffer(ref.size() * 4, true);
        std::memcpy(bw.mapped, wbytes.data(), wbytes.size());
        ctx.upload(bx, Xf.data(), Xf.size() * 4);
        int qbad = 0;
        {
            Cmd cmd(ctx);
            PC_QuantQ4 pq{(uint32_t)T, (uint32_t)IN};
            cmd.dispatch(pquant, {&bx, &bqd, &bqm}, &pq, sizeof(pq), (uint32_t)(T * ng), 1, 1);
            cmd.submit_wait();
            std::vector<uint8_t> gotq((size_t)T * IN);
            std::vector<uint32_t> gotm((size_t)T * ng);
            ctx.download(bqd, gotq.data(), gotq.size());
            ctx.download(bqm, gotm.data(), gotm.size() * 4);
            if (std::memcmp(gotq.data(), qbytes.data(), qbytes.size()) != 0) ++qbad;
            if (std::memcmp(gotm.data(), ameta.data(), ameta.size() * 4) != 0) ++qbad;
        }
        {
            Cmd cmd(ctx);
            PC_Q3 pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale};
            cmd.dispatch(pmm, {&bw, &bqd, &bqm, &by}, &pc, sizeof(pc), (uint32_t)((OUT + 7) / 8), (uint32_t)T, 1);
            cmd.submit_wait();
        }
        std::vector<float> got(ref.size());
        ctx.download(by, got.data(), got.size() * 4);
        int bad = 0; float maxerr = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            uint32_t gb, rb;
            std::memcpy(&gb, &got[i], 4);
            std::memcpy(&rb, &ref[i], 4);
            if (gb != rb) {
                ++bad;
                float e = std::fabs(got[i] - ref[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        std::fprintf(stderr, "    q3 decode selftest (T=%d IN=%d OUT=%d yscale=%.2f): qact_bad=%d y_mismatch=%d maxerr=%g\n",
                     T, IN, OUT, yscale, qbad, bad, maxerr);
        ctx.destroy_buffer(bw); ctx.destroy_buffer(bx); ctx.destroy_buffer(bqd);
        ctx.destroy_buffer(bqm); ctx.destroy_buffer(by);
        return qbad == 0 && bad == 0;
    };
    bool ok = true;
    ok = run_case(1, 128, 64, 1.0f) && ok;
    ok = run_case(1, 256, 64, 1.0f) && ok;
    ok = run_case(1, 2560, 512, 0.75f) && ok;
    ok = run_case(2, 256, 64, 1.0f) && ok;
    ok = run_case(1, 10240, 256, 1.0f) && ok;
    ok = run_case(5, 2560, 10240, 1.0f) && ok;
    ok = run_case(8, 128, 37, 0.75f) && ok;
    return ok;
}

// IRIS_FUSE_GATE_UP_GELU selftest: fused dual-B Q4 WMMA gate+up + GELU multiply output
// bit-identical to reference mm_q8(gate) -> mm_q8(up) -> gelu_mul (b_gelu_table LUT).
static bool selftest_gate_up_gelu(VkCtx& ctx, Pipeline& pquant, Pipeline& pfuse, Pipeline& pmm,
                                  Pipeline& pgelu, VkBuf& tab, bool tiled, float yscale) {
    const int T = 129, IN = 256, OUT = 128;
    const int ng = IN / 128;
    auto build_w = [&](int seed, std::vector<uint8_t>& wplanes, uint64_t& nib_total, uint64_t& meta_stride) {
        uint64_t nib_row = (uint64_t)IN / 2;
        meta_stride = (((uint64_t)ng * 4u) + 15u) & ~15ull;
        uint64_t tile_rows = tiled ? (((uint64_t)(OUT + 63) / 64ull) * 64ull) : (uint64_t)OUT;
        nib_total = tile_rows * nib_row;
        uint64_t meta_total = (uint64_t)OUT * meta_stride;
        wplanes.assign(nib_total + meta_total, 0);
        std::vector<float> Wf((size_t)OUT * IN);
        for (int o = 0; o < OUT; ++o) {
            for (int i = 0; i < IN; ++i) {
                int idx = o * IN + i;
                float v = (((float)((idx * 37 + seed * 101 + 13) % 199)) - 99.0f) * 0.013f;
                Wf[(size_t)idx] = v;
            }
        }
        std::vector<BlockQ4AffineG128> qrow;
        for (int o = 0; o < OUT; ++o) {
            qrow.clear();
            quantize_q4_affine_g128_row(Wf.data() + (size_t)o * IN, IN, qrow);
            for (int g = 0; g < ng; ++g) {
                uint64_t noff = tiled ? q4_tiled_group_off((uint64_t)o, (uint64_t)g, (uint64_t)ng)
                                      : ((uint64_t)o * nib_row + (uint64_t)g * 64ull);
                std::memcpy(wplanes.data() + noff, qrow[g].qs, 64);
                uint32_t mw = (uint32_t)qrow[g].s | ((uint32_t)qrow[g].m << 16);
                std::memcpy(wplanes.data() + nib_total + (size_t)o * meta_stride + (size_t)g * 4, &mw, 4);
            }
        }
    };
    std::vector<uint8_t> wg, wu;
    uint64_t nib_g = 0, nib_u = 0, ms_g = 0, ms_u = 0;
    build_w(1, wg, nib_g, ms_g);
    build_w(2, wu, nib_u, ms_u);
    std::vector<float> Xf((size_t)T * IN);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < IN; ++i) {
            int idx = t * IN + i;
            Xf[(size_t)idx] = std::sin((float)idx * 0.071f + 0.3f) * 1.7f + (float)((idx * 13) % 17 - 8) * 0.05f;
        }
    }
    VkBuf bwg = ctx.create_buffer(wg.size(), true);
    VkBuf bwu = ctx.create_buffer(wu.size(), true);
    VkBuf bx = ctx.create_buffer(Xf.size() * 4, true);
    VkBuf bqd = ctx.create_buffer((size_t)T * IN, true);
    VkBuf bqm = ctx.create_buffer((size_t)T * ng * 4, true);
    VkBuf bfused = ctx.create_buffer((size_t)T * OUT * 4, true);
    VkBuf bg = ctx.create_buffer((size_t)T * OUT * 4, true);
    VkBuf bu = ctx.create_buffer((size_t)T * OUT * 4, true);
    VkBuf bref = ctx.create_buffer((size_t)T * OUT * 4, true);
    std::memcpy(bwg.mapped, wg.data(), wg.size());
    std::memcpy(bwu.mapped, wu.data(), wu.size());
    ctx.upload(bx, Xf.data(), Xf.size() * 4);
    {
        Cmd cmd(ctx);
        PC_QuantQ4 pq{(uint32_t)T, (uint32_t)IN};
        cmd.dispatch(pquant, {&bx, &bqd, &bqm}, &pq, sizeof(pq), (uint32_t)(T * ng), 1, 1);
        PC_GateUpGelu pg{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                         (uint32_t)(nib_g / 4), (uint32_t)(nib_u / 4), (uint32_t)(ms_g / 4),
                         tiled ? 1u : 0u};
        cmd.dispatch(pfuse, {&bwg, &bwg, &bwu, &bwu, &bqd, &bqm, &bfused, &tab}, &pg, sizeof(pg),
                     (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 127) / 128), 1);
        PC_Q4 pcg{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                  (uint32_t)(nib_g / 4), (uint32_t)(ms_g / 4), tiled ? 1u : 0u};
        cmd.dispatch(pmm, {&bwg, &bwg, &bqd, &bqm, &bg}, &pcg, sizeof(pcg),
                     (uint32_t)((OUT + 63) / 64), (uint32_t)((T + 127) / 128), 1);
        PC_Q4 pcu = pcg;
        pcu.meta_w_off = (uint32_t)(nib_u / 4);
        pcu.meta_stride_w = (uint32_t)(ms_u / 4);
        cmd.dispatch(pmm, {&bwu, &bwu, &bqd, &bqm, &bu}, &pcu, sizeof(pcu),
                     (uint32_t)((OUT + 63) / 64), (uint32_t)((T + 127) / 128), 1);
        PC_Gelu pgl{(uint32_t)(T * OUT)};
        uint32_t groups = (uint32_t)(T * OUT + 255) / 256;
        cmd.dispatch(pgelu, {&bg, &bu, &bref, &tab}, &pgl, sizeof(pgl), groups, 1, 1);
        cmd.submit_wait();
    }
    std::vector<float> gfused((size_t)T * OUT), gref((size_t)T * OUT);
    ctx.download(bfused, gfused.data(), gfused.size() * 4);
    ctx.download(bref, gref.data(), gref.size() * 4);
    int bad = 0; float maxerr = 0.0f;
    for (size_t i = 0; i < gfused.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &gfused[i], 4);
        std::memcpy(&b, &gref[i], 4);
        if (a != b) {
            ++bad;
            float e = std::fabs(gfused[i] - gref[i]);
            if (e > maxerr) maxerr = e;
        }
    }
    // gelu LUT exactness check on a small fp16 sweep: fused kernel applies the same
    // gelu_table lookup as gelu_mul.comp (bit-identical fp16 LUT + f16_to_f32 conversion).
    std::fprintf(stderr, "  q4 wmma gate_up_gelu selftest (T=%d IN=%d OUT=%d yscale=%.2f %s): %s (y_mismatch=%d maxerr=%g)\n",
                 T, IN, OUT, yscale, tiled ? "tiled" : "rowmajor",
                 bad == 0 ? "PASS" : "FAIL", bad, maxerr);
    ctx.destroy_buffer(bwg); ctx.destroy_buffer(bwu); ctx.destroy_buffer(bx);
    ctx.destroy_buffer(bqd); ctx.destroy_buffer(bqm); ctx.destroy_buffer(bfused);
    ctx.destroy_buffer(bg); ctx.destroy_buffer(bu); ctx.destroy_buffer(bref);
    return bad == 0;
}

static bool selftest_gate_up_gelu_l2q(VkCtx& ctx, Pipeline& pquant, Pipeline& pfuse_l2q,
                                      Pipeline& pfuse_ref, VkBuf& tab, bool tiled, float yscale,
                                      uint32_t group_n = 0u) {
    // T=129 crosses BM=128 boundary; OUT=256 exercises 2 output G=128 groups (8 WGs per M-tile,
    // 16 WGs total) and verifies atomic arrival counter self-reset across 2 back-to-back dispatches
    // (including an all-zero row to exercise the amax == 0.0 branch and optional L2 swizzle group_n).
    const int T = 129, IN = 256, OUT = 256;
    const int ng_in = IN / 128;
    const int ng_out = OUT / 128;
    auto build_w = [&](int seed, std::vector<uint8_t>& wplanes, uint64_t& nib_total, uint64_t& meta_stride) {
        uint64_t nib_row = (uint64_t)IN / 2;
        meta_stride = (((uint64_t)ng_in * 4u) + 15u) & ~15ull;
        uint64_t tile_rows = tiled ? (((uint64_t)(OUT + 63) / 64ull) * 64ull) : (uint64_t)OUT;
        nib_total = tile_rows * nib_row;
        uint64_t meta_total = (uint64_t)OUT * meta_stride;
        wplanes.assign(nib_total + meta_total, 0);
        std::vector<float> Wf((size_t)OUT * IN);
        for (int o = 0; o < OUT; ++o) {
            for (int i = 0; i < IN; ++i) {
                int idx = o * IN + i;
                Wf[(size_t)idx] = (((float)((idx * 37 + seed * 101 + 13) % 199)) - 99.0f) * 0.013f;
            }
        }
        std::vector<BlockQ4AffineG128> qrow;
        for (int o = 0; o < OUT; ++o) {
            qrow.clear();
            quantize_q4_affine_g128_row(Wf.data() + (size_t)o * IN, IN, qrow);
            for (int g = 0; g < ng_in; ++g) {
                uint64_t noff = tiled ? q4_tiled_group_off((uint64_t)o, (uint64_t)g, (uint64_t)ng_in)
                                      : ((uint64_t)o * nib_row + (uint64_t)g * 64ull);
                std::memcpy(wplanes.data() + noff, qrow[g].qs, 64);
                uint32_t mw = (uint32_t)qrow[g].s | ((uint32_t)qrow[g].m << 16);
                std::memcpy(wplanes.data() + nib_total + (size_t)o * meta_stride + (size_t)g * 4, &mw, 4);
            }
        }
    };
    std::vector<uint8_t> wg, wu;
    uint64_t nib_g = 0, nib_u = 0, ms_g = 0, ms_u = 0;
    build_w(3, wg, nib_g, ms_g);
    build_w(4, wu, nib_u, ms_u);
    std::vector<float> Xf((size_t)T * IN);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < IN; ++i) {
            int idx = t * IN + i;
            // Row 7 is all-zero to exercise amax == 0.0 quantization path in L2-resident epilogue.
            Xf[(size_t)idx] = (t == 7) ? 0.0f
                : (std::sin((float)idx * 0.067f + 0.2f) * 1.9f + (float)((idx * 17) % 19 - 9) * 0.04f);
        }
    }
    struct LocalBufGuard {
        VkCtx* c;
        VkBuf* b;
        ~LocalBufGuard() { if (c && b) c->destroy_buffer(*b); }
    };
    const size_t cnt_words = (size_t)((T + 127) / 128) * (size_t)ng_out;
    VkBuf bwg = ctx.create_buffer(wg.size(), true); LocalBufGuard g_wg{&ctx, &bwg};
    VkBuf bwu = ctx.create_buffer(wu.size(), true); LocalBufGuard g_wu{&ctx, &bwu};
    VkBuf bx = ctx.create_buffer(Xf.size() * 4, true); LocalBufGuard g_x{&ctx, &bx};
    VkBuf bqd_in = ctx.create_buffer((size_t)T * IN, true); LocalBufGuard g_qdi{&ctx, &bqd_in};
    VkBuf bqm_in = ctx.create_buffer((size_t)T * ng_in * 4, true); LocalBufGuard g_qmi{&ctx, &bqm_in};
    VkBuf by_l2q = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_yl{&ctx, &by_l2q};
    VkBuf bqd_l2q = ctx.create_buffer((size_t)T * OUT, true); LocalBufGuard g_qdl{&ctx, &bqd_l2q};
    VkBuf bqm_l2q = ctx.create_buffer((size_t)T * ng_out * 4, true); LocalBufGuard g_qml{&ctx, &bqm_l2q};
    VkBuf bcnt = ctx.create_buffer(cnt_words * 4, true); LocalBufGuard g_cnt{&ctx, &bcnt};
    VkBuf by_ref = ctx.create_buffer((size_t)T * OUT * 4, true); LocalBufGuard g_yr{&ctx, &by_ref};
    VkBuf bqd_ref = ctx.create_buffer((size_t)T * OUT, true); LocalBufGuard g_qdr{&ctx, &bqd_ref};
    VkBuf bqm_ref = ctx.create_buffer((size_t)T * ng_out * 4, true); LocalBufGuard g_qmr{&ctx, &bqm_ref};
    std::memcpy(bwg.mapped, wg.data(), wg.size());
    std::memcpy(bwu.mapped, wu.data(), wu.size());
    std::memset(bcnt.mapped, 0, bcnt.bytes);
    std::memset(by_l2q.mapped, 0x55, by_l2q.bytes);
    std::memset(bqd_l2q.mapped, 0x55, bqd_l2q.bytes);
    std::memset(bqm_l2q.mapped, 0x55, bqm_l2q.bytes);
    ctx.upload(bx, Xf.data(), Xf.size() * 4);
    {
        Cmd cmd(ctx);
        PC_QuantQ4 pq_in{(uint32_t)T, (uint32_t)IN};
        cmd.dispatch(pquant, {&bx, &bqd_in, &bqm_in}, &pq_in, sizeof(pq_in), (uint32_t)(T * ng_in), 1, 1);
        PC_GateUpGelu pg{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale,
                         (uint32_t)(nib_g / 4), (uint32_t)(nib_u / 4), (uint32_t)(ms_g / 4),
                         (tiled ? 1u : 0u) | (group_n << 8u)};
        // Dispatch twice back-to-back in one Cmd to verify counter self-reset across layers.
        cmd.dispatch(pfuse_l2q, {&bwg, &bwg, &bwu, &bwu, &bqd_in, &bqm_in, &by_l2q, &tab, &bqd_l2q, &bqm_l2q, &bcnt},
                     &pg, sizeof(pg), (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 127) / 128), 1, true);
        cmd.dispatch(pfuse_l2q, {&bwg, &bwg, &bwu, &bwu, &bqd_in, &bqm_in, &by_l2q, &tab, &bqd_l2q, &bqm_l2q, &bcnt},
                     &pg, sizeof(pg), (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 127) / 128), 1, true);
        cmd.dispatch(pfuse_ref, {&bwg, &bwg, &bwu, &bwu, &bqd_in, &bqm_in, &by_ref, &tab},
                     &pg, sizeof(pg), (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 127) / 128), 1, true);
        PC_QuantQ4 pq_out{(uint32_t)T, (uint32_t)OUT};
        cmd.dispatch(pquant, {&by_ref, &bqd_ref, &bqm_ref}, &pq_out, sizeof(pq_out), (uint32_t)(T * ng_out), 1, 1);
        cmd.submit_wait();
    }
    std::vector<uint32_t> yl((size_t)T * OUT), yr((size_t)T * OUT);
    std::vector<uint8_t> qdl((size_t)T * OUT), qdr((size_t)T * OUT);
    std::vector<uint32_t> qml((size_t)T * ng_out), qmr((size_t)T * ng_out);
    std::vector<uint32_t> cnt_out(cnt_words);
    ctx.download(by_l2q, yl.data(), yl.size() * 4);
    ctx.download(by_ref, yr.data(), yr.size() * 4);
    ctx.download(bqd_l2q, qdl.data(), qdl.size());
    ctx.download(bqd_ref, qdr.data(), qdr.size());
    ctx.download(bqm_l2q, qml.data(), qml.size() * 4);
    ctx.download(bqm_ref, qmr.data(), qmr.size() * 4);
    ctx.download(bcnt, cnt_out.data(), cnt_out.size() * 4);
    int bad_y = 0, bad_qd = 0, bad_qm = 0, bad_cnt = 0;
    for (size_t i = 0; i < yl.size(); ++i) if (yl[i] != yr[i]) ++bad_y;
    for (size_t i = 0; i < qdl.size(); ++i) if (qdl[i] != qdr[i]) ++bad_qd;
    for (size_t i = 0; i < qml.size(); ++i) if (qml[i] != qmr[i]) ++bad_qm;
    for (size_t i = 0; i < cnt_out.size(); ++i) if (cnt_out[i] != 0u) ++bad_cnt;
    bool ok = (bad_y == 0 && bad_qd == 0 && bad_qm == 0 && bad_cnt == 0);
    std::fprintf(stderr, "  q4 wmma gate_up_gelu_l2q selftest (T=%d IN=%d OUT=%d yscale=%.2f %s gn=%u): %s (y=%d qd=%d qm=%d cnt=%d)\n",
                 T, IN, OUT, yscale, tiled ? "tiled" : "rowmajor", group_n,
                 ok ? "PASS" : "FAIL", bad_y, bad_qd, bad_qm, bad_cnt);
    return ok;
}

static bool selftest_rmsnorm_add(VkCtx& ctx, Pipeline& prms, Pipeline& padd, Pipeline& pscale, Pipeline& pfused) {
    const int rows = 3, H = 2560;
    const float eps = 1e-6f;
    std::vector<float> x((size_t)rows * H), w(H), dst0((size_t)rows * H), dst1((size_t)rows * H);
    for (int i = 0; i < rows * H; ++i) {
        x[(size_t)i] = std::sin((float)i * 0.013f) * 1.7f + (float)((i % 7) - 3) * 0.11f;
        dst0[(size_t)i] = std::cos((float)i * 0.017f) * 0.9f + 0.3f;
    }
    for (int i = 0; i < H; ++i) w[(size_t)i] = 0.8f + 0.4f * std::cos((float)i * 0.07f);
    dst1 = dst0;
    VkBuf bx = ctx.create_buffer(x.size() * 4, true);
    VkBuf bw = ctx.create_buffer(w.size() * 4, true);
    VkBuf bd0 = ctx.create_buffer(dst0.size() * 4, true);
    VkBuf bd1 = ctx.create_buffer(dst1.size() * 4, true);
    VkBuf btmp = ctx.create_buffer(dst0.size() * 4, true);
    ctx.upload(bx, x.data(), x.size() * 4);
    ctx.upload(bw, w.data(), w.size() * 4);
    bool ok = true;
    for (int ci = 0; ci < 4; ++ci) {
        uint32_t has_w = (ci & 1) ? 1u : 0u;
        float post_scale = (ci < 2) ? 1.0f : 0.731f;
        ctx.upload(bd0, dst0.data(), dst0.size() * 4);
        ctx.upload(bd1, dst1.data(), dst1.size() * 4);
        Cmd cmd(ctx);
        PC_RmsNorm pr{(uint32_t)rows, (uint32_t)H, eps, has_w};
        cmd.dispatch(prms, {&bx, &btmp, &bw}, &pr, sizeof(pr), (uint32_t)rows, 1, 1);
        PC_Add pa{(uint32_t)(rows * H)};
        cmd.dispatch(padd, {&bd0, &btmp}, &pa, sizeof(pa), (uint32_t)((rows * H + 255) / 256), 1, 1);
        if (post_scale != 1.0f) {
            PC_Scale ps{(uint32_t)(rows * H), post_scale};
            cmd.dispatch(pscale, {&bd0}, &ps, sizeof(ps), (uint32_t)((rows * H + 255) / 256), 1, 1);
        }
        PC_RmsNormAdd pra{(uint32_t)rows, (uint32_t)H, eps, has_w, post_scale};
        cmd.dispatch(pfused, {&bx, &bd1, &bw}, &pra, sizeof(pra), (uint32_t)rows, 1, 1);
        cmd.submit_wait();
        std::vector<float> g0(dst0.size()), g1(dst1.size());
        ctx.download(bd0, g0.data(), g0.size() * 4);
        ctx.download(bd1, g1.data(), g1.size() * 4);
        int bad = 0;
        for (size_t i = 0; i < g0.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &g0[i], 4);
            std::memcpy(&b, &g1[i], 4);
            if (a != b) ++bad;
        }
        std::fprintf(stderr, "  rmsnorm_add_inplace selftest (rows=%d H=%d has_w=%u post_scale=%.3f): %s (mismatch=%d)\n",
                     rows, H, has_w, post_scale, bad == 0 ? "PASS" : "FAIL", bad);
        ok = ok && (bad == 0);
    }
    ctx.destroy_buffer(bx); ctx.destroy_buffer(bw); ctx.destroy_buffer(bd0);
    ctx.destroy_buffer(bd1); ctx.destroy_buffer(btmp);
    return ok;
}

static bool selftest_rmsnorm_quant_q8(VkCtx& ctx, Pipeline& prms, Pipeline& pquant, Pipeline& pfused) {
    struct Case { int rows; int H; };
    const Case cases[] = {{3, 2560}, {2, 96}, {2, 128}, {1, 4096}};
    const float eps = 1e-6f;
    bool ok = true;
    for (const Case& c : cases) {
        const int rows = c.rows, H = c.H;
        const int nb = H / 32;
        std::vector<float> x0((size_t)rows * H), w(H);
        for (size_t i = 0; i < x0.size(); ++i)
            x0[i] = std::sin((float)i * 0.013f) * 1.7f + (float)((int)(i % 9) - 4) * 0.11f;
        for (int i = 0; i < H; ++i)
            w[(size_t)i] = 0.8f + 0.4f * std::cos((float)i * 0.067f);
        VkBuf bx = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bw = ctx.create_buffer(w.size() * 4, true);
        VkBuf by_ref = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bq_ref = ctx.create_buffer((size_t)rows * nb * 9 * 4, true);
        VkBuf bq_f = ctx.create_buffer((size_t)rows * nb * 9 * 4, true);
        ctx.upload(bx, x0.data(), x0.size() * 4);
        ctx.upload(bw, w.data(), w.size() * 4);
        std::vector<uint32_t> fillq((size_t)rows * nb * 9, 0xDEADBEEFu);
        ctx.upload(bq_f, fillq.data(), fillq.size() * 4);
        {
            Cmd cmd(ctx);
            PC_RmsNorm pr{(uint32_t)rows, (uint32_t)H, eps, 1u};
            cmd.dispatch(prms, {&bx, &by_ref, &bw}, &pr, sizeof(pr), (uint32_t)rows, 1, 1);
            PC_QuantQ8 pq{(uint32_t)rows, (uint32_t)H};
            cmd.dispatch(pquant, {&by_ref, &bq_ref}, &pq, sizeof(pq), (uint32_t)((rows * nb + 3) / 4), 1, 1);
            PC_RmsQuantQ8 pf{(uint32_t)rows, (uint32_t)H, eps};
            cmd.dispatch(pfused, {&bx, &bw, &bq_f}, &pf, sizeof(pf), (uint32_t)rows, 1, 1);
            cmd.submit_wait();
        }
        std::vector<uint32_t> ref_q(fillq.size()), got_q(fillq.size());
        ctx.download(bq_ref, ref_q.data(), ref_q.size() * 4);
        ctx.download(bq_f, got_q.data(), got_q.size() * 4);
        int bad_q = 0;
        for (size_t i = 0; i < ref_q.size(); ++i) if (got_q[i] != ref_q[i]) ++bad_q;
        std::fprintf(stderr, "  rmsnorm_quant_q8 selftest (rows=%d H=%d): %s (q=%d)\n",
                     rows, H, bad_q == 0 ? "PASS" : "FAIL", bad_q);
        ok = ok && (bad_q == 0);
        ctx.destroy_buffer(bx); ctx.destroy_buffer(bw); ctx.destroy_buffer(by_ref);
        ctx.destroy_buffer(bq_ref); ctx.destroy_buffer(bq_f);
    }
    return ok;
}

static bool selftest_add_scale_rmsnorm_quant_q8(VkCtx& ctx, Pipeline& prms, Pipeline& padd,
                                                Pipeline& pscale, Pipeline& pquant, Pipeline& pfused) {
    struct Case { int rows; int H; };
    const Case cases[] = {{3, 2560}, {2, 96}, {2, 128}, {1, 4096}};
    const float eps = 1e-6f;
    const float scales[] = {1.0f, 0.731f};
    bool ok = true;
    for (const Case& c : cases) {
        const int rows = c.rows, H = c.H;
        const int nb = H / 32;
        std::vector<float> tmp((size_t)rows * H), x0((size_t)rows * H), w1(H), w2(H);
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp[i] = std::sin((float)i * 0.011f) * 1.9f + (float)((int)(i % 11) - 5) * 0.13f;
            x0[i] = std::cos((float)i * 0.017f) * 0.9f + 0.3f;
        }
        for (int i = 0; i < H; ++i) {
            w1[(size_t)i] = 0.75f + 0.5f * std::cos((float)i * 0.053f);
            w2[(size_t)i] = 0.8f + 0.4f * std::cos((float)i * 0.071f);
        }
        VkBuf btmp = ctx.create_buffer(tmp.size() * 4, true);
        VkBuf bw1 = ctx.create_buffer(w1.size() * 4, true);
        VkBuf bw2 = ctx.create_buffer(w2.size() * 4, true);
        VkBuf bref_y1 = ctx.create_buffer(tmp.size() * 4, true);
        VkBuf bref_x = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bref_y2 = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bq_ref = ctx.create_buffer((size_t)rows * nb * 9 * 4, true);
        VkBuf bx_f = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bq_f = ctx.create_buffer((size_t)rows * nb * 9 * 4, true);
        ctx.upload(btmp, tmp.data(), tmp.size() * 4);
        ctx.upload(bw1, w1.data(), w1.size() * 4);
        ctx.upload(bw2, w2.data(), w2.size() * 4);
        for (float post_scale : scales) {
            ctx.upload(bref_x, x0.data(), x0.size() * 4);
            {
                Cmd cmd(ctx);
                PC_RmsNorm pr1{(uint32_t)rows, (uint32_t)H, eps, 1u};
                cmd.dispatch(prms, {&btmp, &bref_y1, &bw1}, &pr1, sizeof(pr1), (uint32_t)rows, 1, 1);
                PC_Add pa{(uint32_t)(rows * H)};
                cmd.dispatch(padd, {&bref_x, &bref_y1}, &pa, sizeof(pa), (uint32_t)((rows * H + 255) / 256), 1, 1);
                if (post_scale != 1.0f) {
                    PC_Scale ps{(uint32_t)(rows * H), post_scale};
                    cmd.dispatch(pscale, {&bref_x}, &ps, sizeof(ps), (uint32_t)((rows * H + 255) / 256), 1, 1);
                }
                PC_RmsNorm pr2{(uint32_t)rows, (uint32_t)H, eps, 1u};
                cmd.dispatch(prms, {&bref_x, &bref_y2, &bw2}, &pr2, sizeof(pr2), (uint32_t)rows, 1, 1);
                PC_QuantQ8 pq{(uint32_t)rows, (uint32_t)H};
                cmd.dispatch(pquant, {&bref_y2, &bq_ref}, &pq, sizeof(pq), (uint32_t)((rows * nb + 3) / 4), 1, 1);
                cmd.submit_wait();
            }
            std::vector<float> ref_x(x0.size()), got_x(x0.size());
            std::vector<uint32_t> ref_q((size_t)rows * nb * 9), got_q((size_t)rows * nb * 9, 0xDEADBEEFu);
            ctx.download(bref_x, ref_x.data(), ref_x.size() * 4);
            ctx.download(bq_ref, ref_q.data(), ref_q.size() * 4);
            ctx.upload(bx_f, x0.data(), x0.size() * 4);
            ctx.upload(bq_f, got_q.data(), got_q.size() * 4);
            {
                Cmd cmd(ctx);
                PC_AddScaleRmsQ8 pc{(uint32_t)rows, (uint32_t)H, eps, post_scale};
                cmd.dispatch(pfused, {&btmp, &bx_f, &bw1, &bw2, &bq_f}, &pc, sizeof(pc), (uint32_t)rows, 1, 1);
                cmd.submit_wait();
            }
            ctx.download(bx_f, got_x.data(), got_x.size() * 4);
            ctx.download(bq_f, got_q.data(), got_q.size() * 4);
            int bad_x = 0, bad_q = 0;
            for (size_t i = 0; i < got_x.size(); ++i) {
                uint32_t a, b;
                std::memcpy(&a, &got_x[i], 4); std::memcpy(&b, &ref_x[i], 4);
                if (a != b) ++bad_x;
            }
            for (size_t i = 0; i < ref_q.size(); ++i) if (got_q[i] != ref_q[i]) ++bad_q;
            bool case_ok = (bad_x == 0 && bad_q == 0);
            std::fprintf(stderr, "  add_scale_rmsnorm_quant_q8 selftest (rows=%d H=%d post_scale=%.3f): %s (x=%d q=%d)\n",
                         rows, H, post_scale, case_ok ? "PASS" : "FAIL", bad_x, bad_q);
            ok = ok && case_ok;
        }
        ctx.destroy_buffer(btmp); ctx.destroy_buffer(bw1); ctx.destroy_buffer(bw2);
        ctx.destroy_buffer(bref_y1); ctx.destroy_buffer(bref_x); ctx.destroy_buffer(bref_y2);
        ctx.destroy_buffer(bq_ref); ctx.destroy_buffer(bx_f); ctx.destroy_buffer(bq_f);
    }
    return ok;
}

static bool selftest_argmax_rows(VkCtx& ctx, Pipeline& pargmax) {
    const int rows = 5;
    const int V = 1031;
    std::vector<float> log((size_t)rows * V);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < V; ++i)
            log[(size_t)r * V + (size_t)i] = std::sin((float)(r * 131 + i) * 0.037f) * 4.0f;
    }
    // Row 0: distinct peak and runner-up across different lanes + interior NaN skipped.
    log[0 * V + 517] = 12.5f;
    log[0 * V + 802] = 9.25f;
    log[0 * V + 33] = std::numeric_limits<float>::quiet_NaN();
    // Row 1: exact tie on same lane stride (20 and 20+256=276) -> lowest index 20, margin 0.
    log[1 * V + 20] = 15.0f;
    log[1 * V + 276] = 15.0f;
    // Row 2: exact tie across distinct lanes -> lowest index 77, margin 0.
    log[2 * V + 77] = 18.0f;
    log[2 * V + 600] = 18.0f;
    // Row 3: row[0] NaN poison -> index 0, margin 0.
    log[3 * V + 0] = std::numeric_limits<float>::quiet_NaN();
    // Row 4: single finite allowed token (rest -inf) -> finite max1, -inf max2 -> margin 0.
    for (int i = 0; i < V; ++i) log[4 * V + i] = -std::numeric_limits<float>::infinity();
    log[4 * V + 411] = 3.5f;

    VkBuf blog = ctx.create_buffer(log.size() * 4, true);
    VkBuf bout = ctx.create_buffer((size_t)rows * 2 * 8, true);
    ctx.upload(blog, log.data(), log.size() * 4);
    {
        Cmd cmd(ctx);
        PC_Argmax pam{(uint32_t)rows, (uint32_t)V, 0u, 0u, 0u, (uint32_t)rows};
        cmd.dispatch(pargmax, {&blog, &bout, &bout}, &pam, sizeof(pam), (uint32_t)rows, 1, 1);
        cmd.submit_wait();
    }
    std::vector<uint32_t> got((size_t)rows * 4);
    ctx.download(bout, got.data(), got.size() * 4);
    ctx.destroy_buffer(blog);
    ctx.destroy_buffer(bout);

    bool ok = true;
    for (int r = 0; r < rows; ++r) {
        const float* row = log.data() + (size_t)r * V;
        int best = 0;
        float max1 = row[0];
        float max2 = -std::numeric_limits<float>::infinity();
        for (int v = 1; v < V; ++v) {
            const float x = row[v];
            if (x > max1) { max2 = max1; max1 = x; best = v; }
            else if (x > max2) { max2 = x; }
        }
        float m = max1 - max2;
        float ref_margin = (std::isfinite(m) && m > 0.0f) ? m : 0.0f;
        uint32_t got_id = got[2 * (size_t)r + 0];
        uint32_t got_mbits = got[2 * (size_t)(rows + r) + 0];
        uint32_t ref_mbits = 0;
        std::memcpy(&ref_mbits, &ref_margin, 4);
        if ((int)got_id != best || got_mbits != ref_mbits) ok = false;
    }
    std::fprintf(stderr, "  argmax_rows top1+margin selftest (rows=%d V=%d): %s\n",
                 rows, V, ok ? "PASS" : "FAIL");
    return ok;
}

// Selftest for the fused inter-layer kernel: bit-exact vs
// rmsnorm(TMP,W1) -> add_inplace(X) -> [scale_inplace(post_scale)] -> rmsnorm(X,W2) -> quantize_q4_act.
static bool selftest_add_scale_rmsnorm_quant_q4(VkCtx& ctx, Pipeline& prms, Pipeline& padd,
                                                Pipeline& pscale, Pipeline& pquant, Pipeline& pfused) {
    struct Case { int rows; int H; };
    const Case cases[] = {{3, 2560}, {2, 128}, {1, 4096}};
    const float eps = 1e-6f;
    const float scales[] = {1.0f, 0.731f};
    bool ok = true;
    for (const Case& c : cases) {
        const int rows = c.rows, H = c.H;
        const int ng = H / 128;
        std::vector<float> tmp((size_t)rows * H), x0((size_t)rows * H), w1(H), w2(H);
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp[i] = std::sin((float)i * 0.011f) * 1.9f + (float)((int)(i % 11) - 5) * 0.13f;
            x0[i] = std::cos((float)i * 0.017f) * 0.9f + 0.3f;
        }
        for (int i = 0; i < H; ++i) {
            w1[i] = 0.75f + 0.5f * std::cos((float)i * 0.053f);
            w2[i] = 0.8f + 0.4f * std::cos((float)i * 0.071f);
        }
        VkBuf btmp = ctx.create_buffer(tmp.size() * 4, true);
        VkBuf bw1 = ctx.create_buffer(w1.size() * 4, true);
        VkBuf bw2 = ctx.create_buffer(w2.size() * 4, true);
        VkBuf bref_y1 = ctx.create_buffer(tmp.size() * 4, true);
        VkBuf bref_x = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bref_y2 = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bqd_ref = ctx.create_buffer((size_t)rows * H, true);
        VkBuf bqm_ref = ctx.create_buffer((size_t)rows * ng * 4, true);
        VkBuf bx_f = ctx.create_buffer(x0.size() * 4, true);
        VkBuf byn_f = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bqd_f = ctx.create_buffer((size_t)rows * H, true);
        VkBuf bqm_f = ctx.create_buffer((size_t)rows * ng * 4, true);
        ctx.upload(btmp, tmp.data(), tmp.size() * 4);
        ctx.upload(bw1, w1.data(), w1.size() * 4);
        ctx.upload(bw2, w2.data(), w2.size() * 4);
        ctx.upload(bx_f, x0.data(), x0.size() * 4);
        for (float post_scale : scales) {
            for (int wy = 0; wy < 2; ++wy) {
                const uint32_t write_yn = (wy == 1) ? 1u : 0u;
                // Reference sequential kernels.
                ctx.upload(bref_x, x0.data(), x0.size() * 4);
                {
                    Cmd cmd(ctx);
                    PC_RmsNorm pr1{(uint32_t)rows, (uint32_t)H, eps, 1u};
                    cmd.dispatch(prms, {&btmp, &bref_y1, &bw1}, &pr1, sizeof(pr1), (uint32_t)rows, 1, 1);
                    PC_Add pa{(uint32_t)(rows * H)};
                    cmd.dispatch(padd, {&bref_x, &bref_y1}, &pa, sizeof(pa), (uint32_t)((rows * H + 255) / 256), 1, 1);
                    if (post_scale != 1.0f) {
                        PC_Scale ps{(uint32_t)(rows * H), post_scale};
                        cmd.dispatch(pscale, {&bref_x}, &ps, sizeof(ps), (uint32_t)((rows * H + 255) / 256), 1, 1);
                    }
                    PC_RmsNorm pr2{(uint32_t)rows, (uint32_t)H, eps, 1u};
                    cmd.dispatch(prms, {&bref_x, &bref_y2, &bw2}, &pr2, sizeof(pr2), (uint32_t)rows, 1, 1);
                    PC_QuantQ4 pq{(uint32_t)rows, (uint32_t)H};
                    cmd.dispatch(pquant, {&bref_y2, &bqd_ref, &bqm_ref}, &pq, sizeof(pq), (uint32_t)(rows * ng), 1, 1);
                    cmd.submit_wait();
                }
                std::vector<float> ref_x(x0.size()), ref_y2(x0.size());
                std::vector<uint32_t> ref_qd((size_t)rows * H / 4), ref_qm((size_t)rows * ng);
                ctx.download(bref_x, ref_x.data(), ref_x.size() * 4);
                ctx.download(bref_y2, ref_y2.data(), ref_y2.size() * 4);
                ctx.download(bqd_ref, ref_qd.data(), ref_qd.size() * 4);
                ctx.download(bqm_ref, ref_qm.data(), ref_qm.size() * 4);
                // Fused run with sentinels so unwritten regions are detected.
                std::vector<float> sentyn(x0.size(), 123.25f);
                std::vector<uint32_t> fillq((size_t)rows * H / 4, 0xDEADBEEFu);
                std::vector<uint32_t> fillm((size_t)rows * ng, 0xFEEDFACEu);
                ctx.upload(bx_f, x0.data(), x0.size() * 4);
                ctx.upload(byn_f, sentyn.data(), sentyn.size() * 4);
                ctx.upload(bqd_f, fillq.data(), fillq.size() * 4);
                ctx.upload(bqm_f, fillm.data(), fillm.size() * 4);
                {
                    Cmd cmd(ctx);
                    PC_AddScaleRmsQ4 pc{(uint32_t)rows, (uint32_t)H, eps, write_yn, post_scale};
                    cmd.dispatch(pfused, {&btmp, &bx_f, &bw1, &bw2, &bqd_f, &bqm_f, &byn_f},
                                 &pc, sizeof(pc), (uint32_t)rows, 1, 1);
                    cmd.submit_wait();
                }
                std::vector<float> got_x(x0.size()), got_yn(x0.size());
                std::vector<uint32_t> got_qd(ref_qd.size()), got_qm(ref_qm.size());
                ctx.download(bx_f, got_x.data(), got_x.size() * 4);
                ctx.download(byn_f, got_yn.data(), got_yn.size() * 4);
                ctx.download(bqd_f, got_qd.data(), got_qd.size() * 4);
                ctx.download(bqm_f, got_qm.data(), got_qm.size() * 4);
                int bad_x = 0, bad_qd = 0, bad_qm = 0, bad_yn = 0;
                for (size_t i = 0; i < got_x.size(); ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &got_x[i], 4); std::memcpy(&b, &ref_x[i], 4);
                    if (a != b) ++bad_x;
                    if (write_yn) {
                        std::memcpy(&a, &got_yn[i], 4); std::memcpy(&b, &ref_y2[i], 4);
                        if (a != b) ++bad_yn;
                    } else {
                        std::memcpy(&a, &got_yn[i], 4); std::memcpy(&b, &sentyn[i], 4);
                        if (a != b) ++bad_yn;
                    }
                }
                for (size_t i = 0; i < ref_qd.size(); ++i) if (got_qd[i] != ref_qd[i]) ++bad_qd;
                for (size_t i = 0; i < ref_qm.size(); ++i) if (got_qm[i] != ref_qm[i]) ++bad_qm;
                bool case_ok = (bad_x == 0 && bad_qd == 0 && bad_qm == 0 && bad_yn == 0);
                std::fprintf(stderr,
                             "  add_scale_rmsnorm_quant_q4 selftest (rows=%d H=%d post_scale=%.3f write_yn=%u): %s (x=%d qd=%d qm=%d yn=%d)\n",
                             rows, H, post_scale, write_yn, case_ok ? "PASS" : "FAIL", bad_x, bad_qd, bad_qm, bad_yn);
                ok = ok && case_ok;
            }
        }
        ctx.destroy_buffer(btmp); ctx.destroy_buffer(bw1); ctx.destroy_buffer(bw2);
        ctx.destroy_buffer(bref_y1); ctx.destroy_buffer(bref_x); ctx.destroy_buffer(bref_y2);
        ctx.destroy_buffer(bqd_ref); ctx.destroy_buffer(bqm_ref);
        ctx.destroy_buffer(bx_f); ctx.destroy_buffer(byn_f);
        ctx.destroy_buffer(bqd_f); ctx.destroy_buffer(bqm_f);
    }
    return ok;
}

static bool selftest_qkv_norm_rope_kv16(VkCtx& ctx, Pipeline& prms, Pipeline& prope, Pipeline& pf16, Pipeline& pfused) {
    struct Case {
        int T, NH, D, rope_angles, has_w, write_x, write_kv16, pos0;
        float base;
    };
    const Case cases[] = {
        {3, 4, 256, 128, 1, 1, 0, 0, 10000.0f},
        {3, 4, 256, 128, 1, 0, 1, 7, 10000.0f},
        {2, 2, 256,   0, 0, 0, 1, 7, 10000.0f},
        {2, 2, 256, 128, 0, 1, 0, 0, 10000.0f},
        {2, 4, 512,  64, 1, 1, 0, 0, 1000000.0f},
        {2, 4, 512,  64, 1, 0, 1, 5, 1000000.0f},
        {2, 2, 512,   0, 0, 0, 1, 5, 1000000.0f},
        {2, 2, 512, 256, 1, 1, 0, 0, 1000000.0f},
        {3, 2, 256,   0, 1, 1, 0, 0, 10000.0f},   // normalize only (no rope)
        {3, 2, 256, 128, 1, 1, 0, 0, 1.0f},       // base=1: invariant angle path
    };
    const float eps = 1e-6f;
    bool ok = true;
    for (const Case& c : cases) {
        const uint32_t rows = (uint32_t)(c.T * c.NH);
        const uint32_t npairs = rows * ((uint32_t)c.D >> 1u);
        const uint32_t dst_off = c.write_kv16 ? (uint32_t)c.pos0 * (uint32_t)c.NH * ((uint32_t)c.D >> 1u) : 0u;
        const uint32_t kv_words = std::max<uint32_t>(dst_off + npairs, 32u);
        std::vector<float> x0((size_t)rows * c.D), w((size_t)c.D);
        for (size_t i = 0; i < x0.size(); ++i)
            x0[i] = std::sin((float)i * 0.013f) * 1.7f + (float)((int)(i % 7) - 3) * 0.11f;
        for (int i = 0; i < c.D; ++i)
            w[(size_t)i] = 0.8f + 0.4f * std::cos((float)i * 0.07f);
        std::vector<uint32_t> kvsent(kv_words, 0xA5A5A5A5u);

        VkBuf btmp = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bw = ctx.create_buffer(w.size() * 4, true);
        VkBuf bx_ref = ctx.create_buffer(x0.size() * 4, true);
        VkBuf by_ref = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bkv_ref = ctx.create_buffer((size_t)kv_words * 4, true);
        VkBuf bx_f = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bkv_f = ctx.create_buffer((size_t)kv_words * 4, true);
        ctx.upload(bw, w.data(), w.size() * 4);
        ctx.upload(bx_ref, x0.data(), x0.size() * 4);
        ctx.upload(bkv_ref, kvsent.data(), kvsent.size() * 4);
        // Reference: sequential rmsnorm -> rope (in place) -> f32_to_f16.
        {
            Cmd cmd(ctx);
            PC_RmsNorm pr{rows, (uint32_t)c.D, eps, (uint32_t)c.has_w};
            cmd.dispatch(prms, {&bx_ref, &by_ref, &bw}, &pr, sizeof(pr), rows, 1, 1);
            if (c.rope_angles > 0) {
                PC_Rope po{(uint32_t)c.T, (uint32_t)c.NH, (uint32_t)c.D, (uint32_t)c.rope_angles, c.base, (uint32_t)c.pos0};
                uint32_t threads = (uint32_t)c.T * (uint32_t)c.NH * (uint32_t)c.rope_angles;
                uint32_t groups = (threads + 63u) / 64u;
                cmd.dispatch(prope, {&by_ref}, &po, sizeof(po), groups, 1, 1);
            }
            if (c.write_kv16) {
                PC_F32ToF16 pf{npairs, dst_off};
                uint32_t groups = (npairs + 255u) / 256u;
                cmd.dispatch(pf16, {&by_ref, &bkv_ref}, &pf, sizeof(pf), groups, 1, 1);
            }
            cmd.submit_wait();
        }
        std::vector<float> ref_y(x0.size());
        std::vector<uint32_t> ref_kv(kv_words);
        ctx.download(by_ref, ref_y.data(), ref_y.size() * 4);
        ctx.download(bkv_ref, ref_kv.data(), ref_kv.size() * 4);
        // Fused run with sentinels so unexpected writes are detected.
        ctx.upload(bx_f, x0.data(), x0.size() * 4);
        ctx.upload(bkv_f, kvsent.data(), kvsent.size() * 4);
        {
            Cmd cmd(ctx);
            PC_QkvNormRope pc{(uint32_t)c.T, (uint32_t)c.NH, (uint32_t)c.D, eps, (uint32_t)c.has_w,
                              (uint32_t)c.rope_angles, c.base, (uint32_t)c.pos0, (uint32_t)c.write_x,
                              (uint32_t)c.write_kv16, dst_off};
            cmd.dispatch(pfused, {&bx_f, &bw, &bkv_f}, &pc, sizeof(pc), rows, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> got_x(x0.size());
        std::vector<uint32_t> got_kv(kv_words);
        ctx.download(bx_f, got_x.data(), got_x.size() * 4);
        ctx.download(bkv_f, got_kv.data(), got_kv.size() * 4);
        int bad_x = 0, bad_kv = 0;
        const std::vector<float>& exp_x = c.write_x ? ref_y : x0;
        for (size_t i = 0; i < got_x.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &got_x[i], 4);
            std::memcpy(&b, &exp_x[i], 4);
            if (a != b) ++bad_x;
        }
        for (uint32_t i = 0; i < kv_words; ++i) {
            uint32_t exp = c.write_kv16 ? ref_kv[i] : kvsent[i];
            if (got_kv[i] != exp) ++bad_kv;
        }
        bool case_ok = (bad_x == 0 && bad_kv == 0);
        std::fprintf(stderr,
                     "  qkv_norm_rope_kv16 selftest (T=%d NH=%d D=%d rope=%d has_w=%d write_x=%d kv16=%d): %s (x=%d kv=%d)\n",
                     c.T, c.NH, c.D, c.rope_angles, c.has_w, c.write_x, c.write_kv16,
                     case_ok ? "PASS" : "FAIL", bad_x, bad_kv);
        ok = ok && case_ok;
        ctx.destroy_buffer(btmp); ctx.destroy_buffer(bw);
        ctx.destroy_buffer(bx_ref); ctx.destroy_buffer(by_ref); ctx.destroy_buffer(bkv_ref);
        ctx.destroy_buffer(bx_f); ctx.destroy_buffer(bkv_f);
    }
    return ok;
}

static bool selftest_rmsnorm_add_quant_q4(VkCtx& ctx, Pipeline& prms, Pipeline& padd, Pipeline& pquant, Pipeline& pfused) {
    struct Case { int rows; int H; };
    const Case cases[] = {{3, 2560}, {2, 128}, {1, 4096}};
    const float eps = 1e-6f;
    bool ok = true;
    for (const Case& c : cases) {
        const int rows = c.rows, H = c.H;
        const int ng = H / 128;
        std::vector<float> tmp((size_t)rows * H), x0((size_t)rows * H), w(H);
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp[i] = std::sin((float)i * 0.011f) * 1.9f + (float)((int)(i % 11) - 5) * 0.13f;
            x0[i] = std::cos((float)i * 0.017f) * 0.9f + 0.3f;
        }
        for (int i = 0; i < H; ++i) w[i] = 0.8f + 0.4f * std::cos((float)i * 0.071f);
        VkBuf btmp = ctx.create_buffer(tmp.size() * 4, true);
        VkBuf bw = ctx.create_buffer(w.size() * 4, true);
        VkBuf bref_y = ctx.create_buffer(tmp.size() * 4, true);
        VkBuf bref_x = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bqd_ref = ctx.create_buffer((size_t)rows * H, true);
        VkBuf bqm_ref = ctx.create_buffer((size_t)rows * ng * 4, true);
        VkBuf bx_f = ctx.create_buffer(x0.size() * 4, true);
        VkBuf bqd_f = ctx.create_buffer((size_t)rows * H, true);
        VkBuf bqm_f = ctx.create_buffer((size_t)rows * ng * 4, true);
        ctx.upload(btmp, tmp.data(), tmp.size() * 4);
        ctx.upload(bw, w.data(), w.size() * 4);
        ctx.upload(bref_x, x0.data(), x0.size() * 4);
        // Reference: sequential rmsnorm(TMP->Y) -> add_inplace(X += Y) -> quantize_q4_act(X).
        {
            Cmd cmd(ctx);
            PC_RmsNorm pr{(uint32_t)rows, (uint32_t)H, eps, 1u};
            cmd.dispatch(prms, {&btmp, &bref_y, &bw}, &pr, sizeof(pr), (uint32_t)rows, 1, 1);
            PC_Add pa{(uint32_t)(rows * H)};
            cmd.dispatch(padd, {&bref_x, &bref_y}, &pa, sizeof(pa), (uint32_t)((rows * H + 255) / 256), 1, 1);
            PC_QuantQ4 pq{(uint32_t)rows, (uint32_t)H};
            cmd.dispatch(pquant, {&bref_x, &bqd_ref, &bqm_ref}, &pq, sizeof(pq), (uint32_t)(rows * ng), 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> ref_x(x0.size());
        std::vector<uint32_t> ref_qd((size_t)rows * H / 4), ref_qm((size_t)rows * ng);
        ctx.download(bref_x, ref_x.data(), ref_x.size() * 4);
        ctx.download(bqd_ref, ref_qd.data(), ref_qd.size() * 4);
        ctx.download(bqm_ref, ref_qm.data(), ref_qm.size() * 4);
        // Fused run with sentinel-filled outputs.
        std::vector<uint32_t> fillq((size_t)rows * H / 4, 0xDEADBEEFu);
        std::vector<uint32_t> fillm((size_t)rows * ng, 0xFEEDFACEu);
        ctx.upload(bx_f, x0.data(), x0.size() * 4);
        ctx.upload(bqd_f, fillq.data(), fillq.size() * 4);
        ctx.upload(bqm_f, fillm.data(), fillm.size() * 4);
        {
            Cmd cmd(ctx);
            PC_RmsAddQuantQ4 pc{(uint32_t)rows, (uint32_t)H, eps};
            cmd.dispatch(pfused, {&btmp, &bx_f, &bw, &bqd_f, &bqm_f}, &pc, sizeof(pc), (uint32_t)rows, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> got_x(x0.size());
        std::vector<uint32_t> got_qd(ref_qd.size()), got_qm(ref_qm.size());
        ctx.download(bx_f, got_x.data(), got_x.size() * 4);
        ctx.download(bqd_f, got_qd.data(), got_qd.size() * 4);
        ctx.download(bqm_f, got_qm.data(), got_qm.size() * 4);
        int bad_x = 0, bad_qd = 0, bad_qm = 0;
        for (size_t i = 0; i < got_x.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &got_x[i], 4);
            std::memcpy(&b, &ref_x[i], 4);
            if (a != b) ++bad_x;
        }
        for (size_t i = 0; i < ref_qd.size(); ++i) if (got_qd[i] != ref_qd[i]) ++bad_qd;
        for (size_t i = 0; i < ref_qm.size(); ++i) if (got_qm[i] != ref_qm[i]) ++bad_qm;
        bool case_ok = (bad_x == 0 && bad_qd == 0 && bad_qm == 0);
        std::fprintf(stderr, "  rmsnorm_add_quant_q4 selftest (rows=%d H=%d): %s (x=%d qd=%d qm=%d)\n",
                     rows, H, case_ok ? "PASS" : "FAIL", bad_x, bad_qd, bad_qm);
        ok = ok && case_ok;
        ctx.destroy_buffer(btmp); ctx.destroy_buffer(bw);
        ctx.destroy_buffer(bref_y); ctx.destroy_buffer(bref_x);
        ctx.destroy_buffer(bqd_ref); ctx.destroy_buffer(bqm_ref);
        ctx.destroy_buffer(bx_f); ctx.destroy_buffer(bqd_f); ctx.destroy_buffer(bqm_f);
    }
    return ok;
}

static bool selftest_rmsnorm_quant_q4(VkCtx& ctx, Pipeline& prms, Pipeline& pfused, Pipeline& pquant) {
    struct Case { int rows; int H; };
    const Case cases[] = {{3, 2560}, {2, 128}, {1, 4096}};
    const float eps = 1e-6f;
    bool ok = true;
    for (const Case& c : cases) {
        const int rows = c.rows, H = c.H;
        const int ng = H / 128;
        std::vector<float> x((size_t)rows * H), w(H);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = std::sin((float)i * 0.011f) * 1.9f + (float)((int)(i % 11) - 5) * 0.13f;
        for (int i = 0; i < H; ++i)
            w[i] = 0.75f + 0.5f * std::cos((float)i * 0.053f);
        VkBuf bx = ctx.create_buffer(x.size() * 4, true);
        VkBuf bw = ctx.create_buffer(w.size() * 4, true);
        VkBuf bref = ctx.create_buffer(x.size() * 4, true);
        VkBuf bqd_ref = ctx.create_buffer((size_t)rows * H, true);
        VkBuf bqm_ref = ctx.create_buffer((size_t)rows * ng * 4, true);
        VkBuf bqd = ctx.create_buffer((size_t)rows * H, true);
        VkBuf bqm = ctx.create_buffer((size_t)rows * ng * 4, true);
        VkBuf byn = ctx.create_buffer(x.size() * 4, true);
        ctx.upload(bx, x.data(), x.size() * 4);
        ctx.upload(bw, w.data(), w.size() * 4);
        // Reference: sequential rmsnorm -> quantize_q4_act.
        {
            Cmd cmd(ctx);
            PC_RmsNorm pr{(uint32_t)rows, (uint32_t)H, eps, 1u};
            cmd.dispatch(prms, {&bx, &bref, &bw}, &pr, sizeof(pr), (uint32_t)rows, 1, 1);
            PC_QuantQ4 pq{(uint32_t)rows, (uint32_t)H};
            cmd.dispatch(pquant, {&bref, &bqd_ref, &bqm_ref}, &pq, sizeof(pq), (uint32_t)(rows * ng), 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> ref_y(x.size());
        std::vector<uint32_t> ref_qd((size_t)rows * H / 4), ref_qm((size_t)rows * ng);
        ctx.download(bref, ref_y.data(), ref_y.size() * 4);
        ctx.download(bqd_ref, ref_qd.data(), ref_qd.size() * 4);
        ctx.download(bqm_ref, ref_qm.data(), ref_qm.size() * 4);

        int bad1_qd = 0, bad1_qm = 0, bad1_y = 0;
        {
            std::vector<float> sent(x.size(), 0.0f);
            ctx.upload(byn, sent.data(), sent.size() * 4);
            Cmd cmd(ctx);
            PC_RmsQuantQ4 pq{(uint32_t)rows, (uint32_t)H, eps, 1u};
            cmd.dispatch(pfused, {&bx, &bw, &bqd, &bqm, &byn}, &pq, sizeof(pq), (uint32_t)rows, 1, 1);
            cmd.submit_wait();
            std::vector<uint32_t> gqd(ref_qd.size()), gqm(ref_qm.size());
            std::vector<float> gy(x.size());
            ctx.download(bqd, gqd.data(), gqd.size() * 4);
            ctx.download(bqm, gqm.data(), gqm.size() * 4);
            ctx.download(byn, gy.data(), gy.size() * 4);
            for (size_t i = 0; i < ref_qd.size(); ++i) if (gqd[i] != ref_qd[i]) ++bad1_qd;
            for (size_t i = 0; i < ref_qm.size(); ++i) if (gqm[i] != ref_qm[i]) ++bad1_qm;
            for (size_t i = 0; i < ref_y.size(); ++i) {
                uint32_t a, b; std::memcpy(&a, &gy[i], 4); std::memcpy(&b, &ref_y[i], 4);
                if (a != b) ++bad1_y;
            }
        }
        int bad0_qd = 0, bad0_qm = 0, bad0_y = 0;
        {
            // Sentinel-fill outputs so uncovered writes are caught; write_y=0 must leave YN untouched.
            std::vector<uint32_t> fillq((size_t)rows * H / 4, 0xDEADBEEFu);
            std::vector<uint32_t> fillm((size_t)rows * ng, 0xFEEDFACEu);
            std::vector<float> sent(x.size());
            for (size_t i = 0; i < sent.size(); ++i) sent[i] = 123.25f + (float)(i % 97) * 0.5f;
            ctx.upload(bqd, fillq.data(), fillq.size() * 4);
            ctx.upload(bqm, fillm.data(), fillm.size() * 4);
            ctx.upload(byn, sent.data(), sent.size() * 4);
            Cmd cmd(ctx);
            PC_RmsQuantQ4 pq{(uint32_t)rows, (uint32_t)H, eps, 0u};
            cmd.dispatch(pfused, {&bx, &bw, &bqd, &bqm, &byn}, &pq, sizeof(pq), (uint32_t)rows, 1, 1);
            cmd.submit_wait();
            std::vector<uint32_t> gqd(ref_qd.size()), gqm(ref_qm.size());
            std::vector<float> gy(x.size());
            ctx.download(bqd, gqd.data(), gqd.size() * 4);
            ctx.download(bqm, gqm.data(), gqm.size() * 4);
            ctx.download(byn, gy.data(), gy.size() * 4);
            for (size_t i = 0; i < ref_qd.size(); ++i) if (gqd[i] != ref_qd[i]) ++bad0_qd;
            for (size_t i = 0; i < ref_qm.size(); ++i) if (gqm[i] != ref_qm[i]) ++bad0_qm;
            for (size_t i = 0; i < sent.size(); ++i) {
                uint32_t a, b; std::memcpy(&a, &gy[i], 4); std::memcpy(&b, &sent[i], 4);
                if (a != b) ++bad0_y;
            }
        }
        bool case_ok = (bad1_qd == 0 && bad1_qm == 0 && bad1_y == 0 &&
                        bad0_qd == 0 && bad0_qm == 0 && bad0_y == 0);
        std::fprintf(stderr, "  rmsnorm_quant_q4 selftest (rows=%d H=%d): %s (write_y=1 qd=%d qm=%d y=%d; write_y=0 qd=%d qm=%d yn_touched=%d)\n",
                     rows, H, case_ok ? "PASS" : "FAIL", bad1_qd, bad1_qm, bad1_y, bad0_qd, bad0_qm, bad0_y);
        ok = ok && case_ok;
        ctx.destroy_buffer(bx); ctx.destroy_buffer(bw); ctx.destroy_buffer(bref);
        ctx.destroy_buffer(bqd_ref); ctx.destroy_buffer(bqm_ref);
        ctx.destroy_buffer(bqd); ctx.destroy_buffer(bqm); ctx.destroy_buffer(byn);
    }
    return ok;
}

static bool selftest_gather_cols(VkCtx& ctx, Pipeline& pg) {
    const int T = 5, IN = 2560, K = 37, Kpad = 64;
    std::vector<float> X((size_t)T * IN);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float)i * 0.017f) * 2.0f;
    std::vector<uint16_t> idx(K);
    for (int k = 0; k < K; ++k) idx[k] = (uint16_t)((k * 53 + 7) % IN);
    VkBuf bx = ctx.create_buffer(X.size() * 4, true);
    uint64_t idx_bytes = ((uint64_t)K * 2 + 3) / 4 * 4;
    VkBuf bi = ctx.create_buffer(idx_bytes, true);
    VkBuf by = ctx.create_buffer((size_t)T * Kpad * 4, true);
    ctx.upload(bx, X.data(), X.size() * 4);
    std::memset(bi.mapped, 0, idx_bytes);
    std::memcpy(bi.mapped, idx.data(), K * 2);
    PC_Gather pc{(uint32_t)T, (uint32_t)IN, (uint32_t)K, (uint32_t)Kpad};
    {
        Cmd cmd(ctx);
        cmd.dispatch(pg, {&bx, &bi, &by}, &pc, sizeof(pc), (uint32_t)((T * Kpad + 255) / 256), 1, 1);
        cmd.submit_wait();
    }
    std::vector<float> got((size_t)T * Kpad);
    ctx.download(by, got.data(), got.size() * 4);
    int bad = 0;
    for (int t = 0; t < T; ++t) for (int k = 0; k < Kpad; ++k) {
        float ref = (k < K) ? X[(size_t)t * IN + idx[k]] : 0.0f;
        if (got[(size_t)t * Kpad + k] != ref) ++bad;
    }
    std::fprintf(stderr, "  gather_cols selftest (T=%d IN=%d K=%d Kpad=%d): %s (mismatch=%d)\n",
                 T, IN, K, Kpad, bad == 0 ? "PASS" : "FAIL", bad);
    ctx.destroy_buffer(bx); ctx.destroy_buffer(bi); ctx.destroy_buffer(by);
    return bad == 0;
}

static bool selftest_side_fused(VkCtx& ctx, Pipeline& pfused, Pipeline& pgather, Pipeline& pquant) {
    auto run_case = [&](int T, int IN, int OUT, int K, int Kpad, bool zero_x, bool bitcmp) -> bool {
        std::vector<float> X((size_t)T * IN), S((size_t)OUT * Kpad, 0.0f);
        for (size_t i = 0; i < X.size(); ++i) X[i] = zero_x ? 0.0f : (std::cos((float)i * 0.021f) * 1.3f);
        for (int o = 0; o < OUT; ++o) for (int k = 0; k < K; ++k)
            S[(size_t)o * Kpad + k] = std::sin((float)(o * 37 + k * 11) * 0.031f) * 0.05f;
        std::vector<BlockQ8_0> sq;
        quantize_q8_0_row(S.data(), S.size(), sq);
        std::vector<uint32_t> sbuf((size_t)OUT * (Kpad / 32) * 9, 0);
        for (size_t b = 0; b < sq.size(); ++b) {
            uint32_t* d = sbuf.data() + b * 9;
            d[0] = sq[b].d;
            for (int w = 0; w < 8; ++w) {
                uint32_t word = 0;
                for (int k = 0; k < 4; ++k) word |= (uint32_t)(uint8_t)sq[b].qs[w * 4 + k] << (8 * k);
                d[1 + w] = word;
            }
        }
        std::vector<uint16_t> idx(K);
        for (int k = 0; k < K; ++k) idx[k] = (uint16_t)((k * 3 + 5) % IN);
        uint64_t idx_bytes = ((uint64_t)K * 2 + 3) / 4 * 4;
        VkBuf bs = ctx.create_buffer(sbuf.size() * 4, true);
        VkBuf bi = ctx.create_buffer(idx_bytes, true);
        VkBuf bx = ctx.create_buffer(X.size() * 4, true);
        VkBuf by = ctx.create_buffer((size_t)T * OUT * 4, true);
        VkBuf bd = ctx.create_buffer(4u * 9u * 4u, true);
        std::memcpy(bs.mapped, sbuf.data(), sbuf.size() * 4);
        std::memset(bi.mapped, 0, idx_bytes);
        std::memcpy(bi.mapped, idx.data(), K * 2);
        ctx.upload(bx, X.data(), X.size() * 4);
        std::memset(by.mapped, 0, (size_t)T * OUT * 4);
        std::memset(bd.mapped, 0, 4u * 9u * 4u);
        {
            Cmd cmd(ctx);
            PC_Side ps{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, (uint32_t)K, (uint32_t)Kpad, bitcmp ? 1u : 0u};
            cmd.dispatch(pfused, {&bx, &bi, &bs, &by, &bd}, &ps, sizeof(ps), (uint32_t)((OUT + 127) / 128), (uint32_t)T, 1);
            cmd.submit_wait();
        }
        std::vector<float> got((size_t)T * OUT);
        ctx.download(by, got.data(), got.size() * 4);
        std::vector<float> side_deq((size_t)OUT * Kpad, 0.0f);
        for (int o = 0; o < OUT; ++o) for (int b = 0; b < Kpad / 32; ++b) {
            const BlockQ8_0& blk = sq[(size_t)o * (Kpad / 32) + b];
            float d = fp16_to_f32(blk.d);
            for (int j = 0; j < 32; ++j) side_deq[(size_t)o * Kpad + b * 32 + j] = d * (float)blk.qs[j];
        }
        float maxerr = 0.0f, maxref = 1.0f;
        for (int t = 0; t < T; ++t) for (int o = 0; o < OUT; ++o) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) ref += X[(size_t)t * IN + idx[k]] * side_deq[(size_t)o * Kpad + k];
            float e = std::fabs(got[(size_t)t * OUT + o] - ref);
            if (e > maxerr) maxerr = e;
            if (std::fabs(ref) > maxref) maxref = std::fabs(ref);
        }
        bool ok = maxerr <= 2.0e-3f * maxref;
        bool qok = true;
        if (bitcmp) {
            VkBuf bxd = ctx.create_buffer((size_t)T * Kpad * 4, true);
            VkBuf bxq = ctx.create_buffer((size_t)T * (Kpad / 32) * 9 * 4, true);
            {
                Cmd cmd(ctx);
                PC_Gather pcg{(uint32_t)T, (uint32_t)IN, (uint32_t)K, (uint32_t)Kpad};
                cmd.dispatch(pgather, {&bx, &bi, &bxd}, &pcg, sizeof(pcg), (uint32_t)((T * Kpad + 255) / 256), 1, 1);
                PC_QuantQ8 pq{(uint32_t)T, (uint32_t)Kpad};
                cmd.dispatch(pquant, {&bxd, &bxq}, &pq, sizeof(pq), (uint32_t)((T * (Kpad / 32) + 3) / 4), 1, 1);
                cmd.submit_wait();
            }
            std::vector<uint32_t> dbg(4u * 9u), xq((size_t)T * (Kpad / 32) * 9);
            ctx.download(bd, dbg.data(), dbg.size() * 4);
            ctx.download(bxq, xq.data(), xq.size() * 4);
            for (int b = 0; b < Kpad / 32; ++b) for (int w = 0; w < 9; ++w)
                if (dbg[b * 9 + w] != xq[b * 9 + w]) qok = false;
            ctx.destroy_buffer(bxd); ctx.destroy_buffer(bxq);
        }
        bool pass = ok && qok;
        std::fprintf(stderr, "  side fused selftest (T=%d IN=%d OUT=%d K=%d Kpad=%d zero=%d bitcmp=%d): %s (maxerr=%g qok=%d)\n",
                     T, IN, OUT, K, Kpad, (int)zero_x, (int)bitcmp, pass ? "PASS" : "FAIL", maxerr, (int)qok);
        ctx.destroy_buffer(bs); ctx.destroy_buffer(bi); ctx.destroy_buffer(bx);
        ctx.destroy_buffer(by); ctx.destroy_buffer(bd);
        return pass;
    };
    bool ok = true;
    ok = run_case(1, 128, 64, 32, 32, false, true) && ok;
    ok = run_case(1, 128, 64, 37, 128, false, true) && ok;
    ok = run_case(1, 128, 64, 1, 32, true, true) && ok;
    ok = run_case(5, 128, 64, 37, 128, false, false) && ok;
    return ok;
}

static bool selftest_q4_embed(VkCtx& ctx, Pipeline& pemb, bool tiled = false) {
    const int rows = 6, H = 2560;
    const int ng = H / 128;
    std::vector<float> Wf((size_t)rows * H);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < ng; ++g) {
            float* dst = Wf.data() + (size_t)r * H + (size_t)g * 128;
            int mode = (r * 3 + g + 1) % 6;
            for (int i = 0; i < 128; ++i) {
                if (mode == 0) dst[i] = 0.0f;
                else if (mode == 1) dst[i] = 3.0f;
                else if (mode == 2) dst[i] = (i == 0) ? 1.0e-4f : 0.0f;
                else if (mode == 3) dst[i] = (i == 0) ? -1.5f : ((i == 1) ? 2.5f : 0.1f * i - 5.0f);
                else dst[i] = (((float)((i * 37 + r * 101 + g * 11 + 3) % 71)) - 35.0f) * 0.11f + 0.07f;
            }
        }
    }
    std::vector<BlockQ4AffineG128> allq((size_t)rows * ng), qrow;
    uint64_t nib_row = (uint64_t)H / 2;
    uint64_t meta_stride = (((uint64_t)ng * 4u) + 15u) & ~15ull;
    uint64_t tile_rows = tiled ? (((uint64_t)(rows + 63) / 64ull) * 64ull) : (uint64_t)rows;
    uint64_t nib_total = tile_rows * nib_row;
    uint64_t meta_total = tile_rows * meta_stride;
    std::vector<uint8_t> wp(nib_total + meta_total, 0);
    for (int r = 0; r < rows; ++r) {
        qrow.clear();
        quantize_q4_affine_g128_row(Wf.data() + (size_t)r * H, H, qrow);
        for (int g = 0; g < ng; ++g) {
            allq[(size_t)r * ng + g] = qrow[g];
            uint64_t noff = tiled ? q4_tiled_group_off((uint64_t)r, (uint64_t)g, (uint64_t)ng)
                                  : ((uint64_t)r * nib_row + (uint64_t)g * 64ull);
            std::memcpy(wp.data() + noff, qrow[g].qs, 64);
            uint32_t mw = (uint32_t)qrow[g].s | ((uint32_t)qrow[g].m << 16);
            std::memcpy(wp.data() + nib_total + (size_t)r * meta_stride + (size_t)g * 4, &mw, 4);
        }
    }
    const int T = 4;
    std::vector<int32_t> ids = {4, 0, 5, 2};
    const float scale = std::sqrt((float)H);
    std::vector<float> ref((size_t)T * H);
    uint8_t u[128];
    for (int t = 0; t < T; ++t) {
        int id = ids[t];
        for (int g = 0; g < ng; ++g) {
            const BlockQ4AffineG128& blk = allq[(size_t)id * ng + g];
            unpack_q4_nibbles128(blk.qs, u);
            float s = fp16_to_f32(blk.s), m = fp16_to_f32(blk.m);
            for (int i = 0; i < 128; ++i) {
                float w = std::fmaf(s, (float)u[i], m);
                ref[(size_t)t * H + g * 128 + i] = w * scale;
            }
        }
    }
    VkBuf bw = ctx.create_buffer(wp.size(), true);
    std::memcpy(bw.mapped, wp.data(), wp.size());
    VkBuf bid = ctx.create_buffer(ids.size() * 4, true);
    std::memcpy(bid.mapped, ids.data(), ids.size() * 4);
    VkBuf by = ctx.create_buffer(ref.size() * 4, true);
    {
        Cmd cmd(ctx);
        PC_EmbedQ4 pc{(uint32_t)T, (uint32_t)H, scale, (uint32_t)(nib_total / 4), (uint32_t)(meta_stride / 4), tiled ? 1u : 0u};
        cmd.dispatch(pemb, {&bw, &bw, &bid, &by}, &pc, sizeof(pc), (uint32_t)T, 1, 1);
        cmd.submit_wait();
    }
    std::vector<float> got(ref.size());
    ctx.download(by, got.data(), got.size() * 4);
    int bad = 0; float maxerr = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t gb, rb;
        std::memcpy(&gb, &got[i], 4); std::memcpy(&rb, &ref[i], 4);
        if (gb != rb) { ++bad; float e = std::fabs(got[i] - ref[i]); if (e > maxerr) maxerr = e; }
    }
    std::fprintf(stderr, "  q4 %sembed selftest (T=%d H=%d rows=%d): %s (mismatch=%d maxerr=%g)\n",
                 tiled ? "tiled " : "", T, H, rows, bad == 0 ? "PASS" : "FAIL", bad, maxerr);
    ctx.destroy_buffer(bw); ctx.destroy_buffer(bid); ctx.destroy_buffer(by);
    return bad == 0;
}

static bool selftest_decode_attn(VkCtx& ctx, Pipeline& p256, Pipeline& p512, Pipeline& pcomb) {
    auto run_case = [&](int D, uint32_t pos0, uint32_t sliding, uint32_t splits, int NKV, int NH, uint32_t seq_override = 0u) -> bool {
        int seq = (seq_override != 0u) ? (int)seq_override : ((int)pos0 + 1);
        std::vector<float> Q((size_t)NH * D);
        for (int h = 0; h < NH; ++h)
            for (int d = 0; d < D; ++d)
                Q[(size_t)h * D + d] = std::sin((float)(h * D + d) * 0.017f + 0.3f) * 0.5f;
        std::vector<uint16_t> Kh((size_t)seq * NKV * D), Vh((size_t)seq * NKV * D);
        for (size_t i = 0; i < Kh.size(); ++i) {
            float kv = std::sin((float)i * 0.011f + 0.7f) * 0.4f;
            float vv = std::cos((float)i * 0.013f - 0.2f) * 0.3f;
            Kh[i] = f32_to_fp16(kv);
            Vh[i] = f32_to_fp16(vv);
        }
        uint32_t gqa = (uint32_t)(NH / NKV);
        uint32_t lo = 0u;
        if (sliding != 0u && pos0 + 1u > sliding) lo = pos0 + 1u - sliding;
        uint32_t end = std::min(pos0 + 1u, (uint32_t)seq);
        std::vector<float> ref((size_t)NH * D, 0.0f);
        std::vector<float> sc(seq);
        std::vector<float> kf(seq);
        for (int h = 0; h < NH; ++h) {
            uint32_t kh = (uint32_t)h / gqa;
            float mx = -1e30f;
            for (uint32_t kv = lo; kv < end; ++kv) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d)
                    dot += Q[(size_t)h * D + d] * fp16_to_f32(Kh[((size_t)kv * NKV + kh) * D + d]);
                sc[kv] = dot;
                if (dot > mx) mx = dot;
            }
            float sum = 0.0f;
            for (uint32_t kv = lo; kv < end; ++kv) { sc[kv] = std::exp(sc[kv] - mx); sum += sc[kv]; }
            float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t kv = lo; kv < end; ++kv)
                    acc += sc[kv] * inv * fp16_to_f32(Vh[((size_t)kv * NKV + kh) * D + d]);
                ref[(size_t)h * D + d] = acc;
            }
        }
        VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bk = ctx.create_buffer(Kh.size() * 2, true);
        VkBuf bv = ctx.create_buffer(Vh.size() * 2, true);
        VkBuf bpo = ctx.create_buffer((size_t)splits * NH * D * 4, true);
        VkBuf bpml = ctx.create_buffer((size_t)splits * NH * 2 * 4, true);
        VkBuf bo = ctx.create_buffer(ref.size() * 4, true);
        ctx.upload(bq, Q.data(), Q.size() * 4);
        ctx.upload(bk, Kh.data(), Kh.size() * 2);
        ctx.upload(bv, Vh.data(), Vh.size() * 2);
        {
            Cmd cmd(ctx);
            PC_DecAttn pd{pos0, (uint32_t)seq, sliding, splits, (uint32_t)NKV, (uint32_t)NH, 1.0f, 0u, 0u};
            Pipeline& pda = (D == 512) ? p512 : p256;
            cmd.dispatch(pda, {&bq, &bk, &bv, &bpo, &bpml}, &pd, sizeof(pd), splits * (uint32_t)NKV, 1, 1);
            PC_DecCombine pc{splits, (uint32_t)NH, (uint32_t)D, 0u};
            cmd.dispatch(pcomb, {&bpo, &bpml, &bo}, &pc, sizeof(pc), (uint32_t)NH, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> got(ref.size());
        ctx.download(bo, got.data(), got.size() * 4);
        float maxerr = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i)
            maxerr = std::max(maxerr, std::fabs(got[i] - ref[i]));
        bool ok = maxerr <= 2.0e-4f;
        std::fprintf(stderr, "  decode attn selftest (D=%d pos0=%u sliding=%u splits=%u NKV=%d NH=%d): %s (maxerr=%g tol=2e-4)\n",
                     D, pos0, sliding, splits, NKV, NH, ok ? "PASS" : "FAIL", maxerr);
        ctx.destroy_buffer(bq); ctx.destroy_buffer(bk); ctx.destroy_buffer(bv);
        ctx.destroy_buffer(bpo); ctx.destroy_buffer(bpml); ctx.destroy_buffer(bo);
        return ok;
    };
    bool ok = run_case(256, 37u, 17u, 5u, 2, 8);
    ok = run_case(512, 63u, 0u, 7u, 2, 8) && ok;
    ok = run_case(256, 3u, 0u, 6u, 2, 8, 100u) && ok; // end=min(pos0+1,seq) clamp + empty splits
    ok = run_case(256, 31u, 32u, 1u, 2, 8) && ok;      // exact boundary pos0+1 == sliding, production split count
    ok = run_case(256, 95u, 0u, 3u, 2, 8) && ok;       // production split formula (len96 -> 3)
    return ok;
}

static bool selftest_decode_attn_tbatch(VkCtx& ctx, Pipeline& p256b, Pipeline& p512b, Pipeline& pcomb_b,
                                        Pipeline& p256, Pipeline& p512, Pipeline& pcomb) {
    auto run_case = [&](int D, uint32_t T, uint32_t pos0, uint32_t sliding, uint32_t seq_override = 0u) -> bool {
        const uint32_t NKV = 2u, NH = 8u;
        const uint32_t seq = (seq_override != 0u) ? seq_override : (pos0 + T);
        std::vector<float> Q((size_t)T * NH * D);
        for (uint32_t t = 0u; t < T; ++t)
            for (uint32_t h = 0u; h < NH; ++h)
                for (int d = 0; d < D; ++d)
                    Q[((size_t)t * NH + h) * D + d] =
                        std::sin((float)(h * D + d) * 0.017f + 0.3f + 0.11f * (float)t) * 0.5f;
        std::vector<uint16_t> Kh((size_t)seq * NKV * D), Vh((size_t)seq * NKV * D);
        for (size_t i = 0; i < Kh.size(); ++i) {
            float ramp = 1.0f + 0.05f * (float)(i / 512u); // moves the running max across splits
            Kh[i] = f32_to_fp16(std::sin((float)i * 0.011f + 0.7f) * 0.4f * ramp);
            Vh[i] = f32_to_fp16(std::cos((float)i * 0.013f - 0.2f) * 0.3f);
        }
        // Exact legacy per-token split bounds.
        std::vector<uint32_t> sp(T);
        uint32_t splits_max = 1u;
        for (uint32_t t = 0u; t < T; ++t) {
            uint32_t pos_t = pos0 + t;
            uint32_t lo = (sliding != 0u && pos_t + 1u > sliding) ? (pos_t + 1u - sliding) : 0u;
            uint32_t end = std::min<uint32_t>(pos_t + 1u, seq);
            uint32_t len = (end > lo) ? (end - lo) : 0u;
            uint32_t splits = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (len + 31u) / 32u));
            if (len > 0u && splits > len) splits = len;
            sp[t] = splits;
            if (splits > splits_max) splits_max = splits;
        }
        VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bk = ctx.create_buffer(Kh.size() * 2, true);
        VkBuf bv = ctx.create_buffer(Vh.size() * 2, true);
        VkBuf bpo_leg = ctx.create_buffer((size_t)64 * NH * D * 4, true);
        VkBuf bpml_leg = ctx.create_buffer((size_t)64 * NH * 2 * 4, true);
        VkBuf bo_leg = ctx.create_buffer((size_t)T * NH * D * 4, true);
        VkBuf bpo_b = ctx.create_buffer((size_t)T * splits_max * NH * D * 4, true);
        VkBuf bpml_b = ctx.create_buffer((size_t)T * splits_max * NH * 2 * 4, true);
        VkBuf bo_b = ctx.create_buffer((size_t)T * NH * D * 4, true);
        ctx.upload(bq, Q.data(), Q.size() * 4);
        ctx.upload(bk, Kh.data(), Kh.size() * 2);
        ctx.upload(bv, Vh.data(), Vh.size() * 2);
        {
            Cmd cmd(ctx);
            Pipeline& pda = (D == 512) ? p512 : p256;
            for (uint32_t t = 0u; t < T; ++t) {
                PC_DecAttn pd{pos0 + t, seq, sliding, sp[t], NKV, NH, 1.0f, t, 0u};
                cmd.dispatch(pda, {&bq, &bk, &bv, &bpo_leg, &bpml_leg}, &pd, sizeof(pd), sp[t] * NKV, 1u, 1u);
                PC_DecCombine pc{sp[t], NH, (uint32_t)D, t};
                cmd.dispatch(pcomb, {&bpo_leg, &bpml_leg, &bo_leg}, &pc, sizeof(pc), NH, 1u, 1u);
            }
            const uint32_t BT = (D == 512) ? 2u : 4u;
            const uint32_t nchunks = (T + 2u * BT - 1u) / (2u * BT);
            Pipeline& pdab = (D == 512) ? p512b : p256b;
            PC_DecAttnTbatch pdb{pos0, seq, sliding, splits_max, NKV, NH, T, 1.0f, 0u};
            cmd.dispatch(pdab, {&bq, &bk, &bv, &bpo_b, &bpml_b}, &pdb, sizeof(pdb),
                         splits_max * NKV, nchunks, 1u);
            PC_DecCombineTbatch pcb{splits_max, NH, (uint32_t)D, pos0, seq, sliding, T, 64u};
            cmd.dispatch(pcomb_b, {&bpo_b, &bpml_b, &bo_b}, &pcb, sizeof(pcb), NH, T, 1u);
            cmd.submit_wait();
        }
        std::vector<float> g1(Q.size()), g2(Q.size());
        ctx.download(bo_leg, g1.data(), g1.size() * 4);
        ctx.download(bo_b, g2.data(), g2.size() * 4);
        size_t bitdiff = 0;
        float maxerr = 0.0f;
        bool has_nan = false;
        for (size_t i = 0; i < g1.size(); ++i) {
            if (!std::isfinite(g1[i]) || !std::isfinite(g2[i])) has_nan = true;
            uint32_t a, b;
            std::memcpy(&a, &g1[i], 4);
            std::memcpy(&b, &g2[i], 4);
            if (a != b) {
                ++bitdiff;
                float e = std::fabs(g1[i] - g2[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        bool ok = !has_nan && bitdiff == 0;
        std::fprintf(stderr,
                     "  decode_attn_tbatch selftest (D=%d T=%u pos0=%u sliding=%u seq=%u splits_max=%u): %s (bitdiff=%zu/%zu maxerr=%g)\n",
                     D, T, pos0, sliding, seq, splits_max, ok ? "PASS" : "FAIL", bitdiff, g1.size(), maxerr);
        ctx.destroy_buffer(bq); ctx.destroy_buffer(bk); ctx.destroy_buffer(bv);
        ctx.destroy_buffer(bpo_leg); ctx.destroy_buffer(bpml_leg); ctx.destroy_buffer(bo_leg);
        ctx.destroy_buffer(bpo_b); ctx.destroy_buffer(bpml_b); ctx.destroy_buffer(bo_b);
        return ok;
    };
    bool ok = run_case(256, 2u, 37u, 17u);          // sliding window, T=2
    ok = run_case(512, 2u, 63u, 0u) && ok;           // full attention, T=2
    ok = run_case(256, 5u, 30u, 0u) && ok;           // split boundary crossing 1->2 (len 31..35)
    ok = run_case(512, 5u, 62u, 0u) && ok;           // split boundary crossing 2->3 (len 63..67)
    ok = run_case(256, 8u, 510u, 512u) && ok;        // sliding window edge, T=8, both token halves
    ok = run_case(512, 8u, 510u, 512u) && ok;        // sliding window edge, T=8, D=512 2 chunks
    ok = run_case(512, 8u, 1020u, 0u) && ok;         // big pos: splits 32->33 across chunks
    ok = run_case(256, 5u, 30u, 512u, 30u) && ok;    // seq clamp: tokens past seq
    ok = run_case(256, 3u, 10u, 5u, 6u) && ok;       // empty klen for every token (legacy empty partials)
    ok = run_case(512, 3u, 10u, 5u, 6u) && ok;
    return ok;
}

static bool selftest_decode_attn_tbatch_d512_v2(VkCtx& ctx, Pipeline& p512v2, Pipeline& pcomb_b,
                                                Pipeline& p512, Pipeline& pcomb) {
    auto run_case = [&](uint32_t T, uint32_t pos0, uint32_t sliding, uint32_t max_splits,
                        uint32_t seq_override = 0u, bool also_cmp64 = false) -> bool {
        const uint32_t D = 512u, NKV = 2u, NH = 8u;
        const uint32_t seq = (seq_override != 0u) ? seq_override : (pos0 + T);
        std::vector<float> Q((size_t)T * NH * D);
        for (uint32_t t = 0u; t < T; ++t)
            for (uint32_t h = 0u; h < NH; ++h)
                for (uint32_t d = 0u; d < D; ++d)
                    Q[((size_t)t * NH + h) * D + d] =
                        std::sin((float)(h * D + d) * 0.017f + 0.3f + 0.11f * (float)t) * 0.5f;
        std::vector<uint16_t> Kh((size_t)seq * NKV * D), Vh((size_t)seq * NKV * D);
        for (size_t i = 0; i < Kh.size(); ++i) {
            float ramp = 1.0f + 0.05f * (float)(i / 512u);
            Kh[i] = f32_to_fp16(std::sin((float)i * 0.011f + 0.7f) * 0.4f * ramp);
            Vh[i] = f32_to_fp16(std::cos((float)i * 0.013f - 0.2f) * 0.3f);
        }
        std::vector<uint32_t> sp_same(T), sp64(T);
        uint32_t splits_max = 1u;
        for (uint32_t t = 0u; t < T; ++t) {
            uint32_t pos_t = pos0 + t;
            uint32_t lo = (sliding != 0u && pos_t + 1u > sliding) ? (pos_t + 1u - sliding) : 0u;
            uint32_t end = std::min<uint32_t>(pos_t + 1u, seq);
            uint32_t len = (end > lo) ? (end - lo) : 0u;
            uint32_t s_m = std::min<uint32_t>(max_splits, std::max<uint32_t>(1u, (len + 31u) / 32u));
            if (len > 0u && s_m > len) s_m = len;
            sp_same[t] = s_m;
            if (s_m > splits_max) splits_max = s_m;
            uint32_t s_64 = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (len + 31u) / 32u));
            if (len > 0u && s_64 > len) s_64 = len;
            sp64[t] = s_64;
        }
        VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bk = ctx.create_buffer(Kh.size() * 2, true);
        VkBuf bv = ctx.create_buffer(Vh.size() * 2, true);
        VkBuf bpo_leg = ctx.create_buffer((size_t)64 * NH * D * 4, true);
        VkBuf bpml_leg = ctx.create_buffer((size_t)64 * NH * 2 * 4, true);
        VkBuf bo_leg = ctx.create_buffer((size_t)T * NH * D * 4, true);
        VkBuf bo_64 = ctx.create_buffer((size_t)T * NH * D * 4, true);
        VkBuf bpo_b = ctx.create_buffer((size_t)T * splits_max * NH * D * 4, true);
        VkBuf bpml_b = ctx.create_buffer((size_t)T * splits_max * NH * 2 * 4, true);
        VkBuf bo_b = ctx.create_buffer((size_t)T * NH * D * 4, true);
        ctx.upload(bq, Q.data(), Q.size() * 4);
        ctx.upload(bk, Kh.data(), Kh.size() * 2);
        ctx.upload(bv, Vh.data(), Vh.size() * 2);
        {
            Cmd cmd(ctx);
            for (uint32_t t = 0u; t < T; ++t) {
                PC_DecAttn pd{pos0 + t, seq, sliding, sp_same[t], NKV, NH, 1.0f, t, 0u};
                cmd.dispatch(p512, {&bq, &bk, &bv, &bpo_leg, &bpml_leg}, &pd, sizeof(pd), sp_same[t] * NKV, 1u, 1u);
                PC_DecCombine pc{sp_same[t], NH, D, t};
                cmd.dispatch(pcomb, {&bpo_leg, &bpml_leg, &bo_leg}, &pc, sizeof(pc), NH, 1u, 1u);
            }
            if (also_cmp64) {
                for (uint32_t t = 0u; t < T; ++t) {
                    PC_DecAttn pd{pos0 + t, seq, sliding, sp64[t], NKV, NH, 1.0f, t, 0u};
                    cmd.dispatch(p512, {&bq, &bk, &bv, &bpo_leg, &bpml_leg}, &pd, sizeof(pd), sp64[t] * NKV, 1u, 1u);
                    PC_DecCombine pc{sp64[t], NH, D, t};
                    cmd.dispatch(pcomb, {&bpo_leg, &bpml_leg, &bo_64}, &pc, sizeof(pc), NH, 1u, 1u);
                }
            }
            PC_DecAttnTbatchV2 pdb{pos0, seq, sliding, splits_max, NKV, NH, T, 1.0f, 0u, max_splits};
            cmd.dispatch(p512v2, {&bq, &bk, &bv, &bpo_b, &bpml_b}, &pdb, sizeof(pdb),
                         splits_max * NKV, 1u, 1u);
            PC_DecCombineTbatch pcb{splits_max, NH, D, pos0, seq, sliding, T, max_splits};
            cmd.dispatch(pcomb_b, {&bpo_b, &bpml_b, &bo_b}, &pcb, sizeof(pcb), NH, T, 1u);
            cmd.submit_wait();
        }
        std::vector<float> g1(Q.size()), g2(Q.size()), g64(Q.size());
        ctx.download(bo_leg, g1.data(), g1.size() * 4);
        ctx.download(bo_b, g2.data(), g2.size() * 4);
        if (also_cmp64) ctx.download(bo_64, g64.data(), g64.size() * 4);
        size_t bitdiff = 0;
        float maxerr = 0.0f, err64 = 0.0f;
        bool has_nan = false;
        for (size_t i = 0; i < g1.size(); ++i) {
            if (!std::isfinite(g1[i]) || !std::isfinite(g2[i])) has_nan = true;
            uint32_t a, b;
            std::memcpy(&a, &g1[i], 4);
            std::memcpy(&b, &g2[i], 4);
            if (a != b) {
                ++bitdiff;
                float e = std::fabs(g1[i] - g2[i]);
                if (e > maxerr) maxerr = e;
            }
            if (also_cmp64) {
                float e64 = std::fabs(g64[i] - g2[i]);
                if (e64 > err64) err64 = e64;
            }
        }
        bool ok = !has_nan && bitdiff == 0 && (!also_cmp64 || err64 <= 2e-4f);
        std::fprintf(stderr,
                     "  decode_attn_tbatch_d512_v2 selftest (T=%u pos0=%u msp=%u seq=%u): %s (bitdiff=%zu/%zu err64=%g)\n",
                     T, pos0, max_splits, seq, ok ? "PASS" : "FAIL", bitdiff, g1.size(), err64);
        ctx.destroy_buffer(bq); ctx.destroy_buffer(bk); ctx.destroy_buffer(bv);
        ctx.destroy_buffer(bpo_leg); ctx.destroy_buffer(bpml_leg); ctx.destroy_buffer(bo_leg);
        ctx.destroy_buffer(bo_64); ctx.destroy_buffer(bpo_b); ctx.destroy_buffer(bpml_b); ctx.destroy_buffer(bo_b);
        return ok;
    };
    bool ok = run_case(2u, 63u, 0u, 64u);
    ok = run_case(5u, 62u, 0u, 64u) && ok;
    ok = run_case(7u, 510u, 0u, 64u) && ok;
    ok = run_case(8u, 1020u, 0u, 64u) && ok;
    ok = run_case(5u, 62u, 0u, 16u, 0u, true) && ok;
    ok = run_case(8u, 1020u, 0u, 16u, 0u, true) && ok;
    ok = run_case(5u, 30u, 0u, 16u, 30u, false) && ok;  // seq clamp
    ok = run_case(3u, 10u, 5u, 16u, 6u, false) && ok;   // empty klen
    return ok;
}

static bool selftest_silu_mul_quant_q4(VkCtx& ctx, Pipeline& pquant_q4, Pipeline& psilu_q4) {
    struct Case { uint32_t T; uint32_t IN; };
    const Case cases[] = {{1u, 256u}, {5u, 5120u}, {8u, 5120u}};
    bool ok = true;
    for (const Case& c : cases) {
        const size_t n = (size_t)c.T * c.IN;
        const size_t ng = n / Q4_GROUP;
        std::vector<float> a(n), b(n), y_cpu(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = std::sin((float)i * 0.013f) * 2.5f + (float)((int)(i % 9) - 4) * 0.17f;
            b[i] = std::cos((float)i * 0.019f) * 1.9f - 0.15f;
            y_cpu[i] = (a[i] / (1.0f + std::exp(-a[i]))) * b[i];
        }
        VkBuf ba = ctx.create_buffer(n * 4, true);
        VkBuf bb = ctx.create_buffer(n * 4, true);
        VkBuf by = ctx.create_buffer(n * 4, true);
        VkBuf bqd_ref = ctx.create_buffer(n, true);
        VkBuf bqm_ref = ctx.create_buffer(ng * 4, true);
        VkBuf bqd_f = ctx.create_buffer(n, true);
        VkBuf bqm_f = ctx.create_buffer(ng * 4, true);
        ctx.upload(ba, a.data(), n * 4);
        ctx.upload(bb, b.data(), n * 4);
        ctx.upload(by, y_cpu.data(), n * 4);
        {
            Cmd cmd(ctx);
            PC_QuantQ4 pq{c.T, c.IN};
            cmd.dispatch(pquant_q4, {&by, &bqd_ref, &bqm_ref}, &pq, sizeof(pq), (uint32_t)ng, 1, 1);
            cmd.dispatch(psilu_q4, {&ba, &bb, &bqd_f, &bqm_f}, &pq, sizeof(pq), (uint32_t)ng, 1, 1);
            cmd.submit_wait();
        }
        std::vector<uint32_t> qd_ref(n / 4), qd_f(n / 4), qm_ref(ng), qm_f(ng);
        ctx.download(bqd_ref, qd_ref.data(), n);
        ctx.download(bqd_f, qd_f.data(), n);
        ctx.download(bqm_ref, qm_ref.data(), ng * 4);
        ctx.download(bqm_f, qm_f.data(), ng * 4);
        int bad_d = 0, bad_m = 0;
        for (size_t i = 0; i < qd_ref.size(); ++i) if (qd_ref[i] != qd_f[i]) ++bad_d;
        for (size_t i = 0; i < qm_ref.size(); ++i) if (qm_ref[i] != qm_f[i]) ++bad_m;
        bool cok = (bad_d == 0 && bad_m == 0);
        std::fprintf(stderr, "  silu_mul_quant_q4 selftest (T=%u IN=%u): %s (qd=%d qm=%d)\n",
                     c.T, c.IN, cok ? "PASS" : "FAIL", bad_d, bad_m);
        ok = ok && cok;
        ctx.destroy_buffer(ba); ctx.destroy_buffer(bb); ctx.destroy_buffer(by);
        ctx.destroy_buffer(bqd_ref); ctx.destroy_buffer(bqm_ref);
        ctx.destroy_buffer(bqd_f); ctx.destroy_buffer(bqm_f);
    }
    return ok;
}

static bool selftest_fa2_online_v2(VkCtx& ctx, Pipeline& p256_v1, Pipeline& p512_v1,
                                   Pipeline& p256_v2, Pipeline& p512_v2) {
    auto run_case = [&](int D, uint32_t T, uint32_t pos0, uint32_t sliding, uint32_t seq) -> bool {
        const uint32_t ntiles = (T + 3u) / 4u;
        const float scale = (D == 512) ? 0.044194173824159216f : 0.0625f;
        std::vector<float> Q((size_t)T * 8u * (size_t)D);
        for (uint32_t t = 0u; t < T; ++t)
            for (uint32_t h = 0u; h < 8u; ++h)
                for (int d = 0; d < D; ++d) {
                    uint32_t mix = (t * 13u + h * 7u + (uint32_t)d) % 97u;
                    Q[((size_t)t * 8u + h) * (size_t)D + d] =
                        0.05f + 0.10f * (0.5f + 0.5f * std::sin((float)mix * 0.37f));
                }
        std::vector<uint16_t> Kh((size_t)seq * 2u * (size_t)D), Vh((size_t)seq * 2u * (size_t)D);
        for (uint32_t kvp = 0u; kvp < seq; ++kvp)
            for (uint32_t kh = 0u; kh < 2u; ++kh)
                for (int d = 0; d < D; ++d) {
                    uint32_t p1 = (kvp * 17u + kh * 5u + (uint32_t)d) % 89u;
                    uint32_t p2 = (kvp * 11u + kh * 3u + (uint32_t)d) % 101u;
                    float pattern = 0.5f + 0.5f * std::cos((float)p1 * 0.29f);
                    // increasing K amplitude with kv position forces running-max moves
                    // (alpha rescale path) on later KV blocks for multi-block rows.
                    float kv = (0.02f + 0.10f * pattern) * (1.0f + 0.1f * (float)kvp);
                    float vv = 0.7f * std::sin((float)p2 * 0.19f - 0.4f);
                    size_t ei = ((size_t)kvp * 2u + kh) * (size_t)D + d;
                    Kh[ei] = f32_to_fp16(kv);
                    Vh[ei] = f32_to_fp16(vv);
                }
        VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bk = ctx.create_buffer(Kh.size() * 2, true);
        VkBuf bv = ctx.create_buffer(Vh.size() * 2, true);
        VkBuf bo1 = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bo2 = ctx.create_buffer(Q.size() * 4, true);
        ctx.upload(bq, Q.data(), Q.size() * 4);
        ctx.upload(bk, Kh.data(), Kh.size() * 2);
        ctx.upload(bv, Vh.data(), Vh.size() * 2);
        {
            Cmd cmd(ctx);
            PC_FA2Online pf{T, seq, pos0, sliding, ntiles, scale, 0u};
            Pipeline& p1 = (D == 512) ? p512_v1 : p256_v1;
            Pipeline& p2 = (D == 512) ? p512_v2 : p256_v2;
            cmd.dispatch(p1, {&bq, &bk, &bv, &bo1}, &pf, sizeof(pf), ntiles * 2u, 1, 1);
            cmd.dispatch(p2, {&bq, &bk, &bv, &bo2}, &pf, sizeof(pf), ntiles * 2u, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> g1(Q.size()), g2(Q.size());
        ctx.download(bo1, g1.data(), g1.size() * 4);
        ctx.download(bo2, g2.data(), g2.size() * 4);
        size_t bitdiff = 0;
        float maxerr = 0.0f;
        for (size_t i = 0; i < g1.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &g1[i], 4);
            std::memcpy(&b, &g2[i], 4);
            if (a != b) {
                ++bitdiff;
                float e = std::fabs(g1[i] - g2[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        bool ok = (bitdiff == 0);
        std::fprintf(stderr,
                     "  fa2_online_v2 selftest (D=%d T=%u pos0=%u sliding=%u seq=%u): %s (bitdiff=%zu/%zu maxerr=%g)\n",
                     D, T, pos0, sliding, seq, ok ? "PASS" : "FAIL", bitdiff, g1.size(), maxerr);
        ctx.destroy_buffer(bq); ctx.destroy_buffer(bk); ctx.destroy_buffer(bv);
        ctx.destroy_buffer(bo1); ctx.destroy_buffer(bo2);
        return ok;
    };
    bool ok = run_case(512, 65u, 0u, 0u, 65u);
    ok = run_case(512, 37u, 31u, 0u, 68u) && ok;
    ok = run_case(256, 65u, 0u, 512u, 65u) && ok;
    ok = run_case(256, 65u, 600u, 512u, 665u) && ok;
    ok = run_case(512, 17u, 0u, 0u, 17u) && ok;
    ok = run_case(256, 5u, 0u, 512u, 5u) && ok;
    return ok;
}

static bool selftest_fa2_online_pair(VkCtx& ctx, Pipeline& p256_a, Pipeline& p512_a,
                                     Pipeline& p256_b, Pipeline& p512_b,
                                     const char* tag, bool a_is_br32,
                                     uint32_t b_tiles_per_wg = 2u) {
    // a_is_br32: workgroup layout of the a-side kernel. V2-style kernels (one M16
    // tile per WG) use ntiles per KV head; V3/V4-style Br=32 kernels (2 tiles/WG)
    // use (ntiles + 1) / 2. b_tiles_per_wg sets the b-side grouping (2 for V3/V4, 4 for V5).
    auto run_case = [&](int D, uint32_t T, uint32_t pos0, uint32_t sliding, uint32_t seq) -> bool {
        const uint32_t ntiles = (T + 3u) / 4u;
        const uint32_t ngroups_a = a_is_br32 ? ((ntiles + 1u) / 2u) : ntiles;
        const uint32_t ngroups_b = (ntiles + b_tiles_per_wg - 1u) / b_tiles_per_wg;
        const float scale = (D == 512) ? 0.044194173824159216f : 0.0625f;
        std::vector<float> Q((size_t)T * 8u * (size_t)D);
        for (uint32_t t = 0u; t < T; ++t)
            for (uint32_t h = 0u; h < 8u; ++h)
                for (int d = 0; d < D; ++d) {
                    uint32_t mix = (t * 13u + h * 7u + (uint32_t)d) % 97u;
                    Q[((size_t)t * 8u + h) * (size_t)D + d] =
                        0.05f + 0.10f * (0.5f + 0.5f * std::sin((float)mix * 0.37f));
                }
        std::vector<uint16_t> Kh((size_t)seq * 2u * (size_t)D), Vh((size_t)seq * 2u * (size_t)D);
        for (uint32_t kvp = 0u; kvp < seq; ++kvp)
            for (uint32_t kh = 0u; kh < 2u; ++kh)
                for (int d = 0; d < D; ++d) {
                    uint32_t p1 = (kvp * 17u + kh * 5u + (uint32_t)d) % 89u;
                    uint32_t p2 = (kvp * 11u + kh * 3u + (uint32_t)d) % 101u;
                    float pattern = 0.5f + 0.5f * std::cos((float)p1 * 0.29f);
                    float kv = (0.02f + 0.10f * pattern) * (1.0f + 0.1f * (float)kvp);
                    float vv = 0.7f * std::sin((float)p2 * 0.19f - 0.4f);
                    size_t ei = ((size_t)kvp * 2u + kh) * (size_t)D + d;
                    Kh[ei] = f32_to_fp16(kv);
                    Vh[ei] = f32_to_fp16(vv);
                }
        VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bk = ctx.create_buffer(Kh.size() * 2, true);
        VkBuf bv = ctx.create_buffer(Vh.size() * 2, true);
        VkBuf bo1 = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bo2 = ctx.create_buffer(Q.size() * 4, true);
        ctx.upload(bq, Q.data(), Q.size() * 4);
        ctx.upload(bk, Kh.data(), Kh.size() * 2);
        ctx.upload(bv, Vh.data(), Vh.size() * 2);
        {
            Cmd cmd(ctx);
            PC_FA2Online pf{T, seq, pos0, sliding, ntiles, scale, 0u};
            Pipeline& p1 = (D == 512) ? p512_a : p256_a;
            Pipeline& p2 = (D == 512) ? p512_b : p256_b;
            const uint32_t a_groups = ngroups_a * 2u;
            cmd.dispatch(p1, {&bq, &bk, &bv, &bo1}, &pf, sizeof(pf), a_groups, 1, 1);
            cmd.dispatch(p2, {&bq, &bk, &bv, &bo2}, &pf, sizeof(pf), ngroups_b * 2u, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> g1(Q.size()), g2(Q.size());
        ctx.download(bo1, g1.data(), g1.size() * 4);
        ctx.download(bo2, g2.data(), g2.size() * 4);
        if (const char* dp = std::getenv("IRIS_FA2_DUMP_PAIR")) {
            std::string base(dp);
            FILE* fa = std::fopen((base + "_a.bin").c_str(), "wb");
            FILE* fb = std::fopen((base + "_b.bin").c_str(), "wb");
            if (fa) { std::fwrite(g1.data(), 4, g1.size(), fa); std::fclose(fa); }
            if (fb) { std::fwrite(g2.data(), 4, g2.size(), fb); std::fclose(fb); }
        }
        size_t bitdiff = 0;
        float maxerr = 0.0f;
        for (size_t i = 0; i < g1.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &g1[i], 4);
            std::memcpy(&b, &g2[i], 4);
            if (a != b) {
                ++bitdiff;
                float e = std::fabs(g1[i] - g2[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        bool ok = (bitdiff == 0);
        std::fprintf(stderr,
                     "  fa2_online_%s selftest (D=%d T=%u pos0=%u sliding=%u seq=%u): %s (bitdiff=%zu/%zu maxerr=%g)\n",
                     tag, D, T, pos0, sliding, seq, ok ? "PASS" : "FAIL", bitdiff, g1.size(), maxerr);
        ctx.destroy_buffer(bq); ctx.destroy_buffer(bk); ctx.destroy_buffer(bv);
        ctx.destroy_buffer(bo1); ctx.destroy_buffer(bo2);
        return ok;
    };
    bool ok = run_case(512, 65u, 0u, 0u, 65u);       // odd ntiles (17): tail qm=1 beyond T
    ok = run_case(512, 37u, 31u, 0u, 68u) && ok;     // odd ntiles (10 even: 37/4=10)
    ok = run_case(256, 65u, 0u, 512u, 65u) && ok;    // sliding window, odd ntiles
    ok = run_case(256, 65u, 600u, 512u, 665u) && ok; // sliding + offset pos0
    ok = run_case(512, 17u, 0u, 0u, 17u) && ok;      // odd ntiles (5)
    ok = run_case(256, 5u, 0u, 512u, 5u) && ok;      // 2 tiles -> 1 group
    ok = run_case(256, 3u, 0u, 512u, 3u) && ok;      // 1 tile -> qm=1 entirely past T
    ok = run_case(512, 512u, 0u, 0u, 512u) && ok;    // multi-block production shape
    return ok;
}

static bool selftest_f32_tbatch(VkCtx& ctx, Pipeline& pscalar, Pipeline& ptb) {
    auto run_case = [&](int T, int IN, int OUT, float yscale) -> bool {
        std::vector<float> Wv((size_t)OUT * IN), Xv((size_t)T * IN);
        for (size_t i = 0; i < Wv.size(); ++i) Wv[i] = std::sin((float)i * 0.013f) * 0.7f;
        for (size_t i = 0; i < Xv.size(); ++i) Xv[i] = std::cos((float)i * 0.017f + 0.3f) * 1.5f;
        VkBuf bw = ctx.create_buffer(Wv.size() * 4, true);
        VkBuf bx = ctx.create_buffer(Xv.size() * 4, true);
        VkBuf ys = ctx.create_buffer((size_t)T * OUT * 4, true);
        VkBuf yt = ctx.create_buffer((size_t)T * OUT * 4, true);
        std::memcpy(bw.mapped, Wv.data(), Wv.size() * 4);
        std::memcpy(bx.mapped, Xv.data(), Xv.size() * 4);
        {
            Cmd cmd(ctx);
            PC_Matmul pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale};
            cmd.dispatch(pscalar, {&bw, &bx, &ys}, &pc, sizeof(pc), (uint32_t)OUT, (uint32_t)T, 1);
            cmd.dispatch(ptb, {&bw, &bx, &yt}, &pc, sizeof(pc), (uint32_t)OUT, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> gs((size_t)T * OUT), gt((size_t)T * OUT);
        ctx.download(ys, gs.data(), gs.size() * 4);
        ctx.download(yt, gt.data(), gt.size() * 4);
        int bad = 0;
        for (size_t i = 0; i < gs.size(); ++i) {
            uint32_t a, b; std::memcpy(&a, &gs[i], 4); std::memcpy(&b, &gt[i], 4);
            if (a != b) ++bad;
        }
        std::fprintf(stderr, "  f32 tbatch selftest (T=%d IN=%d OUT=%d yscale=%.2f): %s (mismatch=%d)\n",
                     T, IN, OUT, yscale, bad == 0 ? "PASS" : "FAIL", bad);
        ctx.destroy_buffer(bw); ctx.destroy_buffer(bx); ctx.destroy_buffer(ys); ctx.destroy_buffer(yt);
        return bad == 0;
    };
    bool ok = true;
    ok = run_case(1, 256, 37, 1.0f) && ok;
    ok = run_case(2, 2560, 37, 0.75f) && ok;
    ok = run_case(5, 2560, 37, 1.0f) && ok;
    ok = run_case(8, 1024, 37, 0.5f) && ok;
    return ok;
}

static bool selftest_f32_wmma(VkCtx& ctx, Pipeline& ptiled, Pipeline& pwmma) {
    auto run_case = [&](int T, int IN, int OUT, float yscale) -> bool {
        std::vector<float> Wv((size_t)OUT * IN), Xv((size_t)T * IN);
        for (size_t i = 0; i < Wv.size(); ++i) Wv[i] = std::sin((float)i * 0.013f) * 0.7f;
        for (size_t i = 0; i < Xv.size(); ++i) Xv[i] = std::cos((float)i * 0.017f + 0.3f) * 1.5f;
        VkBuf bw = ctx.create_buffer(Wv.size() * 4, true);
        VkBuf bx = ctx.create_buffer(Xv.size() * 4, true);
        VkBuf yt = ctx.create_buffer((size_t)T * OUT * 4, true);
        VkBuf yw = ctx.create_buffer((size_t)T * OUT * 4, true);
        std::memcpy(bw.mapped, Wv.data(), Wv.size() * 4);
        std::memcpy(bx.mapped, Xv.data(), Xv.size() * 4);
        {
            Cmd cmd(ctx);
            PC_Matmul pc{(uint32_t)T, (uint32_t)IN, (uint32_t)OUT, yscale};
            cmd.dispatch(ptiled, {&bw, &bx, &yt}, &pc, sizeof(pc),
                         (uint32_t)((OUT + 31) / 32), (uint32_t)((T + 127) / 128), 1);
            // Persistent-workgroup dispatch: one workgroup per CU (12 on gfx1103),
            // capped to the tile count; shader iterates L2-swizzled tiles.
            uint32_t wm_tiles = (uint32_t)((OUT + 127) / 128);
            uint32_t wn_tiles = (uint32_t)((T + 255) / 256);
            uint32_t ntiles = wm_tiles * wn_tiles;
            uint32_t wgs = ntiles < 12u ? ntiles : 12u;
            cmd.dispatch(pwmma, {&bw, &bx, &yw}, &pc, sizeof(pc), wgs, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> gt((size_t)T * OUT), gw((size_t)T * OUT);
        ctx.download(yt, gt.data(), gt.size() * 4);
        ctx.download(yw, gw.data(), gw.size() * 4);
        double maxerr = 0.0, maxabs = 0.0;
        int naninf = 0;
        for (size_t i = 0; i < gt.size(); ++i) {
            if (std::isnan(gw[i]) || std::isinf(gw[i]) || std::isnan(gt[i]) || std::isinf(gt[i])) ++naninf;
            double e = std::fabs((double)gw[i] - (double)gt[i]);
            if (e > maxerr) maxerr = e;
            double a = std::fabs((double)gt[i]);
            if (a > maxabs) maxabs = a;
        }
        double relerr = maxerr / std::max(1e-6, maxabs);
        bool pass = (naninf == 0) && (relerr < 5e-3);
        std::fprintf(stderr, "  f32 wmma f16 selftest (T=%d IN=%d OUT=%d yscale=%.4f): %s (maxerr=%.4g relerr=%.4g naninf=%d)\n",
                     T, IN, OUT, yscale, pass ? "PASS" : "FAIL", maxerr, relerr, naninf);
        ctx.destroy_buffer(bw); ctx.destroy_buffer(bx); ctx.destroy_buffer(yt); ctx.destroy_buffer(yw);
        return pass;
    };
    bool ok = true;
    ok = run_case(16, 2560, 128, 0.02f) && ok;
    ok = run_case(33, 512, 256, 0.75f) && ok;
    ok = run_case(129, 256, 64, 0.5f) && ok;
    return ok;
}

static bool selftest_dflash_capture(VkCtx& ctx, Pipeline& pipe) {
    const uint32_t T = 3, H = 8, taps = 5, tap = 2;
    std::vector<float> src((size_t)T * H), dst((size_t)T * taps * H, -1.0f);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (float)(i * 7 + 3) * 0.25f - 1.0f;
    VkBuf bs = ctx.create_buffer(src.size() * 4, true);
    VkBuf bd = ctx.create_buffer(dst.size() * 4, true);
    std::memcpy(bs.mapped, src.data(), src.size() * 4);
    std::memcpy(bd.mapped, dst.data(), dst.size() * 4);
    {
        Cmd cmd(ctx);
        PC_DflashCapture pc{(uint32_t)src.size(), H, tap, taps, 0u};
        cmd.dispatch(pipe, {&bs, &bd}, &pc, sizeof(pc), (uint32_t)((src.size() + 255) / 256), 1, 1);
        cmd.submit_wait();
    }
    std::vector<float> got(dst.size());
    ctx.download(bd, got.data(), got.size() * 4);
    int bad = 0;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < taps; ++k) {
            for (uint32_t h = 0; h < H; ++h) {
                float expv = (k == tap) ? src[(size_t)t * H + h] : -1.0f;
                if (got[(size_t)(t * taps + k) * H + h] != expv) ++bad;
            }
        }
    }
    // Also verify non-zero row_off (used by H6 approx_tap36 exact tail overwrite)
    std::memcpy(bd.mapped, dst.data(), dst.size() * 4);
    {
        Cmd cmd(ctx);
        PC_DflashCapture pc{H, H, 4u, taps, 2u};
        cmd.dispatch(pipe, {&bs, &bd}, &pc, sizeof(pc), 1, 1, 1);
        cmd.submit_wait();
    }
    ctx.download(bd, got.data(), got.size() * 4);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < taps; ++k) {
            for (uint32_t h = 0; h < H; ++h) {
                float expv = (t == 2u && k == 4u) ? src[h] : -1.0f;
                if (got[(size_t)(t * taps + k) * H + h] != expv) ++bad;
            }
        }
    }
    std::fprintf(stderr, "  dflash capture selftest: %s (mismatch=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    ctx.destroy_buffer(bs); ctx.destroy_buffer(bd);
    return bad == 0;
}

struct FuzzyMatchResult {
    bool hit = false;
    int r_end = 0;
    int s_end = 0;
    int delta = 0;
    int saved_tok = 0;
};

static FuzzyMatchResult find_best_fuzzy_match(const std::vector<int>& old_toks,
                                              const std::vector<int>& new_toks,
                                              int lcp, int halo, int tail_min,
                                              int min_saved, bool allow_nonzero_delta,
                                              uint32_t max_seq) {
    FuzzyMatchResult best;
    const int old_n = (int)old_toks.size();
    const int P = (int)new_toks.size();
    if (old_n <= 0 || P <= 0 || (uint64_t)old_n > (uint64_t)max_seq || (uint64_t)P > (uint64_t)max_seq)
        return best;
    if (lcp < 0 || lcp > std::min(old_n, P)) return best;
    if (halo < 0) halo = 0;
    if (tail_min < 1) tail_min = 1;
    if (min_saved < 1) min_saved = 1;
    const int max_s_end = P - tail_min;
    if (max_s_end - (lcp + halo) < min_saved) return best;
    if (old_n - (lcp + halo) < min_saved) return best;

    auto consider = [&](int b_old, int b_new, int L) {
        if (L <= 0 || b_old < lcp || b_new < lcp || b_old > old_n - L || b_new > P - L) return;
        const int delta = b_new - b_old;
        if (delta != 0 && !allow_nonzero_delta) return;
        if (b_new > INT_MAX - halo) return;
        const int r_end = b_new + halo;
        const int s_end = std::min(b_new + L, max_s_end);
        const int saved = s_end - r_end;
        if (saved < min_saved || s_end >= P) return;
        const int src_r = r_end - delta;
        const int src_s = s_end - delta;
        if (src_r < 0 || src_s > old_n) return;
        bool better = false;
        if (!best.hit || saved > best.saved_tok) {
            better = true;
        } else if (saved == best.saved_tok) {
            const int ad_new = std::abs(delta), ad_old = std::abs(best.delta);
            if (ad_new < ad_old || (ad_new == ad_old && r_end < best.r_end)) better = true;
        }
        if (better) {
            best.hit = true;
            best.r_end = r_end;
            best.s_end = s_end;
            best.delta = delta;
            best.saved_tok = saved;
        }
    };

    // 1) Fast exact common-suffix scan: optimal for any single early/middle edit (Delta==0 or !=0).
    const int max_suf = std::min(old_n - lcp, P - lcp);
    int suf = 0;
    while (suf < max_suf && old_toks[(size_t)(old_n - 1 - suf)] == new_toks[(size_t)(P - 1 - suf)]) ++suf;
    if (suf > 0) consider(old_n - suf, P - suf, suf);

    // 2) Strictly O(N) anchored 16-gram rolling-hash matcher for templates where both
    // header/body and tail changed. A hard extension work budget (4*(old_n+P) token
    // comparisons) plus diagonal coverage tracking guarantees linear worst-case runtime
    // even on adversarial all-identical prompts under global serving mutexes.
    static constexpr int kGram = 16;
    static constexpr int kStride = 32;
    static constexpr uint32_t kBuckets = 1024u;
    if (max_s_end - (lcp + halo) > best.saved_tok &&
        old_n - lcp >= kGram + kStride && P - lcp >= kGram) {
        static constexpr uint64_t kBase = 0x9E3779B185EBCA87ULL;
        uint64_t pow_top = 1ULL; // kBase^(kGram - 1) mod 2^64
        for (int i = 1; i < kGram; ++i) pow_top *= kBase;
        auto mix_tok = [](int tok) -> uint64_t {
            return (uint64_t)(uint32_t)tok * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        };
        auto bucket_of = [](uint64_t h) -> uint32_t {
            return (uint32_t)(((h ^ (h >> 30)) * 0x94D049BB133111EBULL) >> 54) & (kBuckets - 1u);
        };

        int32_t buckets[kBuckets][2];
        std::memset(buckets, 0xFF, sizeof(buckets)); // -1
        for (int p = lcp; p <= old_n - kGram; p += kStride) {
            uint64_t h = 0ULL;
            for (int k = 0; k < kGram; ++k) h = h * kBase + mix_tok(old_toks[(size_t)(p + k)]);
            uint32_t b = bucket_of(h);
            if (buckets[b][0] < 0) buckets[b][0] = p;
            else if (buckets[b][1] < 0) buckets[b][1] = p;
        }

        // Direct-mapped diagonal coverage cache + hard linear extension budget.
        int32_t diag_key[128];
        int32_t diag_end[128];
        for (int i = 0; i < 128; ++i) { diag_key[i] = INT32_MIN; diag_end[i] = -1; }
        const int64_t ext_budget = 4LL * ((int64_t)old_n + (int64_t)P);
        int64_t ext_work = 0;
        int best_covered_end = -1;

        uint64_t roll = 0ULL;
        for (int k = 0; k < kGram; ++k) roll = roll * kBase + mix_tok(new_toks[(size_t)(lcp + k)]);
        for (int pn = lcp; pn <= P - kGram && ext_work < ext_budget; ++pn) {
            // If we already found a match covering through best_covered_end with optimal
            // or near-optimal span on an identical-token run, skip probing inside it.
            if (pn >= best_covered_end) {
                uint32_t b = bucket_of(roll);
                for (int slot_i = 0; slot_i < 2 && ext_work < ext_budget; ++slot_i) {
                    int po = buckets[b][slot_i];
                    if (po < 0) break;
                    int diag = pn - po;
                    if (diag != 0 && !allow_nonzero_delta) continue;
                    uint32_t di = ((uint32_t)diag * 2654435761u) & 127u;
                    if (diag_key[di] == diag && pn < diag_end[di]) continue;
                    ext_work += kGram;
                    if (std::memcmp(&old_toks[(size_t)po], &new_toks[(size_t)pn], (size_t)kGram * sizeof(int)) != 0)
                        continue;
                    int bo = po, bn = pn;
                    while (bo > lcp && bn > lcp && ext_work < ext_budget &&
                           old_toks[(size_t)(bo - 1)] == new_toks[(size_t)(bn - 1)]) {
                        --bo; --bn; ++ext_work;
                    }
                    int co = po + kGram, cn = pn + kGram;
                    while (co < old_n && cn < P && ext_work < ext_budget &&
                           old_toks[(size_t)co] == new_toks[(size_t)cn]) {
                        ++co; ++cn; ++ext_work;
                    }
                    diag_key[di] = diag;
                    diag_end[di] = cn;
                    const int prev_saved = best.saved_tok;
                    consider(bo, bn, cn - bn);
                    if (best.saved_tok > prev_saved && cn - bn >= halo + min_saved) {
                        // A single match spanning [bn, cn) cannot be strictly beaten by another
                        // match starting strictly inside [bn, cn) that ends <= cn; advance probe
                        // floor to cn - min_saved when remaining tail cannot beat current best.
                        if (cn > best_covered_end && (P - tail_min - cn) <= best.saved_tok)
                            best_covered_end = cn;
                    }
                }
            }
            if (pn < P - kGram) {
                roll -= mix_tok(new_toks[(size_t)pn]) * pow_top;
                roll = roll * kBase + mix_tok(new_toks[(size_t)(pn + kGram)]);
            }
        }
    }
    return best;
}

static bool selftest_kv_rope_shift(VkCtx& ctx, Pipeline& pipe) {
    auto run_case = [&](uint32_t T, uint32_t NH, uint32_t D, uint32_t ra, float base, int pos0, int delta) -> bool {
        const size_t n = (size_t)T * NH * D;
        const size_t words = n / 2;
        std::vector<float> raw(n);
        for (size_t i = 0; i < n; ++i)
            raw[i] = std::sin((float)i * 0.031f + 0.17f) * 1.3f + std::cos((float)i * 0.019f) * 0.4f;
        std::vector<uint16_t> src16(n), ref16(n);
        const uint32_t half = D / 2u;
        for (uint32_t r = 0; r < T * NH; ++r) {
            int t = (int)(r / NH);
            int p_old = pos0 + t;
            for (uint32_t j = 0; j < half; ++j) {
                float x0 = raw[(size_t)r * D + j];
                float x1 = raw[(size_t)r * D + half + j];
                if (j < ra) {
                    float inv = std::pow(base, -2.0f * (float)j / (float)D);
                    float a0 = (float)p_old * inv;
                    float c0 = std::cos(a0), s0 = std::sin(a0);
                    uint16_t h0 = f32_to_fp16(x0 * c0 - x1 * s0);
                    uint16_t h1 = f32_to_fp16(x0 * s0 + x1 * c0);
                    src16[(size_t)r * D + j] = h0;
                    src16[(size_t)r * D + half + j] = h1;
                    // Reference: apply R(delta) to quantized fp16 source (exact mathematical contract of shader)
                    float q0 = fp16_to_f32(h0), q1 = fp16_to_f32(h1);
                    // Exercise e == -25 subnormal rounding boundary on r==0, j==0 when delta != 0.
                    if (r == 0u && j == 0u && delta != 0) {
                        uint16_t sub0 = 0x0001u; // smallest positive fp16 subnormal (2^-24)
                        uint16_t sub1 = 0x0000u;
                        src16[(size_t)r * D + j] = sub0;
                        src16[(size_t)r * D + half + j] = sub1;
                        q0 = fp16_to_f32(sub0);
                        q1 = 0.0f;
                    }
                    float ad = (float)delta * inv;
                    float cd = std::cos(ad), sd = std::sin(ad);
                    ref16[(size_t)r * D + j] = f32_to_fp16(q0 * cd - q1 * sd);
                    ref16[(size_t)r * D + half + j] = f32_to_fp16(q0 * sd + q1 * cd);
                } else {
                    // Use distinct bit patterns on NoPE lanes to verify bit-exact passthrough.
                    uint16_t nope0 = f32_to_fp16(x0);
                    uint16_t nope1 = (uint16_t)(0x0001u + ((r * 17u + j) & 0x03FEu)); // subnormal fp16 bits
                    src16[(size_t)r * D + j] = nope0;
                    src16[(size_t)r * D + half + j] = nope1;
                    ref16[(size_t)r * D + j] = nope0;
                    ref16[(size_t)r * D + half + j] = nope1;
                }
            }
        }
        struct LocalBufGuard {
            VkCtx* c;
            VkBuf* b;
            ~LocalBufGuard() { if (c && b) c->destroy_buffer(*b); }
        };
        const uint32_t src_off = 16u, dst_off = 32u;
        VkBuf bsrc = ctx.create_buffer((words + src_off) * 4ull, true);
        LocalBufGuard gsrc{&ctx, &bsrc};
        VkBuf bdst = ctx.create_buffer((words + dst_off) * 4ull, true);
        LocalBufGuard gdst{&ctx, &bdst};
        std::memset(bsrc.mapped, 0, bsrc.bytes);
        std::memset(bdst.mapped, 0xAA, bdst.bytes);
        std::memcpy((uint32_t*)bsrc.mapped + src_off, src16.data(), n * 2);
        {
            Cmd cmd(ctx);
            PC_KvRopeShift pc{T, NH, D, ra, base, delta, src_off, dst_off};
            cmd.dispatch(pipe, {&bsrc, &bdst}, &pc, sizeof(pc), T * NH, 1, 1);
            cmd.submit_wait();
        }
        std::vector<uint16_t> got16(n);
        ctx.download(bdst, got16.data(), n * 2, (uint64_t)dst_off * 4ull);

        int nope_bad = 0;
        float max_rot_err = 0.0f;
        for (uint32_t r = 0; r < T * NH; ++r) {
            for (uint32_t j = 0; j < half; ++j) {
                uint16_t g0 = got16[(size_t)r * D + j], g1 = got16[(size_t)r * D + half + j];
                uint16_t e0 = ref16[(size_t)r * D + j], e1 = ref16[(size_t)r * D + half + j];
                if (j >= ra) {
                    if (g0 != e0 || g1 != e1) ++nope_bad;
                } else {
                    float d0 = std::fabs(fp16_to_f32(g0) - fp16_to_f32(e0));
                    float d1 = std::fabs(fp16_to_f32(g1) - fp16_to_f32(e1));
                    if (d0 > max_rot_err) max_rot_err = d0;
                    if (d1 > max_rot_err) max_rot_err = d1;
                }
            }
        }
        return nope_bad == 0 && max_rot_err <= 2e-3f;
    };
    bool ok = true;
    ok = run_case(5u, 2u, 256u, 128u, 10000.0f, 120, 37) && ok;     // sliding layer +delta
    ok = run_case(4u, 2u, 512u, 64u, 1000000.0f, 600, -19) && ok;   // full layer partial_rotary -delta
    ok = run_case(3u, 8u, 128u, 64u, 1000000.0f, 400, 113) && ok;   // DFlash draft KV +delta
    ok = run_case(2u, 2u, 512u, 64u, 1000000.0f, 300, 0) && ok;     // delta==0 exact bit-copy
    // Also unit-test host O(N) fuzzy matcher on Delta==0, Delta!=0, middle-block, and adversarial repeats.
    if (ok) {
        std::vector<int> old_t(2048), new_t(2048);
        for (int i = 0; i < 2048; ++i) old_t[(size_t)i] = 100 + (i * 13) % 50000;
        new_t = old_t;
        for (int i = 100; i < 116; ++i) new_t[(size_t)i] = 99999 + i; // Delta==0 edit [100..116)
        auto m0 = find_best_fuzzy_match(old_t, new_t, 100, 512, 64, 256, true, 8192);
        ok = ok && m0.hit && m0.delta == 0 && m0.r_end == 628 && m0.s_end == 1984 && m0.saved_tok == 1356;
        // Delta != 0 (+20 insertion + tail edit so rolling-hash middle-block path is exercised)
        std::vector<int> ins_t(old_t.begin(), old_t.begin() + 120);
        for (int i = 0; i < 20; ++i) ins_t.push_back(88000 + i);
        ins_t.insert(ins_t.end(), old_t.begin() + 120, old_t.begin() + 1950);
        for (int i = 0; i < 40; ++i) ins_t.push_back(77000 + i);
        auto m1 = find_best_fuzzy_match(old_t, ins_t, 120, 512, 64, 256, true, 8192);
        ok = ok && m1.hit && m1.delta == 20 && m1.r_end == 652 && m1.s_end == 1946 && m1.saved_tok == 1294;
        // Adversarial all-identical sequence with lcsuf==0 must hit path 2 and stay O(N).
        std::vector<int> rep_o(8192, 7), rep_n(8192, 7);
        rep_n[50] = 8;
        rep_n[8191] = 9;
        auto m2 = find_best_fuzzy_match(rep_o, rep_n, 50, 512, 64, 256, true, 16384);
        ok = ok && m2.hit && m2.saved_tok >= 7000;
    }
    std::fprintf(stderr, "  kv_rope_shift_f16 + fuzzy_matcher selftest: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool selftest_f16_unpack(VkCtx& ctx, const std::string& spv_path) {
    struct LocalPipeGuard {
        VkCtx* c;
        Pipeline* p;
        ~LocalPipeGuard() { if (c && p) c->destroy_pipeline(*p); }
    };
    struct LocalBufGuard {
        VkCtx* c;
        VkBuf* b;
        ~LocalBufGuard() { if (c && b) c->destroy_buffer(*b); }
    };
    Pipeline pipe = ctx.create_pipeline(spv_path, 2);
    LocalPipeGuard pg{&ctx, &pipe};
    std::vector<uint32_t> in_u32(32768u);
    for (uint32_t i = 0u; i < 32768u; ++i) in_u32[i] = (2u * i) | ((2u * i + 1u) << 16u);
    VkBuf bin = ctx.create_buffer(in_u32.size() * 4ull, true); LocalBufGuard gin{&ctx, &bin};
    VkBuf bout = ctx.create_buffer(65536ull * 4ull, true); LocalBufGuard gout{&ctx, &bout};
    ctx.upload(bin, in_u32.data(), in_u32.size() * 4ull);
    {
        Cmd cmd(ctx);
        cmd.dispatch(pipe, {&bin, &bout}, nullptr, 0, 128u, 1u, 1u);
        cmd.submit_wait();
    }
    std::vector<uint32_t> got(65536u);
    ctx.download(bout, got.data(), got.size() * 4ull);
    int bad = 0;
    for (uint32_t h = 0u; h < 65536u; ++h) {
        // Verify all 63,488 finite values (incl. +/-0 and all 2,046 subnormals) + +/-Inf.
        if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u) continue;
        float ref = fp16_to_f32((uint16_t)h);
        uint32_t ref_bits = 0u;
        std::memcpy(&ref_bits, &ref, 4);
        if (got[h] != ref_bits) ++bad;
    }
    std::fprintf(stderr, "  unpackHalf2x16 65536-pattern selftest: %s (finite+inf mismatch=%d)\n",
                 bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0;
}

static bool selftest_draft_silu(VkCtx& ctx, Pipeline& pipe) {
    const int T = 2, IN = 64;
    std::vector<float> A((size_t)T * IN), B((size_t)T * IN);
    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = std::sin((float)i * 0.17f) * 2.5f + 0.3f;
        B[i] = std::cos((float)i * 0.11f) * 1.7f - 0.2f;
    }
    const int nb = T * (IN / 32);
    std::vector<uint32_t> Q((size_t)nb * 9u, 0u);
    auto round_even = [](float x) { return round_even_f32(x); };
    for (int r = 0; r < T; ++r) {
        for (int b = 0; b < IN / 32; ++b) {
            int idx = (r * (IN / 32) + b);
            float y[32]; float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float g = A[(size_t)r * IN + b * 32 + i], u = B[(size_t)r * IN + b * 32 + i];
                float v = g / (1.0f + std::exp(-g));
                y[i] = v * u;
                float av = std::fabs(y[i]); if (av > amax) amax = av;
            }
            float d = amax == 0.0f ? 0.0f : div_rn_f32(amax, 127.0f);
            float id = amax != 0.0f ? div_rn_f32(127.0f, amax) : 0.0f;
            Q[(size_t)idx * 9u] = (uint32_t)f32_to_fp16(d);
            for (int sub = 0; sub < 8; ++sub) {
                uint32_t word = 0;
                for (int k = 0; k < 4; ++k) {
                    float rq = round_even(y[sub * 4 + k] * id);
                    int q = (int)rq; if (q > 127) q = 127; if (q < -127) q = -127;
                    word |= (uint32_t)(q & 0xFF) << (8 * k);
                }
                Q[(size_t)idx * 9u + 1 + sub] = word;
            }
        }
    }
    VkBuf ba = ctx.create_buffer(A.size() * 4, true), bb = ctx.create_buffer(B.size() * 4, true);
    VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
    std::memcpy(ba.mapped, A.data(), A.size() * 4); std::memcpy(bb.mapped, B.data(), B.size() * 4);
    {
        Cmd cmd(ctx);
        PC_QuantQ8 pc{(uint32_t)T, (uint32_t)IN};
        cmd.dispatch(pipe, {&ba, &bb, &bq}, &pc, sizeof(pc), (uint32_t)((nb + 3) / 4), 1, 1);
        cmd.submit_wait();
    }
    std::vector<uint32_t> got(Q.size());
    ctx.download(bq, got.data(), got.size() * 4);
    int bad = 0; int maxdq = 0;
    for (size_t i = 0; i < Q.size(); ++i) {
        if (got[i] != Q[i]) {
            ++bad;
            if ((i % 9) != 0) {
                for (int k = 0; k < 4; ++k) {
                    int a = (int)((got[i] >> (8 * k)) & 0xFFu); if (a >= 128) a -= 256;
                    int b = (int)((Q[i] >> (8 * k)) & 0xFFu); if (b >= 128) b -= 256;
                    int d = std::abs(a - b); if (d > maxdq) maxdq = d;
                }
            }
        }
    }
    std::fprintf(stderr, "  draft silu_mul_quant_q8 selftest: %s (mismatch_words=%d maxdq=%d)\n",
                 bad == 0 ? "PASS" : "FAIL", bad, maxdq);
    ctx.destroy_buffer(ba); ctx.destroy_buffer(bb); ctx.destroy_buffer(bq);
    return bad == 0;
}

static bool selftest_draft_attn(VkCtx& ctx, Pipeline& pipe) {
    auto run_case = [&](int T, int ctxlen, int swa, float scale, int ctx_min = 0) -> bool {
        const int NH = 32, NKV = 8, D = 128;
        std::vector<float> Q((size_t)T * NH * D), Kn((size_t)T * NKV * D), Vn((size_t)T * NKV * D);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = std::sin((float)i * 0.013f + 0.2f) * 0.4f;
        for (size_t i = 0; i < Kn.size(); ++i) { Kn[i] = std::cos((float)i * 0.017f) * 0.3f; Vn[i] = std::sin((float)i * 0.019f + 0.5f) * 0.3f; }
        std::vector<uint16_t> Kc((size_t)ctxlen * NKV * D), Vc((size_t)ctxlen * NKV * D);
        for (size_t i = 0; i < Kc.size(); ++i) {
            Kc[i] = f32_to_fp16(std::sin((float)i * 0.007f) * 0.4f);
            Vc[i] = f32_to_fp16(std::cos((float)i * 0.009f) * 0.4f);
        }
        // Poison unpopulated rows [0, ctx_min) with fp16 NaN to prove ctx_min never reads below floor.
        for (int p = 0; p < std::min(ctx_min, ctxlen); ++p) {
            for (int i = 0; i < NKV * D; ++i) {
                Kc[(size_t)p * NKV * D + (size_t)i] = 0x7E00u;
                Vc[(size_t)p * NKV * D + (size_t)i] = 0x7E00u;
            }
        }
        // CPU reference
        std::vector<float> ref((size_t)T * NH * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            int qpos = ctxlen + t;
            int p_lo = (qpos + 1 > swa) ? (qpos + 1 - swa) : 0;
            if (ctx_min > p_lo) p_lo = ctx_min;
            for (int h = 0; h < NH; ++h) {
                int kh = h / (NH / NKV);
                std::vector<float> scores; std::vector<int> vkind; std::vector<int> vidx;
                for (int p = p_lo; p < ctxlen; ++p) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += Q[((size_t)t * NH + h) * D + d] * fp16_to_f32(Kc[((size_t)p * NKV + kh) * D + d]);
                    scores.push_back(dot * scale); vkind.push_back(0); vidx.push_back(p);
                }
                for (int kt = 0; kt < T; ++kt) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += Q[((size_t)t * NH + h) * D + d] * Kn[((size_t)kt * NKV + kh) * D + d];
                    scores.push_back(dot * scale); vkind.push_back(1); vidx.push_back(kt);
                }
                float mx = -1e30f; for (float scv : scores) mx = std::max(mx, scv);
                float sum = 0.0f;
                for (size_t i = 0; i < scores.size(); ++i) { scores[i] = std::exp(scores[i] - mx); sum += scores[i]; }
                for (size_t i = 0; i < scores.size(); ++i) {
                    float w = scores[i] / sum;
                    for (int d = 0; d < D; ++d) {
                        float v = vkind[i] == 0 ? fp16_to_f32(Vc[((size_t)vidx[i] * NKV + kh) * D + d])
                                                : Vn[((size_t)vidx[i] * NKV + kh) * D + d];
                        ref[((size_t)t * NH + h) * D + d] += w * v;
                    }
                }
            }
        }
        VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bkn = ctx.create_buffer(Kn.size() * 4, true);
        VkBuf bvn = ctx.create_buffer(Vn.size() * 4, true);
        VkBuf bkc = ctx.create_buffer(Kc.size() * 2, true);
        VkBuf bvc = ctx.create_buffer(Vc.size() * 2, true);
        VkBuf bo = ctx.create_buffer(ref.size() * 4, true);
        std::memcpy(bq.mapped, Q.data(), Q.size() * 4);
        std::memcpy(bkn.mapped, Kn.data(), Kn.size() * 4);
        std::memcpy(bvn.mapped, Vn.data(), Vn.size() * 4);
        std::memcpy(bkc.mapped, Kc.data(), Kc.size() * 2);
        std::memcpy(bvc.mapped, Vc.data(), Vc.size() * 2);
        {
            Cmd cmd(ctx);
            PC_DraftAttn pc{(uint32_t)T, (uint32_t)NH, (uint32_t)NKV, (uint32_t)ctxlen, (uint32_t)ctxlen, (uint32_t)swa, scale, (uint32_t)ctx_min};
            cmd.dispatch(pipe, {&bq, &bkc, &bvc, &bkn, &bvn, &bo}, &pc, sizeof(pc),
                         (uint32_t)((T * NH + 7) / 8), 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> got(ref.size());
        ctx.download(bo, got.data(), got.size() * 4);
        float maxerr = 0.0f;
        bool has_nan = false;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(got[i])) { has_nan = true; break; }
            maxerr = std::max(maxerr, std::fabs(got[i] - ref[i]));
        }
        bool ok = !has_nan && (maxerr <= 2.0e-4f);
        std::fprintf(stderr, "  draft_attn_d128 selftest (T=%d ctx=%d swa=%d ctx_min=%d scale=%.6f): %s (maxerr=%g tol=2e-4)\n",
                     T, ctxlen, swa, ctx_min, scale, ok ? "PASS" : "FAIL", maxerr);
        ctx.destroy_buffer(bq); ctx.destroy_buffer(bkn); ctx.destroy_buffer(bvn);
        ctx.destroy_buffer(bkc); ctx.destroy_buffer(bvc); ctx.destroy_buffer(bo);
        return ok;
    };
    const float sc = 0.08838834764831845f;
    bool ok = run_case(5, 5, 1024, sc);
    ok = run_case(5, 70, 1024, sc) && ok;
    ok = run_case(2, 1030, 1024, sc) && ok;
    ok = run_case(5, 70, 1024, sc, 40) && ok; // E5: poisoned [0,40) never read
    ok = run_case(5, 70, 1024, sc, 70) && ok; // E5: all-context-empty fallback (noise-only)
    return ok;
}

static bool selftest_draft_attn_v2(VkCtx& ctx, Pipeline& p_v1, Pipeline& p_v2) {
    auto run_case = [&](int T, int pos0, int swa, int ctx_min) -> bool {
        const int NH = 32, NKV = 8, D = 128;
        const int ctxlen = pos0;
        const float scale = 0.08838834764831845f;
        std::vector<float> Q((size_t)T * NH * D), Kn((size_t)T * NKV * D), Vn((size_t)T * NKV * D);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = std::sin((float)i * 0.013f + 0.2f) * 0.4f;
        for (size_t i = 0; i < Kn.size(); ++i) {
            Kn[i] = std::cos((float)i * 0.017f) * 0.3f;
            Vn[i] = std::sin((float)i * 0.019f + 0.5f) * 0.3f;
        }
        const size_t kvrows = (size_t)std::max(1, ctxlen);
        std::vector<uint16_t> Kc(kvrows * NKV * D), Vc(kvrows * NKV * D);
        for (size_t i = 0; i < Kc.size(); ++i) {
            Kc[i] = f32_to_fp16(std::sin((float)i * 0.007f) * 0.4f);
            Vc[i] = f32_to_fp16(std::cos((float)i * 0.009f) * 0.4f);
        }
        // Poison unpopulated rows [0, ctx_min) with fp16 NaN: neither kernel may read them.
        for (int p = 0; p < std::min(ctx_min, ctxlen); ++p)
            for (int i = 0; i < NKV * D; ++i) {
                Kc[(size_t)p * NKV * D + (size_t)i] = 0x7E00u;
                Vc[(size_t)p * NKV * D + (size_t)i] = 0x7E00u;
            }
        VkBuf bq = ctx.create_buffer(Q.size() * 4, true);
        VkBuf bkn = ctx.create_buffer(Kn.size() * 4, true);
        VkBuf bvn = ctx.create_buffer(Vn.size() * 4, true);
        VkBuf bkc = ctx.create_buffer(Kc.size() * 2, true);
        VkBuf bvc = ctx.create_buffer(Vc.size() * 2, true);
        VkBuf bo1 = ctx.create_buffer((size_t)T * NH * D * 4, true);
        VkBuf bo2 = ctx.create_buffer((size_t)T * NH * D * 4, true);
        std::memcpy(bq.mapped, Q.data(), Q.size() * 4);
        std::memcpy(bkn.mapped, Kn.data(), Kn.size() * 4);
        std::memcpy(bvn.mapped, Vn.data(), Vn.size() * 4);
        std::memcpy(bkc.mapped, Kc.data(), Kc.size() * 2);
        std::memcpy(bvc.mapped, Vc.data(), Vc.size() * 2);
        {
            Cmd cmd(ctx);
            PC_DraftAttn pc{(uint32_t)T, (uint32_t)NH, (uint32_t)NKV, (uint32_t)ctxlen,
                            (uint32_t)pos0, (uint32_t)swa, scale, (uint32_t)ctx_min};
            cmd.dispatch(p_v1, {&bq, &bkc, &bvc, &bkn, &bvn, &bo1}, &pc, sizeof(pc),
                         (uint32_t)((T * NH + 7) / 8), 1, 1);
            const uint32_t ntiles = (uint32_t)((T + 3) / 4);
            cmd.dispatch(p_v2, {&bq, &bkc, &bvc, &bkn, &bvn, &bo2}, &pc, sizeof(pc),
                         ntiles * (uint32_t)NKV, 1, 1);
            cmd.submit_wait();
        }
        std::vector<float> g1(Q.size()), g2(Q.size());
        ctx.download(bo1, g1.data(), g1.size() * 4);
        ctx.download(bo2, g2.data(), g2.size() * 4);
        size_t bitdiff = 0;
        float maxerr = 0.0f;
        bool has_nan = false;
        for (size_t i = 0; i < g1.size(); ++i) {
            if (!std::isfinite(g1[i]) || !std::isfinite(g2[i])) has_nan = true;
            uint32_t a, b;
            std::memcpy(&a, &g1[i], 4);
            std::memcpy(&b, &g2[i], 4);
            if (a != b) {
                ++bitdiff;
                float e = std::fabs(g1[i] - g2[i]);
                if (e > maxerr) maxerr = e;
            }
        }
        bool ok = !has_nan && bitdiff == 0;
        std::fprintf(stderr,
                     "  draft_attn_d128_v2 selftest (T=%d pos0=%d swa=%d ctx_min=%d): %s (bitdiff=%zu/%zu maxerr=%g)\n",
                     T, pos0, swa, ctx_min, ok ? "PASS" : "FAIL", bitdiff, g1.size(), maxerr);
        ctx.destroy_buffer(bq); ctx.destroy_buffer(bkn); ctx.destroy_buffer(bvn);
        ctx.destroy_buffer(bkc); ctx.destroy_buffer(bvc);
        ctx.destroy_buffer(bo1); ctx.destroy_buffer(bo2);
        return ok;
    };
    bool ok = run_case(2, 8, 1024, 0);       // basic T=2
    ok = run_case(5, 70, 1024, 0) && ok;     // T=5 (tail tile partial)
    ok = run_case(8, 1022, 512, 0) && ok;    // SWA edge: p_lo varies within/across tiles
    ok = run_case(8, 70, 25, 48) && ok;      // ctx_min > p_lo + poisoned [0,48)
    ok = run_case(8, 70, 1024, 70) && ok;    // all-context-empty (noise-only)
    ok = run_case(1, 0, 1024, 0) && ok;      // pos0 == 0, T=1
    ok = run_case(5, 0, 1024, 0) && ok;      // pos0 == 0, T=5
    ok = run_case(3, 1023, 512, 0) && ok;    // tail T=3 at SWA edge
    return ok;
}

Model::~Model() {
    if (ctx && ctx->dev != VK_NULL_HANDLE) vkDeviceWaitIdle(ctx->dev);
    std::fprintf(stderr, "q4 counters run=%s tiled_scalar=%llu tiled_base=%llu tiled_pf=%llu tiled_bm128=%llu tiled_embed=%llu rowmajor_scalar=%llu rowmajor_base=%llu rowmajor_pf=%llu rowmajor_tbatch=%llu rowmajor_bn128=%llu rowmajor_bm128=%llu rowmajor_embed=%llu tiled_bm64=%llu rowmajor_bm64=%llu counters_version=2 tiled_bm64_bn128=%llu tiled_bm128_bk32=%llu rowmajor_bm128_bk32=%llu tiled_bm128_bk64=%llu rowmajor_bm128_bk64=%llu\n",
                 q4_run_label.c_str(), (unsigned long long)q4_ct_scalar_t, (unsigned long long)q4_ct_base_t,
                 (unsigned long long)q4_ct_pf_t, (unsigned long long)q4_ct_bm128_t, (unsigned long long)q4_ct_embed_t,
                 (unsigned long long)q4_ct_scalar_r, (unsigned long long)q4_ct_base_r, (unsigned long long)q4_ct_pf_r,
                 (unsigned long long)q4_ct_tbatch_r, (unsigned long long)q4_ct_bn128_r, (unsigned long long)q4_ct_bm128_r,
                 (unsigned long long)q4_ct_embed_r, (unsigned long long)q4_ct_bm64_t, (unsigned long long)q4_ct_bm64_r,
                 (unsigned long long)q4_ct_bm64_bn128_t,
                 (unsigned long long)q4_ct_bm128_bk32_t, (unsigned long long)q4_ct_bm128_bk32_r,
                 (unsigned long long)q4_ct_bm128_bk64_t, (unsigned long long)q4_ct_bm128_bk64_r);
    std::fprintf(stderr, "q3 counters run=%s decode=%llu counters_version=3\n",
                 q4_run_label.c_str(), (unsigned long long)q3_ct_decode);
    if ((sparse_up_gate || gate_up_fused) && sparse_up_stats_on && b_sparse_up_stats.buf != VK_NULL_HANDLE && b_sparse_up_stats.mapped) {
        const uint32_t sk = ((uint32_t*)b_sparse_up_stats.mapped)[0];
        const uint32_t wv = ((uint32_t*)b_sparse_up_stats.mapped)[1];
        sparse_up_skips = sk;
        sparse_up_waves = wv;
        std::fprintf(stderr, "sparse_up counters dispatches=%llu fused=%llu skips=%llu waves=%llu skip_pct=%.3f\n",
                     (unsigned long long)q4_ct_sparse_up, (unsigned long long)q4_ct_gate_up_sparse,
                     (unsigned long long)sk, (unsigned long long)wv,
                     wv > 0u ? 100.0 * (double)sk / (double)wv : 0.0);
    }
    if (sparse_down_gate && sparse_down_stats_on && b_sparse_down_stats.buf != VK_NULL_HANDLE && b_sparse_down_stats.mapped) {
        const uint32_t sk = ((uint32_t*)b_sparse_down_stats.mapped)[0];
        const uint32_t tot = ((uint32_t*)b_sparse_down_stats.mapped)[1];
        std::fprintf(stderr, "sparse_down counters dispatches=%llu skips=%llu total=%llu skip_pct=%.3f\n",
                     (unsigned long long)q4_ct_sparse_down,
                     (unsigned long long)sk, (unsigned long long)tot,
                     tot > 0u ? 100.0 * (double)sk / (double)tot : 0.0);
    }
    if (ctx && ctx->dev != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->dev);
        draft.reset();
        auto db = [&](VkBuf& b) { ctx->destroy_buffer(b); };
        auto dp = [&](Pipeline& p) { ctx->destroy_pipeline(p); };
        for (auto& kv : weights) db(kv.second);
        weights.clear();
        for (auto& b : kv_k) db(b);
        for (auto& b : kv_v) db(b);
        for (auto& b : draft_kv_k) db(b);
        for (auto& b : draft_kv_v) db(b);
        kv_k.clear(); kv_v.clear(); draft_kv_k.clear(); draft_kv_v.clear();
        for (VkBuf* b : {&b_ids, &b_x, &b_tmp, &b_tmp2, &b_y, &b_q, &b_k, &b_v, &b_attn, &b_scores,
                         &b_gate, &b_up, &b_mlp, &b_gu_l2q_cnt, &b_sparse_up_stats, &b_sd_mask, &b_sparse_down_stats,
                         &b_ple_token, &b_ple_proj, &b_ple_tmp, &b_ple, &b_ple_gate, &b_ple_gate2,
                         &b_logits, &b_argmax, &b_spec_stats, &b_spec_out, &b_spec_rng, &b_spec_in, &b_gram_mask, &b_xq, &b_side_x, &b_side_xq, &b_side_y, &b_side_dbg,
                         &b_xq4_data, &b_xq4_meta, &b_fa2_scores, &b_dec_o, &b_dec_ml, &b_gelu_table,
                         &b_dflash_feats, &b_draft_inp, &b_draft_norm, &b_draft_kproj, &b_draft_vproj,
                         &b_draft_k, &b_draft_v, &b_draft_fcin, &b_draft_ids, &b_draft_x, &b_draft_q,
                         &b_draft_qn, &b_draft_knoise, &b_draft_vnoise, &b_draft_attn, &b_draft_o,
                         &b_draft_gate, &b_draft_up, &b_draft_out}) db(*b);
        for (Pipeline* p : {&p_matmul_q8, &p_matmul_q8t, &p_matmul_q8_tiled, &p_matmul_q8_wmma,
                            &p_matmul_q8_wmma_fast_scale, &p_matmul_q8_wmma16, &p_matmul_q8_wmma16_pf,
                            &p_matmul_f32, &p_matmul_f32_tiled,
                            &p_matmul_f32_wmma_f16, &p_matmul_f32_tbatch, &p_rmsnorm, &p_embed,
                            &p_embed_q4, &p_rope, &p_attn_scores, &p_softmax, &p_attn_value,
                            &p_dec_attn_d256, &p_dec_attn_d512, &p_dec_attn_combine,
                            &p_dec_attn_tbatch_d256, &p_dec_attn_tbatch_d512, &p_dec_attn_tbatch_d512_v2, &p_dec_attn_combine_tbatch,
                            &p_fa2_d256, &p_fa2_d512, &p_fa2_d256_online, &p_fa2_d512_online,
                            &p_fa2_d256_online_v2, &p_fa2_d512_online_v2,
                            &p_fa2_d256_online_v3, &p_fa2_d512_online_v3,
                            &p_fa2_d256_online_v4, &p_fa2_d512_online_v4,
                            &p_fa2_d256_online_v5, &p_fa2_d512_online_v5,
                            &p_gelu_mul, &p_gelu_mul_ple, &p_gelu_mul_quant_q8, &p_gelu_mul_quant_q4,
                            &p_add_rmsnorm_quant_q8, &p_add_rmsnorm_quant_q4,
                            &p_add_scale_rmsnorm_quant_q4, &p_add_scale_rmsnorm_quant_q8, &p_add, &p_scale, &p_ple_combine,
                            &p_softcap, &p_rmsnorm_add, &p_rmsnorm_quant_q4, &p_rmsnorm_quant_q8,
                            &p_qkv_norm_rope_kv16, &p_kv_rope_shift_f16, &p_rmsnorm_add_quant_q4,
                            &p_dflash_capture, &p_draft_attn, &p_draft_attn_d128_v2, &p_silu_mul_quant_q8, &p_silu_mul_quant_q4,
                            &p_gather_cols, &p_q4_side_apply, &p_argmax, &p_spec_row_stats, &p_spec_row_stats_v2, &p_spec_row_stats_v2_finalize, &p_spec_reject, &p_rope_rows,
                            &p_kv_store_rows, &p_quant_q8, &p_quant_q4_act, &p_fwht_quant_q4_act,
                            &p_fwht_rt, &p_matmul_q3, &p_matmul_q4, &p_matmul_q4_sparse_up,
                            &p_matmul_q4_gate_up_sparse, &p_gelu_mul_compact, &p_matmul_q4_sparse_down,
                            &p_matmul_q4_wmma, &p_matmul_q4_wmma_bk32, &p_matmul_q4_wmma_bk64,
                            &p_matmul_q4_wmma_bk64_ring, &p_matmul_q4_wmma_gate_up_gelu,
                            &p_matmul_q4_wmma_gate_up_gelu_ring, &p_matmul_q4_wmma_gate_up_gelu_l2q, &p_matmul_q4_wmma64,
                            &p_matmul_q4_wmma64_bn128, &p_matmul_q4_wmma16,
                            &p_matmul_q4_wmma16_bn128, &p_matmul_q4_wmma16_pf,
                            &p_matmul_q4_wmma16_pf_bn32, &p_matmul_q4_wmma16_gate_up_gelu_l2q,
                            &p_matmul_q4_tbatch, &p_matmul_q8_tbatch, &p_f32_to_f16}) dp(*p);
    } else if (draft) {
        draft->ctx = nullptr;
    }
}

void Model::load(const std::string& iris_path, const std::string& shader_dir) {
    ref_attn = std::getenv("IRIS_REF_ATTN") != nullptr;
    ref_dec_attn = std::getenv("IRIS_REF_DECODE_ATTN") != nullptr;
    batch_verify_attn_v2 = env_on("IRIS_BATCH_VERIFY_ATTN_V2");
    {
        const char* bve = std::getenv("IRIS_BATCH_VERIFY_ATTN");
        if (bve && bve[0] != '\0') {
            batch_verify_attn = (bve[0] != '0');
            if (!batch_verify_attn) batch_verify_attn_v2 = false; // must match 8*64 b_dec_o allocation
        } else {
            batch_verify_attn = batch_verify_attn_v2;
        }
    }
    fa2_online = env_on("IRIS_FA2_ONLINE");
    fa2_online_v2 = env_on("IRIS_FA2_ONLINE_V2");
    fa2_online_v3 = env_on("IRIS_FA2_ONLINE_V3");
    fa2_online_v4 = env_on("IRIS_FA2_ONLINE_V4");
    fa2_online_v5 = env_on("IRIS_FA2_ONLINE_V5");
    fuse_norm_add = env_on("IRIS_FUSE_NORM_ADD");
    fuse_preattn_quant = env_on("IRIS_FUSE_PREATTN_QUANT");
    fuse_interlayer = env_on("IRIS_FUSE_INTERLAYER");
    fuse_qkv_norm_rope = env_on("IRIS_FUSE_QKV_NORM_ROPE");
    fuse_postff_ple = env_on("IRIS_FUSE_POSTFF_PLE");
    q4_bk32_swizzle = 0u;
    q4_swizzle_auto = false;
    prefill_kv_share_elide = env_on("IRIS_PREFILL_KV_SHARE_ELIDE");
    prefill_l23_cut = env_on("IRIS_PREFILL_L23_CUT");
    prefill_dflash_approx_tap36 = env_on("IRIS_PREFILL_DFLASH_APPROX_TAP36");
    prefix_lazy_draft_kv = env_on("IRIS_PREFIX_LAZY_DRAFT_KV");
    q4_lds_ring = env_on("IRIS_Q4_LDS_RING");
    q8_wmma_fast_scale = env_on("IRIS_Q8_WMMA_FAST_SCALE");
    q8_verify_fast = env_on("IRIS_Q8_VERIFY_FAST");
    {
        const char* vfe = std::getenv("IRIS_VERIFY_FUSE");
        if (vfe && vfe[0] != '\0') verify_fuse = (vfe[0] != '0');
        else verify_fuse = q8_verify_fast;
    }
    fuse_gate_up_l2_quant = env_on("IRIS_FUSE_GATE_UP_L2_QUANT");
    gpu_spec_sample = env_on("IRIS_GPU_SPEC_SAMPLE");
    gpu_spec_fast_stats = gpu_spec_sample && env_on("IRIS_GPU_SPEC_FAST_STATS");
    draft_q4 = env_on("IRIS_DRAFT_Q4");
    fuse_verify_gate_up = env_on("IRIS_FUSE_VERIFY_GATE_UP");
    fuzzy_prefix_enabled = env_on("IRIS_SERVE_FUZZY_PREFIX");
    fuse_gate_up_gelu = env_on("IRIS_FUSE_GATE_UP_GELU");
    if (const char* e = std::getenv("IRIS_Q4_BK32_SWIZZLE")) {
        if (e[0] != '\0') {
            char* end = nullptr;
            long v = std::strtol(e, &end, 10);
            if (end != e) {
                if (v == 1) q4_bk32_swizzle = 6u;
                else if (v >= 2) q4_bk32_swizzle = (uint32_t)std::min(v, 4096L);
            }
        }
    }
    if (const char* e = std::getenv("IRIS_Q4_SWIZZLE")) {
        if (e[0] != '\0') {
            std::string sv(e);
            if (sv == "auto" || sv == "1") {
                q4_swizzle_auto = true;
            } else {
                char* end = nullptr;
                long v = std::strtol(e, &end, 10);
                if (end != e && *end == '\0') {
                    if (v >= 2) { q4_bk32_swizzle = (uint32_t)std::min(v, 4096L); q4_swizzle_auto = false; }
                    else if (v == 0) { q4_bk32_swizzle = 0u; q4_swizzle_auto = false; }
                }
            }
        }
    }
    if (q4_swizzle_auto)
        std::fprintf(stderr, "  IRIS_Q4_SWIZZLE=auto active (adaptive L2 <=1.5 MiB group_n for bk64/bk32/gate_up_gelu)\n");
    else if (q4_bk32_swizzle > 0u)
        std::fprintf(stderr, "  IRIS_Q4_BK32_SWIZZLE active (group_n=%u, bk64/bk32/gate_up_gelu)\n", q4_bk32_swizzle);
    if (prefill_kv_share_elide)
        std::fprintf(stderr, "  IRIS_PREFILL_KV_SHARE_ELIDE=1 active (exact causal-cone tail compaction in shared-KV layers)\n");
    if (prefill_l23_cut)
        std::fprintf(stderr, "  IRIS_PREFILL_L23_CUT=1 active (E1 compact layer first_shared-1 right after KV write)\n");
    if (prefill_dflash_approx_tap36)
        std::fprintf(stderr, "  IRIS_PREFILL_DFLASH_APPROX_TAP36=1 active (H6 target-lossless DFlash proxy tap>first_shared)\n");
    if (prefix_lazy_draft_kv)
        std::fprintf(stderr, "  IRIS_PREFIX_LAZY_DRAFT_KV=1 active (E5 valid-range tracked draft_kv enables SWA pruning with --prefix-reuse)\n");
    if (q8_wmma_fast_scale)
        std::fprintf(stderr, "  IRIS_Q8_WMMA_FAST_SCALE=1 requested (E3b 4-lane hardware scale unpack in matmul_q8_wmma)\n");
    if (q8_verify_fast)
        std::fprintf(stderr, "  IRIS_Q8_VERIFY_FAST=1 requested (prefetched Q8 WMMA16 T=1..16 + sibling overlap + Q8 norm/interlayer fusion)\n");
    if (verify_fuse)
        std::fprintf(stderr, "  IRIS_VERIFY_FUSE=1 active (keeps bit-exact norm/quant/QKV fusions active on verify_decode_attn T<=16)\n");
    if (fuse_gate_up_l2_quant)
        std::fprintf(stderr, "  IRIS_FUSE_GATE_UP_L2_QUANT=1 requested (E4 L2 last-arriver quantize inside gate_up_gelu_ring)\n");
    if (fuse_verify_gate_up)
        std::fprintf(stderr, "  IRIS_FUSE_VERIFY_GATE_UP=1 requested (BM=16 BN=32 fused gate+up+gelu_l2q verify + BN=32 w.down)\n");
    fast_draft_norm = env_on("IRIS_DFLASH_FAST_DRAFT_NORM") || fuse_norm_add;
    fast_barriers = env_on("IRIS_FAST_BARRIERS");
    // IRIS_SPARSE_UP_GATE=1: gate-predicated sparse-UP decode GEMV (default OFF).
    // IRIS_SPARSE_UP_GATE=1 alone -> exact bit-exact mode (skip iff gelu(gate) == 0,
    // i.e. g <= -10.0f through the downstream gelu_table LUT). Optional
    // IRIS_SPARSE_UP_EPS=<float> switches to the KL-gated approx mode
    // (skip iff |gelu(gate)| <= eps). Applies ONLY to w.up at T==1 decode.
    sparse_up_gate = env_on("IRIS_SPARSE_UP_GATE");
    sparse_up_stats_on = env_on("IRIS_SPARSE_UP_STATS");
    sparse_up_eps = 0.0f;
    if (const char* e = std::getenv("IRIS_SPARSE_UP_EPS")) {
        if (e[0] != '\0') {
            char* end = nullptr;
            float v = std::strtof(e, &end);
            if (end != e && v > 0.0f) sparse_up_eps = v;
        }
    }
    if (sparse_up_gate)
        std::fprintf(stderr, "  IRIS_SPARSE_UP_GATE=1 active (mode=%s eps=%g, matmul_q4_sparse_up T=1 w.up only)\n",
                     sparse_up_eps > 0.0f ? "approx" : "exact", (double)sparse_up_eps);
    // IRIS_MLP_GATE_UP_FUSED=1: fused T=1 decode gate + sparse-UP GEMV (default OFF).
    // One dispatch per MLP layer computes the gate GEMV (verbatim matmul_q4.comp loop)
    // and the gate-predicated sparse-UP GEMV (verbatim matmul_q4_sparse_up.comp loop),
    // deleting the per-layer gate->up barrier. Exact mode (no IRIS_SPARSE_UP_EPS) is
    // bit-exact vs the unfused pair; IRIS_SPARSE_UP_EPS / IRIS_SPARSE_UP_STATS keep
    // their semantics for the fused kernel. Takes precedence over the separate
    // IRIS_SPARSE_UP_GATE dispatch pair whenever its guards pass.
    gate_up_fused = env_on("IRIS_MLP_GATE_UP_FUSED");
    if (gate_up_fused)
        std::fprintf(stderr, "  IRIS_MLP_GATE_UP_FUSED=1 active (mode=%s eps=%g, matmul_q4_gate_up_sparse T=1 gate+up fused, no gate->up barrier)\n",
                     sparse_up_eps > 0.0f ? "approx" : "exact", (double)sparse_up_eps);
    // IRIS_SPARSE_DOWN_GATE=1: opt-in two-sided sparse MLP using load-time exact
    // column-transposed w.down_T (default OFF). If IRIS_SPARSE_DOWN_EPS is unset,
    // inherits IRIS_SPARSE_UP_EPS (so setting IRIS_SPARSE_UP_EPS activates both sides).
    sparse_down_gate = env_on("IRIS_SPARSE_DOWN_GATE");
    sparse_down_stats_on = env_on("IRIS_SPARSE_DOWN_STATS");
    sparse_down_eps = sparse_up_eps;
    if (const char* e = std::getenv("IRIS_SPARSE_DOWN_EPS")) {
        if (e[0] != '\0') {
            char* end = nullptr;
            float v = std::strtof(e, &end);
            if (end != e) sparse_down_eps = v > 0.0f ? v : 0.0f;
        }
    }
    if (sparse_down_gate)
        std::fprintf(stderr, "  IRIS_SPARSE_DOWN_GATE=1 active (mode=%s eps=%g, exact column-transposed w.down_T T=1 only)\n",
                     sparse_down_eps > 0.0f ? "approx" : "exact", (double)sparse_down_eps);
    // IRIS_FWHT_Q3=1: opt-in exact block-128 FWHT rotation (activation side
    // FWHT_SCALE_A = H/16, pairing with the quantizer's weight-side H/8 so the two
    // rotations cancel exactly in W*(H/8)*(H/16)x = W x) fused into the
    // pre-FF activation quantize, paired with Q3_AFFINE_G128 (3.25 bpw) FWHT-rotated
    // mlp.gate_proj/mlp.up_proj weights (IRIS v2). Default OFF: v1 models and the
    // legacy gate/up path are byte-for-byte unchanged. Fail-closed: a Q3 tensor with
    // the flag off, or a failed FWHT/matmul_q3 selftest with the flag on, is a hard
    // error (never silently computes with mismatched activation/weight rotation).
    fwht_q3 = env_on("IRIS_FWHT_Q3");
    if (fwht_q3)
        std::fprintf(stderr, "  IRIS_FWHT_Q3=1 active (FWHT-128 rotated pre-FF gate/up activations + Q3_AFFINE_G128 gate/up weights, 3.25 bpw)\n");
    q8_verify_mode = 1; // default: wmma16 (bit-exact vs scalar, 1.6x-3.1x faster on mixed Q8/Q4)
    if (const char* e = std::getenv("IRIS_Q8_VERIFY_MODE")) {
        if (e[0] != '\0') {
            std::string m = e;
            if (m == "scalar" || m == "0") q8_verify_mode = 0;
            else if (m == "tbatch" || m == "2") q8_verify_mode = 2;
            else if (m == "wmma16" || m == "1") q8_verify_mode = 1;
            else std::fprintf(stderr, "  warning: unknown IRIS_Q8_VERIFY_MODE='%s', defaulting to wmma16\n", e);
        }
    }
    prefill_flush_stride = env_int_min1("IRIS_PREFILL_FLUSH_STRIDE", 1);
    verify_no_layer_flush = env_on("IRIS_VERIFY_NO_LAYER_FLUSH");
    if (env_on("IRIS_DFLASH_FAST_CYCLE")) {
        // Auto-enable single-submit verify (T<=16) unless IRIS_PREFILL_FLUSH_STRIDE
        // explicitly forces per-layer flushing (stride 1).
        const char* pfs = std::getenv("IRIS_PREFILL_FLUSH_STRIDE");
        if (pfs && pfs[0] != '\0' && prefill_flush_stride <= 1) verify_no_layer_flush = false;
        else verify_no_layer_flush = true;
    }
    // Opt-in additive IRIS_FAST=1 preset (Wave10). Applied after every individual
    // flag read so explicit per-flag env vars (including =0) always win.
    // IRIS_NO_FAST=1 forces the preset off even when IRIS_FAST=1 is present.
    {
        auto explicit_env = [](const char* n) -> bool {
            const char* e = std::getenv(n);
            return e && e[0] != '\0';
        };
        const bool iris_fast = env_on("IRIS_FAST") && !env_on("IRIS_NO_FAST");
        if (iris_fast) {
            // Explicit IRIS_FA2_ONLINE_V4=1 wins over the preset's V3 default.
            if (!explicit_env("IRIS_FA2_ONLINE_V3") && !fa2_online_v4 && !fa2_online_v5) fa2_online_v3 = true;
            if (!explicit_env("IRIS_FUSE_NORM_ADD")) fuse_norm_add = true;
            if (!explicit_env("IRIS_FAST_BARRIERS")) fast_barriers = true;
            if (!explicit_env("IRIS_FUSE_PREATTN_QUANT")) fuse_preattn_quant = true;
            if (!explicit_env("IRIS_FUSE_INTERLAYER")) fuse_interlayer = true;
            if (!explicit_env("IRIS_FUSE_QKV_NORM_ROPE")) fuse_qkv_norm_rope = true;
            if (!explicit_env("IRIS_FUSE_POSTFF_PLE")) fuse_postff_ple = true;
            if (!explicit_env("IRIS_PREFILL_FLUSH_STRIDE") && prefill_flush_stride < 42)
                prefill_flush_stride = 42;
            if (!explicit_env("IRIS_VERIFY_NO_LAYER_FLUSH")) {
                // FAST_CYCLE guard: only enable single-submit verify when no explicit
                // IRIS_PREFILL_FLUSH_STRIDE<=1 requests legacy per-layer flushing.
                const char* pfs = std::getenv("IRIS_PREFILL_FLUSH_STRIDE");
                if (!(pfs && pfs[0] != '\0' && prefill_flush_stride <= 1))
                    verify_no_layer_flush = true;
            }
            std::fprintf(stderr,
                "  IRIS_FAST=1 active (fa2_online_v3=%d fuse_norm_add=%d fast_barriers=%d "
                "fuse_preattn_quant=%d fuse_interlayer=%d fuse_qkv_norm_rope=%d fuse_postff_ple=%d "
                "prefill_flush_stride=%d verify_no_layer_flush=%d)\n",
                (int)fa2_online_v3, (int)fuse_norm_add, (int)fast_barriers,
                (int)fuse_preattn_quant, (int)fuse_interlayer, (int)fuse_qkv_norm_rope,
                (int)fuse_postff_ple, prefill_flush_stride, (int)verify_no_layer_flush);
        }
        if (env_on("IRIS_FAST_PHASE_GATE")) {
            const bool forced_off = env_on("IRIS_FAST_FORCE_SMALL");
            std::fprintf(stderr,
                "  IRIS_FAST_PHASE_GATE=1 active (phase_gate=%d forced_off=%d; suppresses prefill "
                "fusion/barrier bundle on verify_decode_attn && T<=16)\n",
                (int)!forced_off, (int)forced_off);
        }
        // Recompute fast_draft_norm after fuse_norm_add is resolved by the preset.
        fast_draft_norm = env_on("IRIS_DFLASH_FAST_DRAFT_NORM") || fuse_norm_add;
    }
    if (!ctx) throw std::runtime_error("Model::ctx not set");

    int fd = ::open(iris_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + iris_path);
    FdGuard fd_guard; fd_guard.fd = fd;
    auto pread = [&](void* buf, size_t n, uint64_t off) { pread_all(fd, buf, n, off); };

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 20) throw std::runtime_error("invalid IRIS file size: " + iris_path);
    const uint64_t file_size = (uint64_t)st.st_size;
    char magic[4]; pread(magic, 4, 0);
    if (std::memcmp(magic, IRIS_MAGIC, 4) != 0) throw std::runtime_error("bad IRIS magic");
    uint32_t ver = 0, ntensors = 0; uint64_t cfg_len = 0;
    pread(&ver, 4, 4); pread(&ntensors, 4, 8); pread(&cfg_len, 8, 12);
    if (ver != 1 && ver != 2) throw std::runtime_error("unsupported IRIS version");
    if (cfg_len > (64ull << 20) || 20ull + cfg_len > file_size)
        throw std::runtime_error("IRIS cfg_len out of bounds");
    if (ntensors > (1u << 20))
        throw std::runtime_error("IRIS ntensors exceeds cap");
    std::string cfg_json; cfg_json.resize((size_t)cfg_len);
    uint64_t pos = 20;
    pread(cfg_json.data(), (size_t)cfg_len, pos); pos += cfg_len;

    struct Entry { std::string name; std::vector<uint64_t> dims; uint32_t dtype; uint64_t offset, nbytes; };
    std::vector<Entry> entries;
    entries.reserve(ntensors);
    auto need_bytes = [&](uint64_t n) {
        if (n > file_size - pos) throw std::runtime_error("IRIS header truncated");
    };
    for (uint32_t i = 0; i < ntensors; ++i) {
        need_bytes(4);
        uint32_t nl = 0; pread(&nl, 4, pos); pos += 4;
        if (nl > 4096u) throw std::runtime_error("IRIS tensor name too long");
        need_bytes(nl);
        std::string name; name.resize(nl); pread(name.data(), nl, pos); pos += nl;
        need_bytes(4);
        uint32_t nd = 0; pread(&nd, 4, pos); pos += 4;
        if (nd > 8u) throw std::runtime_error("IRIS tensor ndim exceeds cap");
        need_bytes((uint64_t)nd * 8ull);
        std::vector<uint64_t> dims(nd);
        for (uint32_t d = 0; d < nd; ++d) { pread(&dims[d], 8, pos); pos += 8; }
        need_bytes(20);
        uint32_t dt = 0; uint64_t off = 0, nb = 0;
        pread(&dt, 4, pos); pread(&off, 8, pos + 4); pread(&nb, 8, pos + 12); pos += 20;
        if (off > file_size || nb > file_size - off)
            throw std::runtime_error("IRIS tensor offset/nbytes out of bounds: " + name);
        entries.push_back({name, dims, dt, off, nb});
    }

    // ---- parse config ----
    Json jc = parse_json(cfg_json);
    const Json* tc = jc.find("text_config");
    const Json& c = (tc && tc->is_object()) ? *tc : jc;
    cfg.hidden = (int)c.get_int("hidden_size", 2560);
    cfg.n_layers = (int)c.get_int("num_hidden_layers", 42);
    cfg.n_heads = (int)c.get_int("num_attention_heads", 8);
    cfg.n_kv = (int)c.get_int("num_key_value_heads", 2);
    cfg.head_dim_sliding = (int)c.get_int("head_dim", 256);
    cfg.head_dim_full = (int)c.get_int("global_head_dim", 512);
    cfg.sliding_window = (int)c.get_int("sliding_window", 512);
    cfg.vocab = (int)c.get_int("vocab_size", 262144);
    cfg.ple_dim = (int)c.get_int("hidden_size_per_layer_input", 256);
    cfg.intermediate = (int)c.get_int("intermediate_size", 10240);
    cfg.rms_eps = (float)c.get_double("rms_norm_eps", 1e-6);
    cfg.softcap = (float)c.get_double("final_logit_softcapping", 30.0);
    if (!std::isfinite(cfg.softcap) || cfg.softcap < 0.0f)
        throw std::runtime_error("invalid final_logit_softcapping");
    cfg.n_kv_shared = (int)c.get_int("num_kv_shared_layers", 18);
    if (cfg.hidden <= 0 || cfg.n_layers <= 0 || cfg.n_heads <= 0 || cfg.n_kv <= 0 ||
        cfg.head_dim_sliding <= 0 || cfg.head_dim_full <= 0 || cfg.sliding_window <= 0 ||
        cfg.vocab <= 0 || cfg.ple_dim <= 0 || cfg.intermediate <= 0)
        throw std::runtime_error("invalid non-positive model config dimension");
    if (cfg.n_kv_shared < 0 || cfg.n_kv_shared >= cfg.n_layers)
        throw std::runtime_error("invalid num_kv_shared_layers relative to num_hidden_layers");
    cfg.first_shared = cfg.n_layers - cfg.n_kv_shared;
    cfg.layer_types.resize(cfg.n_layers);
    {
        const Json* lt = c.find("layer_types");
        for (int i = 0; i < cfg.n_layers; ++i) {
            std::string s = (lt && lt->is_array() && (size_t)i < lt->arr.size()) ? lt->arr[i].as_string() : "sliding_attention";
            cfg.layer_types[i] = (s == "full_attention") ? 1 : 0;
        }
    }
    cfg.kv_src.assign(cfg.n_layers, -1);
    for (int i = cfg.first_shared; i < cfg.n_layers; ++i) {
        int src = -1;
        for (int j = cfg.first_shared - 1; j >= 0; --j) {
            if (cfg.layer_types[j] == cfg.layer_types[i]) { src = j; break; }
        }
        if (src < 0 || src >= cfg.first_shared)
            throw std::runtime_error("shared KV layer has no matching source layer: " + std::to_string(i));
        cfg.kv_src[i] = src;
    }
    {
        const Json* eos = c.find("eos_token_id");
        if (eos && eos->is_number()) cfg.eos_ids.push_back((int)eos->as_int());
        else if (eos && eos->is_array()) {
            for (const Json& v : eos->arr) if (v.is_number()) cfg.eos_ids.push_back((int)v.as_int());
        }
    }
    {
        const Json* rp = c.find("rope_parameters");
        if (rp && rp->is_object()) {
            const Json* sl = rp->find("sliding_attention");
            const Json* fu = rp->find("full_attention");
            if (sl && sl->is_object()) cfg.rope_theta_sliding = (float)sl->get_double("rope_theta", 10000.0);
            if (fu && fu->is_object()) {
                cfg.rope_theta_full = (float)fu->get_double("rope_theta", 1000000.0);
                cfg.partial_rotary = (float)fu->get_double("partial_rotary_factor", 0.25);
                if (!std::isfinite(cfg.partial_rotary) || cfg.partial_rotary < 0.0f || cfg.partial_rotary > 1.0f)
                    throw std::runtime_error("partial_rotary_factor must be in [0, 1]");
            }
        }
    }
    if (cfg.n_heads % cfg.n_kv != 0)
        throw std::runtime_error("num_attention_heads must be divisible by num_key_value_heads");
    std::fprintf(stderr, "model cfg: layers=%d hidden=%d heads=%d kv=%d dim_s=%d dim_f=%d vocab=%d eps=%g softcap=%g shared_from=%d\n",
                 cfg.n_layers, cfg.hidden, cfg.n_heads, cfg.n_kv, cfg.head_dim_sliding, cfg.head_dim_full,
                 cfg.vocab, cfg.rms_eps, cfg.softcap, cfg.first_shared);
    fuzzy_prefix_halo = cfg.sliding_window;
    if (const char* eh = std::getenv("IRIS_SERVE_FUZZY_HALO")) {
        if (eh[0] != '\0') {
            char* end = nullptr;
            long v = std::strtol(eh, &end, 10);
            if (end != eh && *end == '\0' && v >= 0 && v <= 32768L) fuzzy_prefix_halo = (int)v;
        }
    }
    fuzzy_prefix_tail = std::max(1, env_int_min1("IRIS_SERVE_FUZZY_TAIL", 64));
    fuzzy_prefix_min_saved = std::max(1, env_int_min1("IRIS_SERVE_FUZZY_MIN_SAVED", 256));

    // ---- load weights ----
    size_t total_loaded = 0;
    uint64_t g_tiled_buffers = 0, g_tiled_coherent = 0, g_q4_tensors = 0, g_q4_bytes = 0, g_tiled_down = 0, g_tiled_o = 0, g_tiled_generic = 0;
    uint64_t g_q3_tensors = 0, g_q3_bytes = 0;
    uint32_t g_crc = 0;
    const uint64_t g_max_scratch = 64ull << 20;
    struct BufGuard {
        VkCtx* ctx;
        VkBuf* buf;
        bool active = true;
        ~BufGuard() { if (active && ctx && buf) ctx->destroy_buffer(*buf); }
    };
    for (auto& e : entries) {
        if (weights.count(e.name))
            throw std::runtime_error("duplicate IRIS tensor name: " + e.name);
        uint64_t numel = 1;
        for (auto d : e.dims) numel = checked_mul_u64(numel, d, "tensor numel");
        VkBuf b;
        BufGuard bg{ctx, &b, true};
        if (e.dtype == (uint32_t)DType::Q8_0) {
            if (numel == 0 || (numel % Q8_BLOCK) != 0)
                throw std::runtime_error("Q8 tensor numel invalid: " + e.name);
            uint64_t nblocks = numel / Q8_BLOCK;
            uint64_t expect_disk = checked_mul_u64(nblocks, 34ull, "Q8 disk bytes");
            if (e.nbytes != expect_disk)
                throw std::runtime_error("Q8 tensor nbytes mismatch: " + e.name);
            uint64_t dbytes = checked_mul_u64(nblocks, 36ull, "Q8 gpu bytes");
            b = ctx->create_buffer(dbytes, true);
            // stream-convert 34-byte on-disk Q8 blocks to 36-byte (9 x u32) GPU layout
            const uint64_t blocks_per_chunk = 4u << 20; // ~140 MB read chunk
            std::vector<uint8_t> raw;
            std::vector<uint32_t> out;
            uint64_t b0 = 0;
            while (b0 < nblocks) {
                uint64_t nb = std::min(blocks_per_chunk, nblocks - b0);
                raw.resize(nb * 34);
                pread(raw.data(), raw.size(), e.offset + b0 * 34);
                out.resize(nb * 9);
                for (uint64_t i = 0; i < nb; ++i) {
                    const uint8_t* s = raw.data() + i * 34;
                    uint32_t* d = out.data() + i * 9;
                    uint16_t dval = (uint16_t)(s[0] | (s[1] << 8));
                    d[0] = dval;
                    for (int w = 0; w < 8; ++w) {
                        uint32_t word = 0;
                        for (int k = 0; k < 4; ++k) word |= (uint32_t)s[2 + w * 4 + k] << (8 * k);
                        d[1 + w] = word;
                    }
                }
                std::memcpy((char*)b.mapped + b0 * 36, out.data(), out.size() * 4);
                b0 += nb;
            }
            b.ir_dtype = (uint32_t)DType::Q8_0;
            total_loaded += dbytes;
        } else if (e.dtype == (uint32_t)DType::Q4_AFFINE_G128) {
            if (e.dims.size() < 2) throw std::runtime_error("Q4 tensor not 2D: " + e.name);
            uint64_t rows = e.dims[0];
            if (rows == 0) throw std::runtime_error("Q4 tensor has zero rows: " + e.name);
            uint64_t row_elems = numel / rows;
            if (row_elems == 0) throw std::runtime_error("Q4 tensor has zero row_elems: " + e.name);
            if (row_elems % Q4_GROUP != 0) throw std::runtime_error("Q4 row not multiple of 128: " + e.name);
            if (env_on("IRIS_D3_PREGATE_DIR") && ((rows % 64u) != 0u || (row_elems % 128u) != 0u))
                throw std::runtime_error("pregate divisions invariant violated (OUT%64==0, IN%128==0): " + e.name);
            uint64_t ng = row_elems / Q4_GROUP;
            uint64_t expect_disk = checked_mul_u64(checked_mul_u64(rows, ng, "Q4 groups"), sizeof(BlockQ4AffineG128), "Q4 disk bytes");
            if (e.nbytes != expect_disk)
                throw std::runtime_error("Q4 tensor nbytes mismatch: " + e.name);
            uint64_t nib_row = row_elems / 2;
            if (nib_row % 16u != 0u) throw std::runtime_error("Q4 nibble row not 16B aligned: " + e.name);
            uint64_t meta_stride = ((ng * 4u) + 15u) & ~15ull;
            uint64_t nib_bytes = checked_mul_u64(rows, nib_row, "Q4 nib bytes");
            uint64_t meta_bytes = checked_mul_u64(rows, meta_stride, "Q4 meta bytes");
            uint64_t dbytes = checked_add_u64(nib_bytes, meta_bytes, "Q4 gpu bytes");
            b = ctx->create_buffer(dbytes, true);
            bool base_tile_ok = (rows % 64u == 0u) && ctx->feat_coopmat &&
                                !env_on("IRIS_NO_Q4_WMMA") && !env_on("IRIS_NO_Q4_TILED");
            std::string lname = e.name;
            for (char& ch : lname) ch = (char)std::tolower((unsigned char)ch);
            bool excluded = lname.find(".experts.") != std::string::npos || lname.find("draft") != std::string::npos ||
                            lname.find("mtp") != std::string::npos;
            bool is_down = str_ends_with(lname, ".mlp.down_proj.weight");
            bool is_o = str_ends_with(lname, ".self_attn.o_proj.weight");
            bool generic = env_on("IRIS_Q4_GENERIC_TILED") && row_elems > 4096ull && 2ull * rows >= row_elems;
            // IRIS_Q4_PREFILL_TILED=1: tile every eligible Q4 projection (all roles incl.
            // q/k/v/gate/up/per-layer) so prefill uses coalesced tiled B loads end to end.
            // Dispatch stays per-T (scalar T=1 decode, wmma16/wmma64/BM128 prefill); bit-exact.
            bool prefill_all = env_on("IRIS_Q4_PREFILL_TILED");
            bool tile_this = base_tile_ok && !excluded && (is_down || is_o || generic || prefill_all);
            load_q4_tensor(fd, e.offset, rows, row_elems, b, tile_this);
            if (tile_this) {
                ++g_tiled_buffers; if (b.coherent) ++g_tiled_coherent;
                if (is_down) ++g_tiled_down; else if (is_o) ++g_tiled_o; else ++g_tiled_generic;
            }
            g_crc = q4_canonical_crc(b, rows, row_elems, g_crc);
            g_q4_tensors += 1; g_q4_bytes += nib_bytes + ng * 4u * rows;
            has_q4 = true;
            total_loaded += dbytes;
        } else if (e.dtype == (uint32_t)DType::Q3_AFFINE_G128) {
            // IRIS_FWHT_Q3 (v2): 52 B packed blocks streamed verbatim to a GPU buffer
            // (no layout conversion needed — matmul_q3.comp consumes the on-disk layout).
            if (!fwht_q3)
                throw std::runtime_error("Q3_AFFINE_G128 tensor requires IRIS_FWHT_Q3=1 (fail-closed): " + e.name);
            {
                std::string lname = e.name;
                for (char& ch : lname) ch = (char)std::tolower((unsigned char)ch);
                if (!str_ends_with(lname, ".mlp.gate_proj.weight") &&
                    !str_ends_with(lname, ".mlp.up_proj.weight"))
                    throw std::runtime_error("Q3_AFFINE_G128 allowed only on mlp.gate_proj/up_proj (FWHT-rotated contract): " + e.name);
            }
            if (e.dims.size() < 2) throw std::runtime_error("Q3 tensor not 2D: " + e.name);
            uint64_t rows = e.dims[0];
            if (rows == 0) throw std::runtime_error("Q3 tensor has zero rows: " + e.name);
            uint64_t row_elems = numel / rows;
            if (row_elems == 0) throw std::runtime_error("Q3 tensor has zero row_elems: " + e.name);
            if (row_elems % Q3_GROUP != 0) throw std::runtime_error("Q3 row not multiple of 128: " + e.name);
            uint64_t dbytes = checked_mul_u64(numel / Q3_GROUP, 52ull, "Q3 bytes");
            if (e.nbytes != dbytes)
                throw std::runtime_error("Q3 tensor nbytes mismatch: " + e.name);
            b = ctx->create_buffer(dbytes, true);
            pread(b.mapped, dbytes, e.offset);
            b.ir_dtype = (uint32_t)DType::Q3_AFFINE_G128;
            g_q3_tensors += 1; g_q3_bytes += dbytes;
            has_q3 = true;
            total_loaded += dbytes;
        } else if (e.dtype == (uint32_t)DType::U16) {
            uint64_t raw = checked_mul_u64(numel, 2ull, "U16 bytes");
            if (e.nbytes != raw)
                throw std::runtime_error("U16 tensor nbytes mismatch: " + e.name);
            uint64_t dbytes = checked_add_u64(raw, 3ull, "U16 pad") & ~3ull;
            b = ctx->create_buffer(dbytes, true);
            std::memset(b.mapped, 0, dbytes);
            pread(b.mapped, raw, e.offset);
            b.ir_dtype = (uint32_t)DType::U16;
            total_loaded += dbytes;
        } else if (e.dtype == (uint32_t)DType::F32) {
            // F32
            uint64_t dbytes = checked_mul_u64(numel, 4ull, "F32 bytes");
            if (e.nbytes != dbytes)
                throw std::runtime_error("F32 tensor nbytes mismatch: " + e.name);
            b = ctx->create_buffer(dbytes, true);
            pread(b.mapped, dbytes, e.offset);
            b.ir_dtype = (uint32_t)DType::F32;
            total_loaded += dbytes;
        } else {
            throw std::runtime_error("unsupported IRIS tensor dtype " + std::to_string(e.dtype) + " for " + e.name);
        }
        auto ins = weights.emplace(e.name, b);
        if (!ins.second)
            throw std::runtime_error("duplicate IRIS tensor name: " + e.name);
        bg.active = false;
        VkBuf& bref = ins.first->second;
        if (sparse_down_gate && e.dtype == (uint32_t)DType::Q4_AFFINE_G128) {
            std::string lname = e.name;
            for (char& ch : lname) ch = (char)std::tolower((unsigned char)ch);
            if (str_ends_with(lname, ".mlp.down_proj.weight") && e.dims.size() >= 2) {
                uint64_t rows = e.dims[0];
                uint64_t row_elems = numel / rows;
                if ((rows % 128u) == 0u && (row_elems % 128u) == 0u) {
                    const std::string dt_name = e.name + ".down_T";
                    if (weights.count(dt_name))
                        throw std::runtime_error("reserved .down_T tensor name collision: " + dt_name);
                    uint64_t dt_n = checked_mul_u64(checked_mul_u64(rows / 128u, row_elems, "down_T nib"), 64ull, "down_T nibB");
                    uint64_t dt_m = checked_mul_u64(checked_mul_u64(rows / 128u, row_elems / 128u, "down_T meta"), 128ull * 4ull, "down_T metaB");
                    uint64_t dt_bytes = checked_add_u64(dt_n, dt_m, "down_T bytes");
                    VkBuf bt = ctx->create_buffer(dt_bytes, true);
                    BufGuard btg{ctx, &bt, true};
                    build_q4_down_T(bref, rows, row_elems, bt);
                    if (!weights.emplace(dt_name, bt).second)
                        throw std::runtime_error("reserved .down_T emplace failed: " + dt_name);
                    btg.active = false;
                    total_loaded += dt_bytes;
                }
            }
        }
    }
    size_t side_count = 0; uint64_t side_bytes = 0; uint32_t side_max_k = 0, side_max_out = 0;
    auto entry_of = [&](const std::string& nm) -> const Entry* {
        for (const auto& e : entries) if (e.name == nm) return &e;
        return nullptr;
    };
    for (auto& kv : weights) {
        const std::string& nm = kv.first;
        if (nm.size() <= 5 || nm.compare(nm.size() - 5, 5, ".out8") != 0) continue;
        std::string base_name = nm.substr(0, nm.size() - 5);
        auto bit = weights.find(base_name);
        if (bit == weights.end()) throw std::runtime_error("side entry without base tensor: " + nm);
        VkBuf& base = bit->second; VkBuf& out8 = kv.second;
        if (base.ir_dtype != (uint32_t)DType::Q4_AFFINE_G128) throw std::runtime_error("side base is not Q4: " + base_name);
        if (base_name.find("embed_tokens") != std::string::npos || base_name.find("lm_head") != std::string::npos ||
            base_name.find(".layers.") == std::string::npos)
            throw std::runtime_error("side entries only allowed on layer Q4 tensors: " + base_name);
        std::string idx_name = base_name + ".outidx";
        auto iit = weights.find(idx_name);
        if (iit == weights.end()) throw std::runtime_error("side entry missing outidx: " + base_name);
        VkBuf& idx = iit->second;
        if (idx.ir_dtype != (uint32_t)DType::U16) throw std::runtime_error("outidx dtype must be U16: " + idx_name);
        const Entry* be = entry_of(base_name); const Entry* oe = entry_of(nm); const Entry* ie = entry_of(idx_name);
        if (!be || !oe || !ie || be->dims.size() < 2 || oe->dims.size() < 2 || ie->dims.size() < 1)
            throw std::runtime_error("side entry malformed dims: " + base_name);
        uint64_t OUT = be->dims[0], IN = be->dims[1];
        uint64_t Kpad = oe->dims[1], K = ie->dims[0];
        if (oe->dims[0] != OUT) throw std::runtime_error("side OUT mismatch: " + base_name);
        if (out8.ir_dtype != (uint32_t)DType::Q8_0)
            throw std::runtime_error("side out8 dtype must be Q8_0: " + base_name);
        if (K == 0 || Kpad < 32u || (Kpad % 32u) != 0u || K > Kpad || Kpad > IN || Kpad > 128u)
            throw std::runtime_error("side K/Kpad invalid: " + base_name);
        if (out8.bytes < checked_mul_u64(OUT, checked_mul_u64(Kpad / 32u, 36ull, "side q8 row"), "side q8 bytes"))
            throw std::runtime_error("side out8 buffer too small: " + base_name);
        if (idx.bytes < checked_mul_u64(K, 2ull, "side idx bytes"))
            throw std::runtime_error("side outidx buffer too small: " + base_name);
        const uint16_t* ip = (const uint16_t*)idx.mapped;
        std::vector<uint8_t> seen((size_t)IN, 0);
        for (uint64_t k = 0; k < K; ++k) {
            uint32_t id = ip[k];
            if (id >= IN) throw std::runtime_error("side index out of range: " + base_name);
            if (seen[id]) throw std::runtime_error("side index duplicate: " + base_name);
            seen[id] = 1;
        }
        base.out8 = &out8; base.outidx = &idx; base.outK = (uint32_t)K; base.outKpad = (uint32_t)Kpad;
        ++side_count; side_bytes += out8.bytes + idx.bytes;
        side_max_k = std::max<uint32_t>(side_max_k, (uint32_t)Kpad);
        side_max_out = std::max<uint32_t>(side_max_out, (uint32_t)OUT);
    }
    this->side_max_k = side_max_k; this->side_max_out = side_max_out;
    no_q4_side = env_on("IRIS_NO_Q4_SIDE");
    if (side_count) std::fprintf(stderr, "q4 side tensors=%zu bytes=%llu maxK=%u maxOut=%u disabled=%d\n",
                                 side_count, (unsigned long long)side_bytes, side_max_k, side_max_out, (int)no_q4_side);
    std::fprintf(stderr, "loaded %zu weight tensors, %.2f GiB GPU-visible\n", weights.size(), total_loaded / (1024.0*1024.0*1024.0));
    std::fprintf(stderr, "q4 layout q4_buffers=%llu tiled=%llu tiled_down=%llu tiled_o=%llu tiled_generic=%llu coherent=%llu crc=%08x tensors=%llu bytes=%llu staging_max_mb=%llu\n",
                 (unsigned long long)g_q4_tensors, (unsigned long long)g_tiled_buffers, (unsigned long long)g_tiled_down, (unsigned long long)g_tiled_o, (unsigned long long)g_tiled_generic, (unsigned long long)g_tiled_coherent,
                 g_crc, (unsigned long long)g_q4_tensors, (unsigned long long)g_q4_bytes,
                 (unsigned long long)(g_max_scratch >> 20));
    if (has_q3)
        std::fprintf(stderr, "q3 layout q3_tensors=%llu q3_bytes=%llu (52 B/128-block, IRIS v2 FWHT-Q3)\n",
                     (unsigned long long)g_q3_tensors, (unsigned long long)g_q3_bytes);

    auto W = [&](const std::string& n) -> VkBuf* {
        auto it = weights.find(n);
        if (it == weights.end()) return nullptr;
        return &it->second;
    };
    const std::string P = "model.language_model.";
    top.embed = W(P + "embed_tokens.weight");
    top.ple_embed = W(P + "embed_tokens_per_layer.weight");
    top.ple_model_proj = W(P + "per_layer_model_projection.weight");
    top.ple_proj_norm = W(P + "per_layer_projection_norm.weight");
    top.norm = W(P + "norm.weight");
    if (!top.embed || !top.ple_embed || !top.ple_model_proj || !top.ple_proj_norm || !top.norm)
        throw std::runtime_error("missing required top-level model weight tensor");
    if (env_on("IRIS_PLE_PROJ_Q8") && top.ple_model_proj->ir_dtype == (uint32_t)DType::F32 &&
        cfg.hidden > 0 && (cfg.hidden % Q8_BLOCK) == 0 && cfg.n_layers > 0 && cfg.ple_dim > 0) {
        const Entry* pe = entry_of(P + "per_layer_model_projection.weight");
        const uint64_t ple_rows = checked_mul_u64((uint64_t)cfg.n_layers, (uint64_t)cfg.ple_dim, "ple_q8 rows");
        const uint64_t expect_f32 = checked_mul_u64(ple_rows, checked_mul_u64((uint64_t)cfg.hidden, 4ull, "ple_q8 f32 row"), "ple_q8 f32 bytes");
        if (pe && pe->dims.size() >= 2 && pe->dims[0] == ple_rows && pe->dims[1] == (uint64_t)cfg.hidden &&
            top.ple_model_proj->bytes >= expect_f32 && top.ple_model_proj->mapped) {
            const uint64_t nb_row = (uint64_t)cfg.hidden / Q8_BLOCK;
            const uint64_t nblocks = checked_mul_u64(ple_rows, nb_row, "ple_q8 blocks");
            const uint64_t q8_bytes = checked_mul_u64(nblocks, 36ull, "ple_q8 bytes");
            std::vector<uint32_t> q8_words((size_t)(nblocks * 9ull));
            std::vector<BlockQ8_0> qrow;
            const float* src = (const float*)top.ple_model_proj->mapped;
            for (uint64_t r = 0; r < ple_rows; ++r) {
                qrow.clear();
                quantize_q8_0_row(src + r * (uint64_t)cfg.hidden, (size_t)cfg.hidden, qrow);
                uint32_t* dst = q8_words.data() + r * nb_row * 9ull;
                for (uint64_t b = 0; b < nb_row; ++b) {
                    dst[b * 9ull + 0] = (uint32_t)qrow[b].d;
                    std::memcpy(dst + b * 9ull + 1, qrow[b].qs, 32);
                }
            }
            VkBuf bq8 = ctx->create_buffer(q8_bytes, true);
            BufGuard bq8g{ctx, &bq8, true};
            ctx->upload(bq8, q8_words.data(), q8_bytes);
            bq8.ir_dtype = (uint32_t)DType::Q8_0;
            const uint64_t old_bytes = top.ple_model_proj->bytes;
            ctx->destroy_buffer(*top.ple_model_proj);
            *top.ple_model_proj = bq8;
            bq8g.active = false;
            std::fprintf(stderr, "  IRIS_PLE_PROJ_Q8=1 active: top.ple_model_proj quantized F32 %.1f MiB -> Q8_0 %.1f MiB\n",
                         old_bytes / (1024.0 * 1024.0), q8_bytes / (1024.0 * 1024.0));
        }
    }
    layers.resize(cfg.n_layers);
    for (int i = 0; i < cfg.n_layers; ++i) {
        std::string L = P + "layers." + std::to_string(i) + ".";
        auto& w = layers[i];
        w.attn_norm = W(L + "input_layernorm.weight");
        w.post_attn_norm = W(L + "post_attention_layernorm.weight");
        w.pre_ff_norm = W(L + "pre_feedforward_layernorm.weight");
        w.post_ff_norm = W(L + "post_feedforward_layernorm.weight");
        w.layer_scalar_buf = W(L + "layer_scalar");
        w.q_proj = W(L + "self_attn.q_proj.weight");
        w.q_norm = W(L + "self_attn.q_norm.weight");
        w.o_proj = W(L + "self_attn.o_proj.weight");
        w.k_proj = W(L + "self_attn.k_proj.weight");
        w.k_norm = W(L + "self_attn.k_norm.weight");
        w.v_proj = W(L + "self_attn.v_proj.weight");
        w.gate = W(L + "mlp.gate_proj.weight");
        w.up = W(L + "mlp.up_proj.weight");
        w.down = W(L + "mlp.down_proj.weight");
        if (sparse_down_gate) w.down_T = W(L + "mlp.down_proj.weight.down_T");
        w.ple_gate = W(L + "per_layer_input_gate.weight");
        w.ple_proj = W(L + "per_layer_projection.weight");
        w.ple_post_norm = W(L + "post_per_layer_input_norm.weight");
        w.D = cfg.layer_types[i] == 1 ? cfg.head_dim_full : cfg.head_dim_sliding;
        // FWHT-Q3 invariant: mlp.gate_proj and mlp.up_proj are rotated+quantized together
        // (their pre-FF activation planes are shared), so a mixed pair is a hard error.
        const bool gq3 = w.gate && w.gate->ir_dtype == (uint32_t)DType::Q3_AFFINE_G128;
        const bool uq3 = w.up && w.up->ir_dtype == (uint32_t)DType::Q3_AFFINE_G128;
        if (gq3 != uq3)
            throw std::runtime_error("mlp gate/up FWHT-Q3 dtype mismatch in layer " + std::to_string(i));
        if (!w.attn_norm || !w.post_attn_norm || !w.pre_ff_norm || !w.post_ff_norm ||
            !w.q_proj || !w.q_norm || !w.o_proj || !w.gate || !w.up || !w.down ||
            !w.ple_gate || !w.ple_proj || !w.ple_post_norm ||
            (i < cfg.first_shared && (!w.k_proj || !w.k_norm || !w.v_proj)))
            throw std::runtime_error("missing required weights for layer " + std::to_string(i));
        if (w.layer_scalar_buf) {
            if (w.layer_scalar_buf->ir_dtype != (uint32_t)DType::F32 || w.layer_scalar_buf->bytes < 4)
                throw std::runtime_error("layer_scalar must be F32 with >=4 bytes in layer " + std::to_string(i));
            float v = 1.0f;
            ctx->download(*w.layer_scalar_buf, &v, 4, 0);
            w.layer_scalar = v;
        }
    }

    // pipelines
    auto loadp = [&](const std::string& name, uint32_t nb, uint32_t req_sg = 0, bool full_sg = false) {
        return ctx->create_pipeline(shader_dir + "/" + name + ".spv", nb, req_sg, full_sg);
    };
    p_matmul_q8 = loadp("matmul_q8", 3);
    p_matmul_q8t = loadp("matmul_q8t", 3);
    p_matmul_q8_tiled = loadp("matmul_q8_tiled", 3);
    try {
        p_matmul_q8_wmma = loadp("matmul_q8_wmma", 3, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q8 wmma pipeline unavailable (%s); using tiled fallback\n", e.what());
        p_matmul_q8_wmma = Pipeline{};
    }
    try {
        p_matmul_q8_wmma16 = loadp("matmul_q8_wmma16", 3, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q8 wmma16 pipeline unavailable (%s)\n", e.what());
        p_matmul_q8_wmma16 = Pipeline{};
    }
    p_matmul_f32 = loadp("matmul_f32", 3);
    p_matmul_f32_tiled = loadp("matmul_f32_tiled", 3);
    if (env_on("IRIS_PLE_WMMA") && !env_on("IRIS_NO_WMMA")) {
        try {
            p_matmul_f32_wmma_f16 = loadp("matmul_f32_wmma_f16", 3, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  f32 wmma f16 pipeline unavailable (%s); using legacy matmul_f32_tiled\n", e.what());
            p_matmul_f32_wmma_f16 = Pipeline{};
        }
    }
    try {
        p_matmul_f32_tbatch = loadp("matmul_f32_tbatch", 3);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  f32 tbatch pipeline unavailable (%s)\n", e.what());
        p_matmul_f32_tbatch = Pipeline{};
    }
    p_rmsnorm = loadp("rmsnorm", 3);
    p_embed = loadp("embed_q8", 3);
    try {
        p_embed_q4 = loadp("embed_q4", 4);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  embed_q4 pipeline unavailable (%s)\n", e.what());
        p_embed_q4 = Pipeline{};
    }
    p_rope = loadp("rope", 1);
    p_rope_rows = loadp("rope_rows", 1);
    p_kv_store_rows = loadp("kv_store_rows", 2);
    p_attn_scores = loadp("attn_scores", 3);
    p_softmax = loadp("softmax", 1);
    p_attn_value = loadp("attn_value", 3);
    try { p_dec_attn_d256 = loadp("decode_attn_d256", 5, 32, true); }
    catch (const std::exception& e) { std::fprintf(stderr, "  decode_attn_d256 unavailable (%s)\n", e.what()); p_dec_attn_d256 = Pipeline{}; }
    try { p_dec_attn_d512 = loadp("decode_attn_d512", 5, 32, true); }
    catch (const std::exception& e) { std::fprintf(stderr, "  decode_attn_d512 unavailable (%s)\n", e.what()); p_dec_attn_d512 = Pipeline{}; }
    try { p_dec_attn_combine = loadp("decode_attn_combine", 3); }
    catch (const std::exception& e) { std::fprintf(stderr, "  decode_attn_combine unavailable (%s)\n", e.what()); p_dec_attn_combine = Pipeline{}; }
    if (batch_verify_attn) {
        try { p_dec_attn_tbatch_d256 = loadp("decode_attn_tbatch_d256", 5, 32, true); }
        catch (const std::exception& e) { std::fprintf(stderr, "  decode_attn_tbatch_d256 unavailable (%s)\n", e.what()); p_dec_attn_tbatch_d256 = Pipeline{}; }
        try { p_dec_attn_tbatch_d512 = loadp("decode_attn_tbatch_d512", 5, 32, true); }
        catch (const std::exception& e) { std::fprintf(stderr, "  decode_attn_tbatch_d512 unavailable (%s)\n", e.what()); p_dec_attn_tbatch_d512 = Pipeline{}; }
        try { p_dec_attn_combine_tbatch = loadp("decode_attn_combine_tbatch", 3); }
        catch (const std::exception& e) { std::fprintf(stderr, "  decode_attn_combine_tbatch unavailable (%s)\n", e.what()); p_dec_attn_combine_tbatch = Pipeline{}; }
        if (batch_verify_attn_v2) {
            if (ctx->props.limits.maxComputeWorkGroupInvocations >= 512u &&
                ctx->props.limits.maxComputeWorkGroupSize[0] >= 512u) {
                try { p_dec_attn_tbatch_d512_v2 = loadp("decode_attn_tbatch_d512_v2", 5, 32, true); }
                catch (const std::exception& e) {
                    std::fprintf(stderr, "  decode_attn_tbatch_d512_v2 unavailable (%s); falling back to v1\n", e.what());
                    ctx->destroy_pipeline(p_dec_attn_tbatch_d512_v2);
                    batch_verify_attn_v2 = false;
                }
            } else {
                std::fprintf(stderr, "  IRIS_BATCH_VERIFY_ATTN_V2=1 disabled (WG size limit < 512)\n");
                batch_verify_attn_v2 = false;
            }
        }
    }
    p_fa2_d256 = loadp("fa2_d256", 5, 32, true);
    p_fa2_d512 = loadp("fa2_d512", 5, 32, true);
    if ((fa2_online || fa2_online_v2 || fa2_online_v3 || fa2_online_v4 || fa2_online_v5) && !ref_attn && !ref_dec_attn) {
        p_fa2_d256_online = loadp("fa2_d256_online", 4, 32, true);
        p_fa2_d512_online = loadp("fa2_d512_online", 4, 32, true);
        if (fa2_online_v2 || fa2_online_v3 || fa2_online_v4 || fa2_online_v5) {
            p_fa2_d256_online_v2 = loadp("fa2_d256_online_v2", 4, 32, true);
            p_fa2_d512_online_v2 = loadp("fa2_d512_online_v2", 4, 32, true);
            if (fa2_online_v3 || fa2_online_v4 || fa2_online_v5) {
                p_fa2_d256_online_v3 = loadp("fa2_d256_online_v3", 4, 32, true);
                p_fa2_d512_online_v3 = loadp("fa2_d512_online_v3", 4, 32, true);
                if (fa2_online_v4) {
                    p_fa2_d256_online_v4 = loadp("fa2_d256_online_v4", 4, 32, true);
                    p_fa2_d512_online_v4 = loadp("fa2_d512_online_v4", 4, 32, true);
                }
                if (fa2_online_v5) {
                    p_fa2_d256_online_v5 = loadp("fa2_d256_online_v5", 4, 32, true);
                    p_fa2_d512_online_v5 = loadp("fa2_d512_online_v5", 4, 32, true);
                }
            }
            bool ok_fa2v2 = selftest_fa2_online_v2(*ctx, p_fa2_d256_online, p_fa2_d512_online,
                                                   p_fa2_d256_online_v2, p_fa2_d512_online_v2);
            std::fprintf(stderr, "  fa2_online_v2 selftest %s (bit-exact vs IRIS_FA2_ONLINE=1)\n",
                         ok_fa2v2 ? "PASS" : "FAIL");
            if (!ok_fa2v2) throw std::runtime_error("fa2_online_v2 selftest failed");
            if (fa2_online_v3) {
                bool ok_fa2v3 = selftest_fa2_online_pair(*ctx, p_fa2_d256_online_v2, p_fa2_d512_online_v2,
                                                         p_fa2_d256_online_v3, p_fa2_d512_online_v3,
                                                         "v3", false);
                std::fprintf(stderr, "  fa2_online_v3 selftest %s (bit-exact vs IRIS_FA2_ONLINE_V2=1)\n",
                             ok_fa2v3 ? "PASS" : "FAIL");
                if (!ok_fa2v3) throw std::runtime_error("fa2_online_v3 selftest failed");
            }
            if (fa2_online_v4) {
                bool ok_fa2v4 = selftest_fa2_online_pair(*ctx, p_fa2_d256_online_v3, p_fa2_d512_online_v3,
                                                         p_fa2_d256_online_v4, p_fa2_d512_online_v4,
                                                         "v4", true);
                std::fprintf(stderr, "  fa2_online_v4 selftest %s (bit-exact vs IRIS_FA2_ONLINE_V3=1)\n",
                             ok_fa2v4 ? "PASS" : "FAIL");
                if (!ok_fa2v4) throw std::runtime_error("fa2_online_v4 selftest failed");
            }
            if (fa2_online_v5) {
                bool ok_fa2v5 = selftest_fa2_online_pair(*ctx, p_fa2_d256_online_v3, p_fa2_d512_online_v3,
                                                         p_fa2_d256_online_v5, p_fa2_d512_online_v5,
                                                         "v5", true, 4u);
                std::fprintf(stderr, "  fa2_online_v5 selftest %s (bit-exact vs IRIS_FA2_ONLINE_V3=1)\n",
                             ok_fa2v5 ? "PASS" : "FAIL");
                if (!ok_fa2v5) throw std::runtime_error("fa2_online_v5 selftest failed");
            }
            // Exclude selftest dispatches from IRIS_PROFILE kernel timings.
            if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
            if (fa2_online_v5) {
                std::fprintf(stderr, "  IRIS_FA2_ONLINE_V5=1 active (Br=64 / 16 tokens/WG, WG=512, 2x KV reuse online FA2)\n");
            } else if (fa2_online_v4) {
                std::fprintf(stderr, "  IRIS_FA2_ONLINE_V4=1 active (fused 4-barrier softmax + K/V register-prefetch online FA2, Br=32)\n");
            } else if (fa2_online_v3) {
                std::fprintf(stderr, "  IRIS_FA2_ONLINE_V3=1 active (Br=32: 2 query tiles/WG, 2x KV DRAM reuse online FA2)\n");
            } else {
                std::fprintf(stderr, "  IRIS_FA2_ONLINE_V2=1 active (Q-register preload + zero-LDS register O rescale online FA2)\n");
            }
            fa2_online = true; // route through the online FA2 path with V2/V3 kernels
        } else {
            std::fprintf(stderr, "  IRIS_FA2_ONLINE=1 active (single-pass online-softmax FA2)\n");
        }
    }
    p_gelu_mul = loadp("gelu_mul", 4);
    p_gelu_mul_ple = loadp("gelu_mul_ple", 4);
    p_gelu_mul_quant_q8 = loadp("gelu_mul_quant_q8", 4, 32, true);
    p_gelu_mul_quant_q4 = loadp("gelu_mul_quant_q4", 6, 32, true);
    p_add_rmsnorm_quant_q8 = loadp("add_rmsnorm_quant_q8", 5, 32, true);
    p_add_rmsnorm_quant_q4 = loadp("add_rmsnorm_quant_q4", 7, 32, true);
    p_add = loadp("add_inplace", 2);
    p_scale = loadp("scale_inplace", 1);
    if (fuse_norm_add) {
        try {
            p_rmsnorm_add = loadp("rmsnorm_add_inplace", 3);
            bool ok_rna = selftest_rmsnorm_add(*ctx, p_rmsnorm, p_add, p_scale, p_rmsnorm_add);
            std::fprintf(stderr, "  rmsnorm_add_inplace selftest %s\n", ok_rna ? "PASS" : "FAIL");
            if (!ok_rna) throw std::runtime_error("rmsnorm_add_inplace selftest failed");
            std::fprintf(stderr, "  IRIS_FUSE_NORM_ADD=1 active (fused post-FF/PLE rmsnorm+add, in-place QKV norm)\n");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  rmsnorm_add_inplace unavailable (%s); disabling fusion\n", e.what());
            p_rmsnorm_add = Pipeline{};
            fuse_norm_add = false;
        }
    }
    p_ple_combine = loadp("ple_combine", 3);
    p_softcap = loadp("softcap", 1);
    if (gpu_spec_sample) {
        try {
            p_spec_row_stats = loadp("spec_row_stats", 3);
            p_spec_reject = loadp("spec_reject_sample", 4);
            std::fprintf(stderr, "  IRIS_GPU_SPEC_SAMPLE=1 pipelines loaded (spec_row_stats, spec_reject_sample)\n");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  IRIS_GPU_SPEC_SAMPLE=1 unavailable (%s); failing closed to CPU path\n", e.what());
            ctx->destroy_pipeline(p_spec_row_stats);
            ctx->destroy_pipeline(p_spec_reject);
            gpu_spec_sample = false;
            gpu_spec_fast_stats = false;
        }
        if (gpu_spec_sample && gpu_spec_fast_stats) {
            if (ctx->props.limits.maxComputeSharedMemorySize >= 32768u) {
                try {
                    p_spec_row_stats_v2 = loadp("spec_row_stats_v2", 3);
                    p_spec_row_stats_v2_finalize = loadp("spec_row_stats_v2_finalize", 1);
                    std::fprintf(stderr, "  IRIS_GPU_SPEC_FAST_STATS=1 pipelines loaded (spec_row_stats_v2 + finalize)\n");
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "  IRIS_GPU_SPEC_FAST_STATS=1 unavailable (%s); failing closed to v1 spec_row_stats\n", e.what());
                    ctx->destroy_pipeline(p_spec_row_stats_v2);
                    ctx->destroy_pipeline(p_spec_row_stats_v2_finalize);
                    gpu_spec_fast_stats = false;
                }
            } else {
                std::fprintf(stderr, "  IRIS_GPU_SPEC_FAST_STATS=1 disabled (maxComputeSharedMemorySize < 32768)\n");
                gpu_spec_fast_stats = false;
            }
        }
    }
    p_gather_cols = loadp("gather_cols", 3);
    try {
        p_argmax = loadp("argmax_rows", 3);
        argmax_margin_ok = selftest_argmax_rows(*ctx, p_argmax);
        if (!argmax_margin_ok) {
            std::fprintf(stderr, "  argmax_rows selftest failed; disabling GPU argmax\n");
            ctx->destroy_pipeline(p_argmax);
        }
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  argmax_rows pipeline unavailable (%s); fast-cycle falls back to host argmax\n", e.what());
        p_argmax = Pipeline{};
        argmax_margin_ok = false;
    }
    try { p_q4_side_apply = loadp("q4_side_apply", 5); }
    catch (const std::exception& e) { std::fprintf(stderr, "  q4_side_apply pipeline unavailable (%s); using 4-dispatch fallback\n", e.what()); p_q4_side_apply = Pipeline{}; }
    p_quant_q8 = loadp("quantize_q8", 2);
    p_f32_to_f16 = loadp("f32_to_f16", 2);
    try {
        p_draft_attn = loadp("draft_attn_d128", 6, 32, true);
        p_silu_mul_quant_q8 = loadp("silu_mul_quant_q8", 3, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  draft pipelines unavailable (%s)\n", e.what());
        p_draft_attn = Pipeline{};
        p_silu_mul_quant_q8 = Pipeline{};
    }
    if (draft_q4) {
        try {
            p_silu_mul_quant_q4 = loadp("silu_mul_quant_q4", 4, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  silu_mul_quant_q4 pipeline unavailable (%s)\n", e.what());
            ctx->destroy_pipeline(p_silu_mul_quant_q4);
        }
    }
    if (batch_verify_attn) {
        try { p_draft_attn_d128_v2 = loadp("draft_attn_d128_v2", 6, 32, true); }
        catch (const std::exception& e) { std::fprintf(stderr, "  draft_attn_d128_v2 unavailable (%s)\n", e.what()); p_draft_attn_d128_v2 = Pipeline{}; }
    }
    try {
        p_quant_q4_act = loadp("quantize_q4_act", 3, 32, true);
        p_matmul_q4 = loadp("matmul_q4", 5, 32, true);
        // IRIS_SPARSE_UP_GATE: bindings = W, WM, XD, XM, Y, b_gate, skip stats.
        if (sparse_up_gate)
            p_matmul_q4_sparse_up = loadp("matmul_q4_sparse_up", 7, 32, true);
        // IRIS_MLP_GATE_UP_FUSED: bindings = WG, WGmeta, WU, WUmeta, XD, XM, Y, b_gate, skip stats.
        if (gate_up_fused)
            p_matmul_q4_gate_up_sparse = loadp("matmul_q4_gate_up_sparse", 9, 32, true);
        if (sparse_down_gate) {
            p_gelu_mul_compact = loadp("gelu_mul_compact", 5, 32, true);
            p_matmul_q4_sparse_down = loadp("matmul_q4_sparse_down", 6, 32, true);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q4 pipelines unavailable (%s)\n", e.what());
        p_quant_q4_act = Pipeline{};
        p_matmul_q4 = Pipeline{};
        p_matmul_q4_sparse_up = Pipeline{};
        p_matmul_q4_gate_up_sparse = Pipeline{};
        p_gelu_mul_compact = Pipeline{};
        p_matmul_q4_sparse_down = Pipeline{};
    }
    // ---- IRIS_FWHT_Q3 pipelines + fail-closed selftests (default OFF) ----
    if (fwht_q3) {
        try { p_fwht_rt = loadp("fwht_rt", 2, 32, true); }
        catch (const std::exception& e) { std::fprintf(stderr, "  fwht_rt pipeline unavailable (%s)\n", e.what()); p_fwht_rt = Pipeline{}; }
        try { p_fwht_quant_q4_act = loadp("fwht_quantize_q4_act", 3, 32, true); }
        catch (const std::exception& e) { std::fprintf(stderr, "  fwht_quantize_q4_act pipeline unavailable (%s)\n", e.what()); p_fwht_quant_q4_act = Pipeline{}; }
        try { p_matmul_q3 = loadp("matmul_q3", 4, 32, true); }
        catch (const std::exception& e) { std::fprintf(stderr, "  matmul_q3 pipeline unavailable (%s)\n", e.what()); p_matmul_q3 = Pipeline{}; }
        if (p_fwht_rt.pipe == VK_NULL_HANDLE || p_fwht_quant_q4_act.pipe == VK_NULL_HANDLE || p_matmul_q3.pipe == VK_NULL_HANDLE)
            throw std::runtime_error("IRIS_FWHT_Q3=1 but FWHT/Q3 pipelines unavailable (fail-closed)");
        bool fwht_ok = selftest_fwht(*ctx, p_fwht_rt);
        std::fprintf(stderr, "  fwht round-trip selftest (GPU butterfly vs CPU reference, dyadic exact): %s\n",
                     fwht_ok ? "PASS" : "FAIL");
        if (!fwht_ok) throw std::runtime_error("IRIS_FWHT_Q3 fwht round-trip selftest failed (fail-closed)");
        bool q3_ok = selftest_q3(*ctx, p_fwht_quant_q4_act, p_matmul_q3);
        std::fprintf(stderr, "  matmul_q3 selftest (fwht_quantize_q4_act planes + decode GEMV, bit-exact): %s\n",
                     q3_ok ? "PASS" : "FAIL");
        if (!q3_ok) throw std::runtime_error("IRIS_FWHT_Q3 matmul_q3 selftest failed (fail-closed)");
    } else {
        std::fprintf(stderr, "  IRIS_FWHT_Q3 off (default): legacy gate/up path, no Q3 pipelines loaded\n");
    }
    if (p_quant_q4_act.pipe != VK_NULL_HANDLE) {
        try {
            p_rmsnorm_quant_q4 = loadp("rmsnorm_quant_q4", 5, 32, true);
            bool ok_rqq = selftest_rmsnorm_quant_q4(*ctx, p_rmsnorm, p_rmsnorm_quant_q4, p_quant_q4_act);
            std::fprintf(stderr, "  rmsnorm_quant_q4 selftest %s (bit-exact vs rmsnorm -> quantize_q4_act)\n",
                         ok_rqq ? "PASS" : "FAIL");
            if (!ok_rqq) throw std::runtime_error("rmsnorm_quant_q4 selftest failed");
            if (fuse_preattn_quant)
                std::fprintf(stderr, "  IRIS_FUSE_PREATTN_QUANT=1 active (fused pre-attn rmsnorm+Q4 quantize, write_yn skip)\n");
            if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
        } catch (const std::exception& e) {
            if (fuse_preattn_quant)
                std::fprintf(stderr, "  rmsnorm_quant_q4 unavailable (%s); disabling IRIS_FUSE_PREATTN_QUANT\n", e.what());
            p_rmsnorm_quant_q4 = Pipeline{};
            fuse_preattn_quant = false;
        }
    } else if (fuse_preattn_quant) {
        std::fprintf(stderr, "  quantize_q4_act unavailable; disabling IRIS_FUSE_PREATTN_QUANT\n");
        fuse_preattn_quant = false;
    }
    if (fuse_interlayer) {
        if (p_quant_q4_act.pipe != VK_NULL_HANDLE) {
            try {
                p_add_scale_rmsnorm_quant_q4 = loadp("add_scale_rmsnorm_quant_q4", 7, 32, true);
                bool ok_asrq = selftest_add_scale_rmsnorm_quant_q4(*ctx, p_rmsnorm, p_add, p_scale,
                                                                   p_quant_q4_act, p_add_scale_rmsnorm_quant_q4);
                std::fprintf(stderr, "  add_scale_rmsnorm_quant_q4 selftest %s (bit-exact vs rmsnorm -> add -> scale -> rmsnorm -> quantize_q4_act)\n",
                             ok_asrq ? "PASS" : "FAIL");
                if (!ok_asrq) throw std::runtime_error("add_scale_rmsnorm_quant_q4 selftest failed");
                if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
                std::fprintf(stderr, "  IRIS_FUSE_INTERLAYER=1 active (ple_post_norm+scale+next-layer pre-attn norm/Q4 quantize fused)\n");
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  add_scale_rmsnorm_quant_q4 unavailable (%s); disabling IRIS_FUSE_INTERLAYER\n", e.what());
                p_add_scale_rmsnorm_quant_q4 = Pipeline{};
                fuse_interlayer = false;
            }
        } else {
            std::fprintf(stderr, "  quantize_q4_act unavailable; disabling IRIS_FUSE_INTERLAYER\n");
            fuse_interlayer = false;
        }
    }
    if (fuse_qkv_norm_rope) {
        try {
            p_qkv_norm_rope_kv16 = loadp("qkv_norm_rope_kv16", 3);
            bool ok_qnr = selftest_qkv_norm_rope_kv16(*ctx, p_rmsnorm, p_rope, p_f32_to_f16, p_qkv_norm_rope_kv16);
            std::fprintf(stderr, "  qkv_norm_rope_kv16 selftest %s (bit-exact vs rmsnorm -> rope -> f32_to_f16)\n",
                         ok_qnr ? "PASS" : "FAIL");
            if (!ok_qnr) throw std::runtime_error("qkv_norm_rope_kv16 selftest failed");
            qkv_norm_rope_ok = true;
            if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
            std::fprintf(stderr, "  IRIS_FUSE_QKV_NORM_ROPE=1 active (fused QKV rmsnorm+rope+KV f16 store)\n");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  qkv_norm_rope_kv16 unavailable (%s); disabling IRIS_FUSE_QKV_NORM_ROPE\n", e.what());
            p_qkv_norm_rope_kv16 = Pipeline{};
            fuse_qkv_norm_rope = false;
            qkv_norm_rope_ok = false;
        }
    }
    if (fuzzy_prefix_enabled) {
        try {
            p_kv_rope_shift_f16 = loadp("kv_rope_shift_f16", 2);
            kv_rope_shift_ok = selftest_kv_rope_shift(*ctx, p_kv_rope_shift_f16);
            if (!kv_rope_shift_ok) throw std::runtime_error("kv_rope_shift_f16 selftest failed");
            if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
            std::fprintf(stderr, "  IRIS_SERVE_FUZZY_PREFIX=1 active (controlled-approx differential KV reuse: halo=%d tail=%d min_saved=%d rope_shift=ON)\n",
                         fuzzy_prefix_halo, fuzzy_prefix_tail, fuzzy_prefix_min_saved);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  kv_rope_shift_f16 unavailable (%s); disabling IRIS_SERVE_FUZZY_PREFIX\n", e.what());
            ctx->destroy_pipeline(p_kv_rope_shift_f16);
            kv_rope_shift_ok = false;
            fuzzy_prefix_enabled = false;
        }
    }
    if (fuse_postff_ple) {
        if (p_quant_q4_act.pipe != VK_NULL_HANDLE) {
            try {
                p_rmsnorm_add_quant_q4 = loadp("rmsnorm_add_quant_q4", 5, 32, true);
                bool ok_raq = selftest_rmsnorm_add_quant_q4(*ctx, p_rmsnorm, p_add, p_quant_q4_act, p_rmsnorm_add_quant_q4);
                std::fprintf(stderr, "  rmsnorm_add_quant_q4 selftest %s (bit-exact vs rmsnorm -> add -> quantize_q4_act)\n",
                             ok_raq ? "PASS" : "FAIL");
                if (!ok_raq) throw std::runtime_error("rmsnorm_add_quant_q4 selftest failed");
                rmsnorm_add_quant_q4_ok = true;
                if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
                std::fprintf(stderr, "  IRIS_FUSE_POSTFF_PLE=1 active (fused post_ff rmsnorm+add+Q4 quantize for ple_gate)\n");
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  rmsnorm_add_quant_q4 unavailable (%s); disabling IRIS_FUSE_POSTFF_PLE\n", e.what());
                p_rmsnorm_add_quant_q4 = Pipeline{};
                fuse_postff_ple = false;
                rmsnorm_add_quant_q4_ok = false;
            }
        } else {
            std::fprintf(stderr, "  quantize_q4_act unavailable; disabling IRIS_FUSE_POSTFF_PLE\n");
            fuse_postff_ple = false;
        }
    }
    try {
        p_matmul_q4_wmma = loadp("matmul_q4_wmma", 5, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q4 wmma pipeline unavailable (%s); using scalar q4 fallback\n", e.what());
        p_matmul_q4_wmma = Pipeline{};
    }
    if (env_on("IRIS_USE_Q4_WMMA_BK32")) {
        try {
            p_matmul_q4_wmma_bk32 = loadp("matmul_q4_wmma_bk32", 5, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  q4 wmma bk32 pipeline unavailable (%s); using BM128 fallback\n", e.what());
            p_matmul_q4_wmma_bk32 = Pipeline{};
        }
    }
    if (q4_lds_ring || q8_wmma_fast_scale || q8_verify_fast || fuse_gate_up_l2_quant || fuse_verify_gate_up || batch_verify_attn || batch_verify_attn_v2 || draft_q4) {
        try {
            f16_unpack_hw_ok = selftest_f16_unpack(*ctx, shader_dir + "/f16_unpack_check.spv");
            if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  unpackHalf2x16 selftest unavailable (%s); disabling hardware-unpack kernels\n", e.what());
            f16_unpack_hw_ok = false;
        }
        if (!f16_unpack_hw_ok) {
            q4_lds_ring = false;
            q8_wmma_fast_scale = false;
            q8_verify_fast = false;
            fuse_gate_up_l2_quant = false;
            fuse_verify_gate_up = false;
            batch_verify_attn_v2 = false;
        }
    }
    if (q8_verify_fast && f16_unpack_hw_ok) {
        try {
            p_matmul_q8_wmma16_pf = loadp("matmul_q8_wmma16_pf", 3, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  matmul_q8_wmma16_pf pipeline unavailable (%s); falling back to matmul_q8_wmma16\n", e.what());
            ctx->destroy_pipeline(p_matmul_q8_wmma16_pf);
        }
        try {
            p_rmsnorm_quant_q8 = loadp("rmsnorm_quant_q8", 3, 32, true);
            rmsnorm_quant_q8_ok = selftest_rmsnorm_quant_q8(*ctx, p_rmsnorm, p_quant_q8, p_rmsnorm_quant_q8);
            if (!rmsnorm_quant_q8_ok) ctx->destroy_pipeline(p_rmsnorm_quant_q8);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  rmsnorm_quant_q8 pipeline unavailable (%s); disabling Q8 pre-attn fusion\n", e.what());
            ctx->destroy_pipeline(p_rmsnorm_quant_q8);
            rmsnorm_quant_q8_ok = false;
        }
        try {
            p_add_scale_rmsnorm_quant_q8 = loadp("add_scale_rmsnorm_quant_q8", 5, 32, true);
            add_scale_rmsnorm_quant_q8_ok = selftest_add_scale_rmsnorm_quant_q8(*ctx, p_rmsnorm, p_add, p_scale,
                                                                               p_quant_q8, p_add_scale_rmsnorm_quant_q8);
            if (!add_scale_rmsnorm_quant_q8_ok) ctx->destroy_pipeline(p_add_scale_rmsnorm_quant_q8);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  add_scale_rmsnorm_quant_q8 pipeline unavailable (%s); disabling Q8 interlayer fusion\n", e.what());
            ctx->destroy_pipeline(p_add_scale_rmsnorm_quant_q8);
            add_scale_rmsnorm_quant_q8_ok = false;
        }
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
    }
    if (q8_wmma_fast_scale && f16_unpack_hw_ok) {
        try {
            p_matmul_q8_wmma_fast_scale = loadp("matmul_q8_wmma_fast_scale", 3, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  q8 wmma fast_scale pipeline unavailable (%s); using base matmul_q8_wmma\n", e.what());
            ctx->destroy_pipeline(p_matmul_q8_wmma_fast_scale);
        }
    }
    if (env_on("IRIS_USE_Q4_WMMA_BK64")) {
        try {
            p_matmul_q4_wmma_bk64 = loadp("matmul_q4_wmma_bk64", 5, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  q4 wmma bk64 pipeline unavailable (%s); using BK32/BM128 fallback\n", e.what());
            p_matmul_q4_wmma_bk64 = Pipeline{};
        }
        if (q4_lds_ring) {
            try {
                p_matmul_q4_wmma_bk64_ring = loadp("matmul_q4_wmma_bk64_ring", 5, 32, true);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  q4 wmma bk64_ring pipeline unavailable (%s); using bk64 fallback\n", e.what());
                ctx->destroy_pipeline(p_matmul_q4_wmma_bk64_ring);
            }
        }
    }
    if (env_on("IRIS_FUSE_GATE_UP_GELU")) {
        try {
            p_matmul_q4_wmma_gate_up_gelu = loadp("matmul_q4_wmma_gate_up_gelu", 8, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  q4 wmma gate_up_gelu pipeline unavailable (%s); fusion disabled\n", e.what());
            p_matmul_q4_wmma_gate_up_gelu = Pipeline{};
        }
        if (q4_lds_ring) {
            try {
                p_matmul_q4_wmma_gate_up_gelu_ring = loadp("matmul_q4_wmma_gate_up_gelu_ring", 8, 32, true);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  q4 wmma gate_up_gelu_ring pipeline unavailable (%s); using base gate_up_gelu\n", e.what());
                ctx->destroy_pipeline(p_matmul_q4_wmma_gate_up_gelu_ring);
            }
        }
        if (fuse_gate_up_l2_quant && f16_unpack_hw_ok) {
            try {
                p_matmul_q4_wmma_gate_up_gelu_l2q = loadp("matmul_q4_wmma_gate_up_gelu_l2q", 11, 32, true);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  q4 wmma gate_up_gelu_l2q pipeline unavailable (%s); using base/ring gate_up_gelu\n", e.what());
                ctx->destroy_pipeline(p_matmul_q4_wmma_gate_up_gelu_l2q);
            }
        }
    }
    try {
        p_matmul_q4_wmma64 = loadp("matmul_q4_wmma64", 5, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q4 wmma64 pipeline unavailable (%s); using BM128 fallback\n", e.what());
        p_matmul_q4_wmma64 = Pipeline{};
    }
    if (env_on("IRIS_USE_Q4_PREFILL_BN128")) {
        try {
            p_matmul_q4_wmma64_bn128 = loadp("matmul_q4_wmma64_bn128", 5, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  q4 wmma64 bn128 pipeline unavailable (%s); using BM64/BM128 fallback\n", e.what());
            p_matmul_q4_wmma64_bn128 = Pipeline{};
        }
    }
    try {
        p_matmul_q4_wmma16 = loadp("matmul_q4_wmma16", 5, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q4 wmma16 pipeline unavailable (%s)\n", e.what());
        p_matmul_q4_wmma16 = Pipeline{};
    }
    try {
        p_matmul_q4_wmma16_bn128 = loadp("matmul_q4_wmma16_bn128", 5, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q4 wmma16 bn128 pipeline unavailable (%s)\n", e.what());
        p_matmul_q4_wmma16_bn128 = Pipeline{};
    }
    if ((fuse_verify_gate_up || draft_q4) && f16_unpack_hw_ok) {
        try {
            p_matmul_q4_wmma16_pf_bn32 = loadp("matmul_q4_wmma16_pf_bn32", 5, 32, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  q4 wmma16 pf bn32 pipeline unavailable (%s)\n", e.what());
            ctx->destroy_pipeline(p_matmul_q4_wmma16_pf_bn32);
        }
        if (fuse_verify_gate_up) {
            try {
                p_matmul_q4_wmma16_gate_up_gelu_l2q = loadp("matmul_q4_wmma16_gate_up_gelu_l2q", 11, 32, true);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  q4 wmma16 gate_up_gelu_l2q pipeline unavailable (%s)\n", e.what());
                ctx->destroy_pipeline(p_matmul_q4_wmma16_gate_up_gelu_l2q);
            }
        }
    }
    try {
        p_matmul_q4_wmma16_pf = loadp("matmul_q4_wmma16_pf", 5, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q4 wmma16 pf pipeline unavailable (%s)\n", e.what());
        p_matmul_q4_wmma16_pf = Pipeline{};
    }
    try {
        p_matmul_q4_tbatch = loadp("matmul_q4_tbatch", 5, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q4 tbatch pipeline unavailable (%s)\n", e.what());
        p_matmul_q4_tbatch = Pipeline{};
    }
    try {
        p_matmul_q8_tbatch = loadp("matmul_q8_tbatch", 3, 32, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  q8 tbatch pipeline unavailable (%s)\n", e.what());
        p_matmul_q8_tbatch = Pipeline{};
    }

    wmma_ok = (p_matmul_q8_wmma.pipe != VK_NULL_HANDLE) && selftest_q8_wmma(*ctx, p_matmul_q8_wmma);
    if (q8_wmma_fast_scale && f16_unpack_hw_ok && p_matmul_q8_wmma_fast_scale.pipe != VK_NULL_HANDLE) {
        q8_wmma_fast_scale_ok = selftest_q8_wmma(*ctx, p_matmul_q8_wmma_fast_scale);
        std::fprintf(stderr, "  q8 wmma fast_scale selftest %s; dispatch %s\n",
                     q8_wmma_fast_scale_ok ? "PASS" : "FAIL",
                     q8_wmma_fast_scale_ok ? "enabled" : "disabled");
        if (!q8_wmma_fast_scale_ok) ctx->destroy_pipeline(p_matmul_q8_wmma_fast_scale);
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
    }
    if (p_matmul_q8_wmma16.pipe != VK_NULL_HANDLE)
        q8_wmma16_ok = selftest_q8_wmma(*ctx, p_matmul_q8_wmma16, true);
    if (q8_verify_fast && f16_unpack_hw_ok && p_matmul_q8_wmma16_pf.pipe != VK_NULL_HANDLE) {
        q8_wmma16_pf_ok = wmma_ok && selftest_q8_wmma(*ctx, p_matmul_q8_wmma16_pf, true);
        std::fprintf(stderr, "  q8 wmma16_pf selftest %s; IRIS_Q8_VERIFY_FAST=%s (wmma16_pf=%d rms_q8=%d interlayer_q8=%d)\n",
                     q8_wmma16_pf_ok ? "PASS" : "FAIL",
                     q8_wmma16_pf_ok ? "active" : "DISABLED (fail-closed)",
                     (int)q8_wmma16_pf_ok, (int)rmsnorm_quant_q8_ok, (int)add_scale_rmsnorm_quant_q8_ok);
        if (!q8_wmma16_pf_ok) {
            ctx->destroy_pipeline(p_matmul_q8_wmma16_pf);
            ctx->destroy_pipeline(p_rmsnorm_quant_q8);
            ctx->destroy_pipeline(p_add_scale_rmsnorm_quant_q8);
            rmsnorm_quant_q8_ok = false;
            add_scale_rmsnorm_quant_q8_ok = false;
            q8_verify_fast = false;
            const char* vfe = std::getenv("IRIS_VERIFY_FUSE");
            if (!(vfe && vfe[0] != '\0')) verify_fuse = false;
        }
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
    }
    if (has_q4) {
        if (p_quant_q4_act.pipe == VK_NULL_HANDLE || p_matmul_q4.pipe == VK_NULL_HANDLE)
            throw std::runtime_error("Q4 pipelines unavailable (cannot run Q4 model)");
        bool no_q4_tb = false;
        if (const char* e = std::getenv("IRIS_NO_Q4_TBATCH")) {
            if (e[0] != '\0' && e[0] != '0') no_q4_tb = true;
        }
        Pipeline* ptb = nullptr;
        if (p_matmul_q4_tbatch.pipe != VK_NULL_HANDLE && !no_q4_tb) {
            ptb = &p_matmul_q4_tbatch;
        } else if (no_q4_tb) {
            std::fprintf(stderr, "  q4 tbatch disabled by IRIS_NO_Q4_TBATCH\n");
        }
        q4_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4, false, ptb);
        if (!q4_ok) throw std::runtime_error("Q4 decode self-test failed");
        q4_tbatch_ok = (ptb != nullptr) && (p_matmul_q4_tbatch.pipe != VK_NULL_HANDLE);
        bool use_q4_tb = false;
        if (const char* e = std::getenv("IRIS_USE_Q4_TBATCH")) {
            if (e[0] == '1') use_q4_tb = true;
        }
        if (q4_tbatch_ok && use_q4_tb) {
            std::fprintf(stderr, "  q4 tbatch dispatch enabled by IRIS_USE_Q4_TBATCH\n");
        } else {
            q4_tbatch_ok = false;
            std::fprintf(stderr, "  q4 tbatch selftest-only (set IRIS_USE_Q4_TBATCH=1 to dispatch)\n");
        }
        bool no_q4_wmma = false;
        if (const char* e = std::getenv("IRIS_NO_Q4_WMMA")) {
            if (e[0] != '\0' && e[0] != '0') no_q4_wmma = true;
        }
        if (p_matmul_q4_wmma.pipe != VK_NULL_HANDLE && !no_q4_wmma) {
            q4_wmma_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma, true);
            if (!q4_wmma_ok) std::fprintf(stderr, "  q4 wmma self-test failed; using scalar q4 fallback\n");
        }
        bool no_q4_bm64 = false;
        if (const char* e = std::getenv("IRIS_NO_Q4_BM64")) if (e[0] != '\0' && e[0] != '0') no_q4_bm64 = true;
        if (p_matmul_q4_wmma64.pipe != VK_NULL_HANDLE && !no_q4_wmma && !no_q4_bm64) {
            bool ok64 = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma64, false, nullptr, false, false, false, true);
            q4_wmma64_ok = ok64;
            std::fprintf(stderr, "  q4 wmma64 selftest %s\n", ok64 ? "PASS" : "FAIL");
        } else if (no_q4_bm64) {
            std::fprintf(stderr, "  q4 wmma64 disabled by IRIS_NO_Q4_BM64\n");
        }
        if (env_on("IRIS_USE_Q4_PREFILL_BN128")) {
            if (p_matmul_q4_wmma64_bn128.pipe != VK_NULL_HANDLE && !no_q4_wmma && !no_q4_bm64) {
                bool okbnr = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma64_bn128, false, nullptr, false, true, false, true);
                bool okbnt = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma64_bn128, false, nullptr, false, true, true, true);
                q4_wmma64_bn128_ok = okbnr && okbnt;
                std::fprintf(stderr, "  q4 wmma64 bn128 selftest %s (rowmajor %s / tiled %s); dispatch %s\n",
                             q4_wmma64_bn128_ok ? "PASS" : "FAIL", okbnr ? "PASS" : "FAIL", okbnt ? "PASS" : "FAIL",
                             q4_wmma64_bn128_ok ? "enabled" : "disabled");
            } else if (no_q4_wmma || no_q4_bm64) {
                std::fprintf(stderr, "  q4 wmma64 bn128 disabled by IRIS_NO_Q4_WMMA/IRIS_NO_Q4_BM64\n");
            }
        }
        if (p_matmul_q4_wmma16.pipe != VK_NULL_HANDLE && !no_q4_wmma) {
            q4_wmma16_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16, false, nullptr, true);
            if (!q4_wmma16_ok) std::fprintf(stderr, "  q4 wmma16 self-test failed; disabled\n");
        }
        if (p_matmul_q4_wmma16_pf.pipe != VK_NULL_HANDLE && !no_q4_wmma) {
            bool okpf = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_pf, false, nullptr, true, false);
            bool use_pf = false;
            if (const char* e = std::getenv("IRIS_USE_WMMA16_PREFETCH")) if (e[0] == '1') use_pf = true;
            if (okpf && use_pf) { q4_wmma16_pf_ok = true; std::fprintf(stderr, "  q4 wmma16 prefetch selftest PASS; dispatch enabled\n"); }
            else std::fprintf(stderr, "  q4 wmma16 prefetch selftest %s; dispatch %s\n", okpf ? "PASS" : "FAIL", okpf ? "disabled (set IRIS_USE_WMMA16_PREFETCH=1)" : "disabled");
        }
        if (p_matmul_q4_wmma16_bn128.pipe != VK_NULL_HANDLE && !no_q4_wmma) {
            bool ok16 = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_bn128, false, nullptr, true, true);
            bool use_bn = false;
            if (const char* e = std::getenv("IRIS_USE_WMMA16_BN128")) if (e[0] == '1') use_bn = true;
            if (ok16 && use_bn) {
                q4_wmma16_bn128_ok = true;
                std::fprintf(stderr, "  q4 wmma16 bn128 selftest PASS; dispatch enabled\n");
            } else {
                q4_wmma16_bn128_ok = false;
                std::fprintf(stderr, "  q4 wmma16 bn128 selftest %s; dispatch %s\n",
                             ok16 ? "PASS" : "FAIL", ok16 ? "disabled (set IRIS_USE_WMMA16_BN128=1)" : "disabled");
            }
        }
        if (no_q4_wmma) {
            q4_wmma_ok = false;
            std::fprintf(stderr, "  q4 wmma disabled by IRIS_NO_Q4_WMMA\n");
        }
        if (env_on("IRIS_USE_Q4_WMMA_BK32")) {
            if (p_matmul_q4_wmma_bk32.pipe != VK_NULL_HANDLE && !no_q4_wmma) {
                Pipeline* ref = (p_matmul_q4_wmma.pipe != VK_NULL_HANDLE) ? &p_matmul_q4_wmma : nullptr;
                bool okbkr = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk32, true, nullptr, false, false, false, false, true, ref);
                bool okbkt = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk32, true, nullptr, false, false, true, false, true, ref);
                q4_wmma_bk32_ok = okbkr && okbkt;
                std::fprintf(stderr, "  q4 wmma bk32 selftest %s (rowmajor %s / tiled %s); dispatch %s\n",
                             q4_wmma_bk32_ok ? "PASS" : "FAIL", okbkr ? "PASS" : "FAIL", okbkt ? "PASS" : "FAIL",
                             q4_wmma_bk32_ok ? "enabled" : "disabled");
            } else if (no_q4_wmma) {
                std::fprintf(stderr, "  q4 wmma bk32 disabled by IRIS_NO_Q4_WMMA\n");
            } else {
                std::fprintf(stderr, "  q4 wmma bk32 pipeline unavailable; disabled\n");
            }
        }
        if (env_on("IRIS_USE_Q4_WMMA_BK64")) {
            if (p_matmul_q4_wmma_bk64.pipe != VK_NULL_HANDLE && !no_q4_wmma) {
                Pipeline* ref = (p_matmul_q4_wmma.pipe != VK_NULL_HANDLE) ? &p_matmul_q4_wmma : nullptr;
                bool okb64r = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk64, true, nullptr, false, false, false, false, true, ref, true);
                bool okb64t = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk64, true, nullptr, false, false, true, false, true, ref, true);
                q4_wmma_bk64_ok = okb64r && okb64t;
                std::fprintf(stderr, "  q4 wmma bk64 selftest %s (rowmajor %s / tiled %s); dispatch %s\n",
                             q4_wmma_bk64_ok ? "PASS" : "FAIL", okb64r ? "PASS" : "FAIL", okb64t ? "PASS" : "FAIL",
                             q4_wmma_bk64_ok ? "enabled" : "disabled");
                if (q4_lds_ring && f16_unpack_hw_ok && p_matmul_q4_wmma_bk64_ring.pipe != VK_NULL_HANDLE) {
                    bool okrr = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk64_ring, true, nullptr, false, false, false, false, true, ref, true);
                    bool okrt = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk64_ring, true, nullptr, false, false, true, false, true, ref, true);
                    q4_wmma_bk64_ring_ok = okrr && okrt;
                    std::fprintf(stderr, "  q4 wmma bk64_ring selftest %s (rowmajor %s / tiled %s); dispatch %s\n",
                                 q4_wmma_bk64_ring_ok ? "PASS" : "FAIL", okrr ? "PASS" : "FAIL", okrt ? "PASS" : "FAIL",
                                 q4_wmma_bk64_ring_ok ? "enabled" : "disabled");
                    if (!q4_wmma_bk64_ring_ok) ctx->destroy_pipeline(p_matmul_q4_wmma_bk64_ring);
                }
            } else if (no_q4_wmma) {
                std::fprintf(stderr, "  q4 wmma bk64 disabled by IRIS_NO_Q4_WMMA\n");
            } else {
                std::fprintf(stderr, "  q4 wmma bk64 pipeline unavailable; disabled\n");
            }
        }
        if (env_on("IRIS_NO_FUSE_ATTN_MLP")) std::fprintf(stderr, "  IRIS_NO_FUSE_ATTN_MLP=1 active (fused attn/MLP norm disabled)\n");
        if (p_embed_q4.pipe == VK_NULL_HANDLE) throw std::runtime_error("embed_q4 pipeline unavailable (needed for Q4 tied embed)");
        if (!selftest_q4_embed(*ctx, p_embed_q4)) throw std::runtime_error("Q4 embed self-test failed");
        bool tiled_present = (g_tiled_buffers > 0);
        if (tiled_present && !no_q4_wmma) {
            q4_scalar_tiled_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4, false, nullptr, false, false, true);
            if (p_matmul_q4_wmma.pipe != VK_NULL_HANDLE)
                q4_wmma_tiled_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma, true, nullptr, false, false, true);
            if (p_matmul_q4_wmma16.pipe != VK_NULL_HANDLE)
                q4_wmma16_tiled_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16, false, nullptr, true, false, true);
            if (p_matmul_q4_wmma16_pf.pipe != VK_NULL_HANDLE)
                q4_wmma16_pf_tiled_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_pf, false, nullptr, true, false, true);
            if (p_matmul_q4_wmma64.pipe != VK_NULL_HANDLE) {
                bool ok64t = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma64, false, nullptr, false, false, true, true);
                q4_wmma64_ok = q4_wmma64_ok && ok64t;
                std::fprintf(stderr, "  q4 wmma64 tiled selftest %s\n", ok64t ? "PASS" : "FAIL");
            }
            q4_embed_tiled_ok = selftest_q4_embed(*ctx, p_embed_q4, true);
            std::fprintf(stderr, "  q4 tiled selftest %s scalar / %s BM128 / %s wmma16-base / %s wmma16-pf / %s embed\n",
                         q4_scalar_tiled_ok ? "PASS" : "FAIL", q4_wmma_tiled_ok ? "PASS" : "FAIL",
                         q4_wmma16_tiled_ok ? "PASS" : "FAIL", q4_wmma16_pf_tiled_ok ? "PASS" : "FAIL",
                         q4_embed_tiled_ok ? "PASS" : "FAIL");
        }
        if (env_on("IRIS_USE_WMMA16_PREFETCH") && tiled_present)
            std::fprintf(stderr, "  q4 tiled notice: IRIS_USE_WMMA16_PREFETCH applies to rowmajor buffers (%llu) only; tiled buffers use policy\n", (unsigned long long)(g_q4_tensors - g_tiled_buffers));
        if (env_on("IRIS_USE_WMMA16_BN128") && tiled_present)
            std::fprintf(stderr, "  q4 tiled notice: IRIS_USE_WMMA16_BN128 applies to rowmajor buffers (%llu) only\n", (unsigned long long)(g_q4_tensors - g_tiled_buffers));
        if (env_on("IRIS_USE_Q4_TBATCH") && tiled_present)
            std::fprintf(stderr, "  q4 tiled notice: IRIS_USE_Q4_TBATCH applies to rowmajor buffers (%llu) only\n", (unsigned long long)(g_q4_tensors - g_tiled_buffers));
        q4_tiled_pf_policy_auto = true;
        if (env_on("IRIS_TILED_Q4_FORCE_BASE")) q4_tiled_pf_policy_auto = false;
        if (env_on("IRIS_TILED_Q4_FORCE_PF")) q4_tiled_pf_policy_auto = true;
        std::fprintf(stderr, "q4 tiled mode=default pf policy=%s\n", q4_tiled_pf_policy_auto ? "auto" : "base");
        bool need_fallback = tiled_present && (!q4_scalar_tiled_ok || !q4_wmma_tiled_ok || !q4_embed_tiled_ok || env_on("IRIS_TILED_Q4_FORCE_FALLBACK"));
        if (need_fallback) {
            if (!p_quant_q4_act.pipe || !p_matmul_q4.pipe) throw std::runtime_error("tiled fallback rewrite requires Q4 scalar pipelines");
            vkDeviceWaitIdle(ctx->dev);
            uint64_t rewritten = 0, rb = 0;
            std::vector<std::pair<std::string, VkBuf*>> todo;
            for (auto& kv : weights) if (kv.second.ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 && kv.second.q4_tiled) todo.emplace_back(kv.first, &kv.second);
            for (auto& tp : todo) {
                uint64_t rows = 0, numel = 1;
                for (const auto& e : entries) if (e.name == tp.first) { rows = e.dims[0]; for (auto d : e.dims) numel *= d; break; }
                if (!rows) throw std::runtime_error("fallback missing entry for " + tp.first);
                uint64_t row_elems = numel / rows;
                load_q4_tensor(fd, [&]() -> uint64_t { for (const auto& e : entries) if (e.name == tp.first) return e.offset; return 0; }(), rows, row_elems, *tp.second, false);
                rb += rows * (row_elems / 2);
                ++rewritten;
            }
            q4_ct_scalar_t=q4_ct_base_t=q4_ct_pf_t=q4_ct_bm128_t=q4_ct_bm64_t=q4_ct_embed_t=q4_ct_scalar_r=q4_ct_base_r=q4_ct_pf_r=q4_ct_tbatch_r=q4_ct_bn128_r=q4_ct_bm128_r=q4_ct_bm64_r=q4_ct_embed_r=q4_ct_bm64_bn128_t=0;
            q4_ct_bm128_bk32_t=q4_ct_bm128_bk32_r=0;
            q4_ct_bm128_bk64_t=q4_ct_bm128_bk64_r=0;
            std::fprintf(stderr, "q4 rewrite done buffers=%llu bytes=%llu wait-idle=ok\n", (unsigned long long)rewritten, (unsigned long long)rb);
            std::fprintf(stderr, "q4 rewrite counters reset ok\n");
            q4_scalar_tiled_ok = q4_wmma_tiled_ok = q4_wmma16_tiled_ok = q4_wmma16_pf_tiled_ok = q4_embed_tiled_ok = false;
            q4_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4, false, ptb);
            if (p_matmul_q4_wmma.pipe && !no_q4_wmma) q4_wmma_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma, true);
            if (p_matmul_q4_wmma64.pipe && !no_q4_wmma && !no_q4_bm64) {
                bool ok64 = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma64, false, nullptr, false, false, false, true);
                q4_wmma64_ok = ok64;
                std::fprintf(stderr, "  q4 wmma64 rowmajor selftest %s\n", ok64 ? "PASS" : "FAIL");
            }
            if (p_matmul_q4_wmma64_bn128.pipe && !no_q4_wmma && !no_q4_bm64) {
                bool okbn = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma64_bn128, false, nullptr, false, true, false, true);
                q4_wmma64_bn128_ok = okbn;
                std::fprintf(stderr, "  q4 wmma64 bn128 rowmajor selftest %s\n", okbn ? "PASS" : "FAIL");
            }
            if (p_matmul_q4_wmma16.pipe && !no_q4_wmma) q4_wmma16_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16, false, nullptr, true);
            if (p_matmul_q4_wmma16_pf.pipe && !no_q4_wmma) selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_pf, false, nullptr, true, false);
            if (p_matmul_q4_wmma16_bn128.pipe && !no_q4_wmma) selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_bn128, false, nullptr, true, true);
            if (p_matmul_q4_wmma_bk32.pipe && !no_q4_wmma && env_on("IRIS_USE_Q4_WMMA_BK32")) {
                Pipeline* ref = (p_matmul_q4_wmma.pipe != VK_NULL_HANDLE) ? &p_matmul_q4_wmma : nullptr;
                bool okbk = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk32, true, nullptr, false, false, false, false, true, ref);
                q4_wmma_bk32_ok = okbk;
                std::fprintf(stderr, "  q4 wmma bk32 rowmajor selftest %s\n", okbk ? "PASS" : "FAIL");
            }
            if (p_matmul_q4_wmma_bk64.pipe && !no_q4_wmma && env_on("IRIS_USE_Q4_WMMA_BK64")) {
                Pipeline* ref = (p_matmul_q4_wmma.pipe != VK_NULL_HANDLE) ? &p_matmul_q4_wmma : nullptr;
                bool okbk = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk64, true, nullptr, false, false, false, false, true, ref, true);
                q4_wmma_bk64_ok = okbk;
                std::fprintf(stderr, "  q4 wmma bk64 rowmajor selftest %s\n", okbk ? "PASS" : "FAIL");
                if (q4_lds_ring && f16_unpack_hw_ok && p_matmul_q4_wmma_bk64_ring.pipe != VK_NULL_HANDLE) {
                    bool okbkr = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma_bk64_ring, true, nullptr, false, false, false, false, true, ref, true);
                    q4_wmma_bk64_ring_ok = okbkr;
                    std::fprintf(stderr, "  q4 wmma bk64_ring rowmajor selftest %s\n", okbkr ? "PASS" : "FAIL");
                    if (!q4_wmma_bk64_ring_ok) ctx->destroy_pipeline(p_matmul_q4_wmma_bk64_ring);
                }
            }
            if (p_matmul_q4_tbatch.pipe) selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_tbatch, false, nullptr, false, false);
            if (!selftest_q4_embed(*ctx, p_embed_q4)) throw std::runtime_error("row-major fallback embed selftest failed");
            if (!q4_ok) throw std::runtime_error("row-major fallback scalar selftest failed");
            std::fprintf(stderr, "q4 tiled buffers after=0\n");
            std::fprintf(stderr, "q4 tiled mode=opt-in pf policy=%s\n", q4_tiled_pf_policy_auto ? "auto" : "base");
        }
        if (!tiled_present) std::fprintf(stderr, "q4 tiled mode=disabled pf policy=%s (IRIS_NO_Q4_TILED/NO_Q4_WMMA)\n", q4_tiled_pf_policy_auto ? "auto" : "base");
        std::fprintf(stderr, "q4 weight visibility ok coherent=%llu\n", (unsigned long long)g_tiled_coherent);
    }
    {
        bool no_q8_tb = false;
        if (const char* e = std::getenv("IRIS_NO_Q8_TBATCH")) {
            if (e[0] != '\0' && e[0] != '0') no_q8_tb = true;
        }
        if (p_matmul_q8_tbatch.pipe != VK_NULL_HANDLE && !no_q8_tb) {
            q8_tbatch_ok = selftest_q8_tbatch(*ctx, p_matmul_q8_tbatch);
            if (!q8_tbatch_ok) std::fprintf(stderr, "  q8 tbatch self-test failed; keeping disabled\n");
        }
    }
    if (const char* e = std::getenv("IRIS_NO_WMMA")) {
        if (e[0] != '\0' && e[0] != '0') {
            wmma_ok = false;
            q8_wmma16_pf_ok = false;
            std::fprintf(stderr, "  q8 wmma disabled by IRIS_NO_WMMA\n");
        }
    }
    {
        // Q8 verify lm_head routing: cn in [2..16] goes to p_matmul_q8_wmma16
        // (bit-exact with scalar p_matmul_q8, self-tested above) so the 713 MB
        // embed weight is streamed once instead of once per row. Enabled
        // standalone via IRIS_DFLASH_WMMA16_LMHEAD=1, or automatically when
        // IRIS_DFLASH_FAST_CYCLE=1 unless IRIS_NO_WMMA16_LMHEAD=1 is set.
        // IRIS_NO_WMMA=1 disables it (global wmma off switch).
        bool want = false, deny = false, auto_on = false;
        if (const char* e = std::getenv("IRIS_DFLASH_WMMA16_LMHEAD"))
            want = (e[0] != '\0' && e[0] != '0');
        if (const char* e = std::getenv("IRIS_NO_WMMA16_LMHEAD"))
            deny = (e[0] != '\0' && e[0] != '0');
        if (const char* e = std::getenv("IRIS_DFLASH_FAST_CYCLE"))
            auto_on = (e[0] != '\0' && e[0] != '0');
        wmma16_lmhead = q8_wmma16_ok && wmma_ok && (want || auto_on) && !deny;
        std::fprintf(stderr, "  q8 verify lm_head wmma16 route %s (%s)\n",
                     wmma16_lmhead ? "ON" : "off",
                     wmma16_lmhead ? (want ? "IRIS_DFLASH_WMMA16_LMHEAD" : "auto (IRIS_DFLASH_FAST_CYCLE)")
                                   : ((!q8_wmma16_ok || !wmma_ok) ? "selftest/no-kernel/IRIS_NO_WMMA" : "default"));
    }

    if (p_matmul_f32_tbatch.pipe != VK_NULL_HANDLE) {
        if (!selftest_f32_tbatch(*ctx, p_matmul_f32, p_matmul_f32_tbatch))
            throw std::runtime_error("f32 tbatch selftest failed");
    }
    if (p_matmul_f32_wmma_f16.pipe != VK_NULL_HANDLE) {
        ple_wmma_ok = wmma_ok && selftest_f32_wmma(*ctx, p_matmul_f32_tiled, p_matmul_f32_wmma_f16);
        if (ple_wmma_ok) {
            std::fprintf(stderr, "  IRIS_PLE_WMMA=1 active (f16-input WMMA, fp32 acc) for top.ple_model_proj\n");
        } else {
            std::fprintf(stderr, "  f32 wmma f16 selftest FAIL; using legacy matmul_f32_tiled\n");
        }
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
    }

    if (p_dec_attn_combine.pipe != VK_NULL_HANDLE && p_dec_attn_d256.pipe != VK_NULL_HANDLE && p_dec_attn_d512.pipe != VK_NULL_HANDLE) {
        dec_attn_ok = selftest_decode_attn(*ctx, p_dec_attn_d256, p_dec_attn_d512, p_dec_attn_combine);
        if (!dec_attn_ok) std::fprintf(stderr, "  decode attention selftest failed; using exact decode attention fallback\n");
    }
    if (batch_verify_attn) {
        if (dec_attn_ok && f16_unpack_hw_ok && p_dec_attn_tbatch_d256.pipe != VK_NULL_HANDLE &&
            p_dec_attn_tbatch_d512.pipe != VK_NULL_HANDLE && p_dec_attn_combine_tbatch.pipe != VK_NULL_HANDLE) {
            bool ok_bt = selftest_decode_attn_tbatch(*ctx, p_dec_attn_tbatch_d256, p_dec_attn_tbatch_d512,
                                                     p_dec_attn_combine_tbatch, p_dec_attn_d256, p_dec_attn_d512,
                                                     p_dec_attn_combine);
            batch_verify_attn_ok = ok_bt;
            std::fprintf(stderr, "  decode_attn_tbatch selftest %s (bit-exact vs serial decode_attn + combine)\n",
                         ok_bt ? "PASS" : "FAIL");
            if (!ok_bt) std::fprintf(stderr, "  IRIS_BATCH_VERIFY_ATTN batched verify selftest failed; keeping serial verify path\n");
        } else {
            std::fprintf(stderr, "  IRIS_BATCH_VERIFY_ATTN batched verify unavailable (dec_attn=%d f16_unpack=%d tbatch_d256=%d tbatch_d512=%d comb_tbatch=%d)\n",
                         dec_attn_ok ? 1 : 0, f16_unpack_hw_ok ? 1 : 0,
                         p_dec_attn_tbatch_d256.pipe != VK_NULL_HANDLE ? 1 : 0,
                         p_dec_attn_tbatch_d512.pipe != VK_NULL_HANDLE ? 1 : 0,
                         p_dec_attn_combine_tbatch.pipe != VK_NULL_HANDLE ? 1 : 0);
        }
        if (p_draft_attn.pipe != VK_NULL_HANDLE && p_draft_attn_d128_v2.pipe != VK_NULL_HANDLE && f16_unpack_hw_ok) {
            bool ok_dv2 = selftest_draft_attn_v2(*ctx, p_draft_attn, p_draft_attn_d128_v2);
            draft_attn_v2_ok = ok_dv2;
            std::fprintf(stderr, "  draft_attn_d128_v2 selftest %s (bit-exact vs draft_attn_d128)\n",
                         ok_dv2 ? "PASS" : "FAIL");
            if (!ok_dv2) std::fprintf(stderr, "  IRIS_BATCH_VERIFY_ATTN draft_attn_d128_v2 selftest failed; keeping draft_attn_d128\n");
        } else {
            std::fprintf(stderr, "  IRIS_BATCH_VERIFY_ATTN draft_attn_d128_v2 unavailable (draft_attn=%d v2=%d f16_unpack=%d)\n",
                         p_draft_attn.pipe != VK_NULL_HANDLE ? 1 : 0,
                         p_draft_attn_d128_v2.pipe != VK_NULL_HANDLE ? 1 : 0,
                         f16_unpack_hw_ok ? 1 : 0);
        }
        if (batch_verify_attn_v2) {
            if (dec_attn_ok && f16_unpack_hw_ok && p_dec_attn_tbatch_d512_v2.pipe != VK_NULL_HANDLE &&
                p_dec_attn_combine_tbatch.pipe != VK_NULL_HANDLE) {
                bool ok_v2 = selftest_decode_attn_tbatch_d512_v2(*ctx, p_dec_attn_tbatch_d512_v2,
                                                                 p_dec_attn_combine_tbatch,
                                                                 p_dec_attn_d512, p_dec_attn_combine);
                batch_verify_attn_v2_ok = ok_v2;
                std::fprintf(stderr, "  decode_attn_tbatch_d512_v2 selftest %s; IRIS_BATCH_VERIFY_ATTN_V2=%s\n",
                             ok_v2 ? "PASS" : "FAIL", ok_v2 ? "active (WG=512 single-KV-read, max_splits=16)" : "DISABLED");
                if (!ok_v2) {
                    ctx->destroy_pipeline(p_dec_attn_tbatch_d512_v2);
                    batch_verify_attn_v2 = false;
                }
            } else {
                std::fprintf(stderr, "  IRIS_BATCH_VERIFY_ATTN_V2 unavailable; keeping v1 batched verify\n");
                ctx->destroy_pipeline(p_dec_attn_tbatch_d512_v2);
                batch_verify_attn_v2 = false;
            }
        }
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
        std::fprintf(stderr, "  IRIS_BATCH_VERIFY_ATTN=1 active (batched split-K verify attn=%s, d512_v2=%s, draft_attn_d128_v2=%s)\n",
                     batch_verify_attn_ok ? "ON" : "off",
                     batch_verify_attn_v2_ok ? "ON" : "off",
                     draft_attn_v2_ok ? "ON" : "off");
    }

    if (p_gather_cols.pipe != VK_NULL_HANDLE) {
        if (!selftest_gather_cols(*ctx, p_gather_cols)) throw std::runtime_error("gather_cols selftest failed");
        if (p_q4_side_apply.pipe != VK_NULL_HANDLE && p_quant_q8.pipe != VK_NULL_HANDLE) {
            if (!selftest_side_fused(*ctx, p_q4_side_apply, p_gather_cols, p_quant_q8))
                throw std::runtime_error("side fused selftest failed");
        }
    }
    if (const char* e = std::getenv("IRIS_DFLASH")) {
        if (e[0] != '\0' && e[0] != '0') dflash_enabled = true;
    }
    // IRIS_FAST_PHASE_GATE=1 keeps two-pass FA2 for small-T DFlash prefill even when
    // fa2_online is active (IRIS_FAST=1 preset), so b_fa2_scores must reserve MAX_T rows.
    const bool phase_gate_alloc = env_on("IRIS_FAST_PHASE_GATE") && !env_on("IRIS_FAST_FORCE_SMALL");
    const bool fa2_two_pass_possible = !ref_attn && !ref_dec_attn &&
                                       (!fa2_online || (phase_gate_alloc && dflash_enabled));
    if (dflash_enabled) {
        p_dflash_capture = loadp("dflash_capture", 2);
        if (!selftest_dflash_capture(*ctx, p_dflash_capture))
            throw std::runtime_error("dflash capture selftest failed");
        std::string dpath = "models/iris/dflash-q8.iris";
        if (const char* f = std::getenv("IRIS_DFLASH_FILE")) if (f[0]) dpath = f;
        const bool draft_tile_q4 = draft_q4 && has_q4 && q4_scalar_tiled_ok && q4_wmma_tiled_ok &&
                                   env_on("IRIS_Q4_PREFILL_TILED") && !env_on("IRIS_NO_Q4_TILED") && !env_on("IRIS_NO_Q4_WMMA");
        draft = std::make_unique<DraftModel>();
        draft->load(*ctx, dpath, draft_q4, draft_tile_q4);
        if (draft->has_q4_weights) {
            // If target model was pure Q8 (!has_q4), run required Q4 selftests now before dispatching Q4 draft.
            if (!q4_ok) {
                if (p_quant_q4_act.pipe == VK_NULL_HANDLE || p_matmul_q4.pipe == VK_NULL_HANDLE)
                    throw std::runtime_error("IRIS_DRAFT_Q4=1 requires Q4 pipelines (unavailable)");
                q4_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4, false, nullptr);
                if (!q4_ok) throw std::runtime_error("Q4 decode selftest failed for IRIS_DRAFT_Q4=1");
                bool no_q4_wmma = env_on("IRIS_NO_Q4_WMMA");
                if (!no_q4_wmma && p_matmul_q4_wmma.pipe != VK_NULL_HANDLE)
                    q4_wmma_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma, true);
                if (!no_q4_wmma && p_matmul_q4_wmma16.pipe != VK_NULL_HANDLE)
                    q4_wmma16_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16, false, nullptr, true);
                if (!no_q4_wmma && p_matmul_q4_wmma16_pf.pipe != VK_NULL_HANDLE && q4_wmma16_ok)
                    q4_wmma16_pf_ok = selftest_q4(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_pf, false, nullptr, true);
            }
            if (p_silu_mul_quant_q4.pipe == VK_NULL_HANDLE || p_quant_q4_act.pipe == VK_NULL_HANDLE)
                throw std::runtime_error("IRIS_DRAFT_Q4=1 requires silu_mul_quant_q4 and quantize_q4_act pipelines");
            silu_mul_quant_q4_ok = selftest_silu_mul_quant_q4(*ctx, p_quant_q4_act, p_silu_mul_quant_q4);
            if (!silu_mul_quant_q4_ok)
                throw std::runtime_error("silu_mul_quant_q4 selftest failed");
            std::fprintf(stderr, "  IRIS_DRAFT_Q4=1 active (tiled=%d wmma16_pf=%d wmma16_pf_tiled=%d)\n",
                         (int)draft_tile_q4, (int)q4_wmma16_pf_ok, (int)q4_wmma16_pf_tiled_ok);
        }
        if (draft->n_layers <= 0 || draft->hidden <= 0 || draft->ff <= 0 ||
            draft->n_heads <= 0 || draft->n_kv <= 0 || draft->head_dim <= 0 ||
            draft->block_size <= 0)
            throw std::runtime_error("draft config contains non-positive dimension");
        if (draft->head_dim != 128)
            throw std::runtime_error("draft head_dim must be 128");
        if (draft->n_heads < draft->n_kv || (draft->n_heads % draft->n_kv) != 0)
            throw std::runtime_error("draft n_heads must be divisible by and >= n_kv");
        if (draft->hidden != cfg.hidden)
            throw std::runtime_error("draft hidden mismatch with target model");
        if (draft->target_layers.empty())
            throw std::runtime_error("draft target_layers is empty");
        for (int tl : draft->target_layers) {
            if (tl < 0 || tl >= cfg.n_layers)
                throw std::runtime_error("draft target_layer out of range: " + std::to_string(tl));
        }
        if (p_draft_attn.pipe == VK_NULL_HANDLE || p_silu_mul_quant_q8.pipe == VK_NULL_HANDLE)
            throw std::runtime_error("draft D2 pipelines unavailable");
        if (!selftest_draft_silu(*ctx, p_silu_mul_quant_q8))
            throw std::runtime_error("draft silu quant selftest failed");
        if (!selftest_draft_attn(*ctx, p_draft_attn))
            throw std::runtime_error("draft attention selftest failed");
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
    }
    // ---- runtime IRIS_MAX_T + activation/KV memory-budget auto-clamp ----
    // fa2_online / ref_attn / ref_dec_attn / dflash_enabled / draft / side_max_k are
    // all finalized by this point (allocations happen in allocate_activations()).
    {
        if (const char* e = std::getenv("IRIS_MAX_T")) {
            if (e[0] != '\0') {
                char* endp = nullptr;
                errno = 0;
                long long n = std::strtoll(e, &endp, 10);
                if (endp != e && errno == 0 && n >= 16) {
                    uint32_t req = (uint32_t)std::min<long long>(n, (long long)MAX_SEQ);
                    if (n > (long long)MAX_SEQ) {
                        std::fprintf(stderr, "IRIS_MAX_T=%lld clamped to MAX_SEQ=%u (MAX_T=%u)\n",
                                     n, MAX_SEQ, req);
                    }
                    MAX_T = req;
                } else {
                    std::fprintf(stderr, "IRIS_MAX_T='%s' ignored (requires integer >= 16); keeping MAX_T=%u\n",
                                 e, MAX_T);
                }
            }
        }
        auto to_u64_sat = [](unsigned __int128 v) -> uint64_t {
            return v > (unsigned __int128)UINT64_MAX ? UINT64_MAX : (uint64_t)v;
        };
        if (kv_slots < 1) kv_slots = 1;
        if (kv_slots > 8) kv_slots = 8;
        // Exact mirror of allocate_activations()'s allocation list as a function of T.
        auto estimate_activation_bytes = [&](uint32_t Tt) -> uint64_t {
            const unsigned __int128 t = Tt;
            const unsigned __int128 c4 = 4;
            unsigned __int128 B = 0;
            B += t * 4;                                                                   // b_ids
            B += t * cfg.hidden * c4 * 2;                                                 // b_x, b_tmp
            uint32_t dmax_est = (uint32_t)std::max(cfg.head_dim_full, cfg.head_dim_sliding);
            uint64_t tmp_elems = std::max<uint64_t>((uint64_t)cfg.hidden, (uint64_t)cfg.n_heads * dmax_est);
            B += t * tmp_elems * c4;                                                      // b_tmp2
            B += t * cfg.hidden * c4;                                                     // b_y
            B += t * cfg.n_heads * dmax_est * c4;                                         // b_q
            B += t * cfg.n_kv * dmax_est * c4 * 2;                                        // b_k, b_v
            B += t * cfg.n_heads * dmax_est * c4;                                         // b_attn
            B += (unsigned __int128)((ref_attn || ref_dec_attn) ? (uint64_t)Tt : 1ull) * cfg.n_heads * MAX_SEQ * c4; // b_scores
            B += t * cfg.intermediate * c4 * 3;                                           // b_gate, b_up, b_mlp
            if (fuse_gate_up_l2_quant || fuse_verify_gate_up) {
                unsigned __int128 cn = ((t + 127) / 128) * (((unsigned __int128)cfg.intermediate + 127) / 128);
                B += (cn ? cn : (unsigned __int128)1) * c4;                               // b_gu_l2q_cnt
            }
            if (sparse_up_gate || gate_up_fused) B += 8;                                  // b_sparse_up_stats
            if (sparse_down_gate) {
                B += (unsigned __int128)((cfg.intermediate + 31u) / 32u) * c4;            // b_sd_mask
                B += 8;                                                                   // b_sparse_down_stats
            }
            B += t * cfg.n_layers * cfg.ple_dim * c4 * 4;                                 // b_ple_token/proj/tmp/ple
            B += t * cfg.ple_dim * c4 * 2;                                                // b_ple_gate, b_ple_gate2
            B += (unsigned __int128)LM_CHUNK * cfg.vocab * c4;                            // b_logits
            B += (unsigned __int128)LM_CHUNK * 4 * c4;                                    // b_argmax (top1 + optional margin/top2)
            if (gpu_spec_sample) {
                uint32_t srows = draft ? (uint32_t)draft->block_size + 1u : 9u;
                if (srows < 2u) srows = 2u;
                if (srows > LM_CHUNK) srows = LM_CHUNK;
                SpecLayout sl_est = spec_layout_for((uint32_t)cfg.vocab, srows, gpu_spec_fast_stats);
                B += (unsigned __int128)sl_est.total_words * c4;                          // b_spec_stats
                B += 256ull;                                                              // b_spec_out
                B += 64ull * 8ull;                                                        // b_spec_rng
                B += 16ull * 4ull;                                                        // b_spec_in
                B += (unsigned __int128)srows * ((cfg.vocab + 31) / 32) * c4;             // b_gram_mask
            }
            uint32_t max_in = (uint32_t)cfg.intermediate;
            if ((uint32_t)(cfg.n_heads * dmax_est) > max_in) max_in = (uint32_t)(cfg.n_heads * dmax_est);
            if ((uint32_t)cfg.hidden > max_in) max_in = (uint32_t)cfg.hidden;
            if ((uint32_t)cfg.ple_dim > max_in) max_in = (uint32_t)cfg.ple_dim;
            if (dflash_enabled) {
                uint32_t din = draft ? (uint32_t)(draft->target_layers.size() * draft->hidden) : 5u * (uint32_t)cfg.hidden;
                if (din > max_in) max_in = din;
                if (draft) {
                    if ((uint32_t)draft->ff > max_in) max_in = (uint32_t)draft->ff;
                    uint32_t dnh = (uint32_t)(draft->n_heads * draft->head_dim);
                    if (dnh > max_in) max_in = dnh;
                }
            }
            B += t * (max_in / Q8_BLOCK) * 9 * c4;                                        // b_xq
            B += t * max_in;                                                              // b_xq4_data
            B += t * (max_in / Q4_GROUP) * c4;                                            // b_xq4_meta
            if (side_max_k > 0) {
                B += t * side_max_k * c4;                                                 // b_side_x
                B += t * (side_max_k / 32u) * 9u * c4;                                    // b_side_xq
                B += t * side_max_out * c4;                                               // b_side_y
                B += (unsigned __int128)4u * 9u * c4;                                     // b_side_dbg
            }
            const uint64_t fa2_rows = fa2_two_pass_possible ? (uint64_t)Tt : 1ull;
            B += (unsigned __int128)fa2_rows * cfg.n_heads * MAX_SEQ * c4;                // b_fa2_scores
            uint32_t dmax = (uint32_t)cfg.head_dim_full;
            if ((uint32_t)cfg.head_dim_sliding > dmax) dmax = (uint32_t)cfg.head_dim_sliding;
            const uint32_t dec_alloc_splits = batch_verify_attn ? (8u * 64u) : 64u;
            B += (unsigned __int128)dec_alloc_splits * cfg.n_heads * dmax * c4;           // b_dec_o
            B += (unsigned __int128)dec_alloc_splits * cfg.n_heads * 2 * c4;              // b_dec_ml
            B += (unsigned __int128)65536u * 2;                                           // b_gelu_table
            for (int i = 0; i < cfg.first_shared; ++i) {                                  // kv_k + kv_v (f16)
                uint64_t elems = (uint64_t)MAX_SEQ * (uint64_t)kv_slots * cfg.n_kv * layers[i].D;
                B += (unsigned __int128)elems * 2 * 2;
            }
            if (dflash_enabled) {
                uint32_t ntaps = draft ? (uint32_t)draft->target_layers.size() : 5u;
                B += t * ntaps * cfg.hidden * c4;                                         // b_dflash_feats
                if (draft) {
                    uint64_t dt = (uint64_t)draft->n_kv * draft->head_dim;
                    B += t * draft->target_layers.size() * draft->hidden * c4;            // b_draft_fcin
                    B += t * draft->hidden * c4 * 2;                                      // b_draft_inp, norm
                    B += t * dt * c4 * 4;                                                 // kproj/vproj/k/v
                    B += (unsigned __int128)std::max(1, kv_slots) * draft->n_layers * MAX_SEQ * dt * 2 * 2; // draft kv_k/v (per-slot)
                    uint64_t Bb = draft->block_size;                                      // block-sized buffers
                    B += Bb * 4;                                                          // b_draft_ids
                    B += Bb * draft->hidden * c4;                                         // b_draft_x
                    B += Bb * draft->n_heads * draft->head_dim * c4 * 2;                  // q, qn
                    B += Bb * dt * c4 * 2;                                                // knoise, vnoise
                    B += Bb * draft->n_heads * draft->head_dim * c4;                      // attn
                    B += Bb * draft->hidden * c4 * 2;                                     // o, out
                    B += Bb * draft->ff * c4 * 2;                                         // gate, up
                }
            }
            return to_u64_sat(B);
        };
        uint64_t total_budget = 0, total_used = 0;
        for (uint32_t h = 0; h < ctx->memprops.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; ++h) {
            total_budget += ctx->heap_budget[h];
            total_used += ctx->heap_used_ours[h];
        }
        const uint64_t remaining = total_budget > total_used ? total_budget - total_used : 0;
        const uint64_t headroom = 384ull << 20;
        const uint64_t available = remaining > headroom ? remaining - headroom : 0;
        uint64_t need = estimate_activation_bytes(MAX_T);
        if (kv_slots > 1 && need > available) {
            // Micro-batch KV-arena fit guard: shrink slots (B) until the arena fits
            // under the safe heap budget; floor at B=1.
            const int requested_slots = kv_slots;
            while (kv_slots > 1 && need > available) {
                --kv_slots;
                need = estimate_activation_bytes(MAX_T);
            }
            std::fprintf(stderr,
                         "IRIS_SERVE_MICROBATCH KV-arena guard: B=%d exceeds memory budget; "
                         "falling back to B=%d (estimate=%.2f GiB available=%.2f GiB remaining=%.2f GiB "
                         "headroom=384 MiB heap_budget=%.2f GiB heap_used_ours=%.2f GiB)\n",
                         requested_slots, kv_slots, need / (1024.0*1024.0*1024.0),
                         available / (1024.0*1024.0*1024.0), remaining / (1024.0*1024.0*1024.0),
                         total_budget / (1024.0*1024.0*1024.0), total_used / (1024.0*1024.0*1024.0));
            std::fflush(stderr);
        }
        if (need > available && MAX_T > 512u) {
            const uint32_t requested = MAX_T;
            while (MAX_T > 512u && need > available) {
                uint32_t next = (MAX_T - 1u) & ~127u; // round down to multiple of 128
                if (next < 512u) next = 512u;
                MAX_T = next;
                need = estimate_activation_bytes(MAX_T);
            }
            std::fprintf(stderr,
                         "IRIS_MAX_T=%u exceeds memory budget; auto-clamped MAX_T=%u "
                         "(estimate=%.2f GiB available=%.2f GiB remaining=%.2f GiB headroom=384 MiB "
                         "heap_budget=%.2f GiB heap_used_ours=%.2f GiB)\n",
                         requested, MAX_T, need / (1024.0*1024.0*1024.0),
                         available / (1024.0*1024.0*1024.0), remaining / (1024.0*1024.0*1024.0),
                         total_budget / (1024.0*1024.0*1024.0), total_used / (1024.0*1024.0*1024.0));
        } else if (need > available) {
            std::fprintf(stderr,
                         "warning: MAX_T=%u estimate=%.2f GiB exceeds available=%.2f GiB even at floor; continuing\n",
                         MAX_T, need / (1024.0*1024.0*1024.0), available / (1024.0*1024.0*1024.0));
        }
    }
    allocate_activations();
    if (gpu_spec_sample) {
        bool ok = false;
        try { ok = selftest_spec_sample(false); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "  spec sample selftest threw (%s)\n", e.what());
            ok = false;
        }
        std::fprintf(stderr, "  spec_row_stats + spec_reject_sample selftest %s; IRIS_GPU_SPEC_SAMPLE=1 %s\n",
                     ok ? "PASS" : "FAIL", ok ? "active" : "DISABLED (fail-closed to CPU path)");
        if (!ok) {
            gpu_spec_sample = false;
            gpu_spec_fast_stats = false;
            gpu_spec_fast_stats_ok = false;
            ctx->destroy_pipeline(p_spec_row_stats);
            ctx->destroy_pipeline(p_spec_row_stats_v2);
            ctx->destroy_pipeline(p_spec_row_stats_v2_finalize);
            ctx->destroy_pipeline(p_spec_reject);
            ctx->destroy_buffer(b_spec_stats);
            ctx->destroy_buffer(b_spec_out);
            ctx->destroy_buffer(b_spec_rng);
            ctx->destroy_buffer(b_spec_in);
            ctx->destroy_buffer(b_gram_mask);
            spec_rows = 0u;
            spec_layout = SpecLayout{};
        } else if (gpu_spec_fast_stats) {
            bool ok_v2 = false;
            try { ok_v2 = selftest_spec_sample(true); }
            catch (const std::exception& e) {
                std::fprintf(stderr, "  spec_row_stats_v2 selftest threw (%s)\n", e.what());
                ok_v2 = false;
            }
            gpu_spec_fast_stats_ok = ok_v2;
            std::fprintf(stderr, "  spec_row_stats_v2 selftest %s; IRIS_GPU_SPEC_FAST_STATS=1 %s\n",
                         ok_v2 ? "PASS" : "FAIL", ok_v2 ? "active" : "DISABLED (fail-closed to v1)");
            if (!ok_v2) {
                gpu_spec_fast_stats = false;
                ctx->destroy_pipeline(p_spec_row_stats_v2);
                ctx->destroy_pipeline(p_spec_row_stats_v2_finalize);
            }
        }
    }
    if (fuse_gate_up_gelu) {
        if (p_matmul_q4_wmma_gate_up_gelu.pipe != VK_NULL_HANDLE &&
            p_matmul_q4_wmma.pipe != VK_NULL_HANDLE &&
            p_quant_q4_act.pipe != VK_NULL_HANDLE && p_gelu_mul.pipe != VK_NULL_HANDLE) {
            bool okt = selftest_gate_up_gelu(*ctx, p_quant_q4_act, p_matmul_q4_wmma_gate_up_gelu,
                                             p_matmul_q4_wmma, p_gelu_mul, b_gelu_table, true, 1.0f);
            bool okr = selftest_gate_up_gelu(*ctx, p_quant_q4_act, p_matmul_q4_wmma_gate_up_gelu,
                                             p_matmul_q4_wmma, p_gelu_mul, b_gelu_table, false, 0.75f);
            q4_gate_up_gelu_ok = okt && okr;
            std::fprintf(stderr, "  q4 wmma gate_up_gelu selftest %s (tiled %s / rowmajor %s); dispatch %s\n",
                         q4_gate_up_gelu_ok ? "PASS" : "FAIL", okt ? "PASS" : "FAIL", okr ? "PASS" : "FAIL",
                         q4_gate_up_gelu_ok ? "enabled" : "disabled");
            if (q4_gate_up_gelu_ok)
                std::fprintf(stderr, "  IRIS_FUSE_GATE_UP_GELU=1 active (fused prefill gate+up Q4 WMMA + GELU multiply -> f32 b_mlp)\n");
            if (q4_gate_up_gelu_ok && q4_lds_ring && f16_unpack_hw_ok && p_matmul_q4_wmma_gate_up_gelu_ring.pipe != VK_NULL_HANDLE) {
                bool oktr = selftest_gate_up_gelu(*ctx, p_quant_q4_act, p_matmul_q4_wmma_gate_up_gelu_ring,
                                                  p_matmul_q4_wmma, p_gelu_mul, b_gelu_table, true, 1.0f);
                bool okrr = selftest_gate_up_gelu(*ctx, p_quant_q4_act, p_matmul_q4_wmma_gate_up_gelu_ring,
                                                  p_matmul_q4_wmma, p_gelu_mul, b_gelu_table, false, 0.75f);
                q4_gate_up_gelu_ring_ok = oktr && okrr;
                std::fprintf(stderr, "  q4 wmma gate_up_gelu_ring selftest %s (tiled %s / rowmajor %s); dispatch %s\n",
                             q4_gate_up_gelu_ring_ok ? "PASS" : "FAIL", oktr ? "PASS" : "FAIL", okrr ? "PASS" : "FAIL",
                             q4_gate_up_gelu_ring_ok ? "enabled" : "disabled");
                if (!q4_gate_up_gelu_ring_ok) ctx->destroy_pipeline(p_matmul_q4_wmma_gate_up_gelu_ring);
            }
            if (q4_gate_up_gelu_ok && fuse_gate_up_l2_quant && f16_unpack_hw_ok &&
                p_matmul_q4_wmma_gate_up_gelu_l2q.pipe != VK_NULL_HANDLE &&
                b_gu_l2q_cnt.buf != VK_NULL_HANDLE) {
                Pipeline& pref = q4_gate_up_gelu_ring_ok ? p_matmul_q4_wmma_gate_up_gelu_ring : p_matmul_q4_wmma_gate_up_gelu;
                bool oktl = selftest_gate_up_gelu_l2q(*ctx, p_quant_q4_act, p_matmul_q4_wmma_gate_up_gelu_l2q,
                                                      pref, b_gelu_table, true, 1.0f, 0u);
                bool okrl = selftest_gate_up_gelu_l2q(*ctx, p_quant_q4_act, p_matmul_q4_wmma_gate_up_gelu_l2q,
                                                      pref, b_gelu_table, false, 0.75f, 6u);
                q4_gate_up_gelu_l2q_ok = oktl && okrl;
                std::fprintf(stderr, "  q4 wmma gate_up_gelu_l2q selftest %s (tiled %s / rowmajor+swz %s); dispatch %s\n",
                             q4_gate_up_gelu_l2q_ok ? "PASS" : "FAIL", oktl ? "PASS" : "FAIL", okrl ? "PASS" : "FAIL",
                             q4_gate_up_gelu_l2q_ok ? "enabled" : "disabled");
                if (!q4_gate_up_gelu_l2q_ok) ctx->destroy_pipeline(p_matmul_q4_wmma_gate_up_gelu_l2q);
            }
            if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
        } else {
            std::fprintf(stderr, "  IRIS_FUSE_GATE_UP_GELU=1 requested but pipeline/prerequisites unavailable; fusion disabled\n");
            q4_gate_up_gelu_ok = false;
        }
    }
    if ((fuse_verify_gate_up || draft_q4) && f16_unpack_hw_ok) {
        if (p_matmul_q4_wmma16_pf_bn32.pipe != VK_NULL_HANDLE && q4_wmma16_ok &&
            p_matmul_q4_wmma16.pipe != VK_NULL_HANDLE && p_quant_q4_act.pipe != VK_NULL_HANDLE) {
            bool oktt = selftest_q4_bn32(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_pf_bn32,
                                         p_matmul_q4_wmma16, true);
            bool okrr = selftest_q4_bn32(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_pf_bn32,
                                         p_matmul_q4_wmma16, false);
            q4_wmma16_pf_bn32_ok = oktt && okrr;
            std::fprintf(stderr, "  q4 wmma16_pf_bn32 selftest %s (tiled %s / rowmajor %s); dispatch %s\n",
                         q4_wmma16_pf_bn32_ok ? "PASS" : "FAIL", oktt ? "PASS" : "FAIL", okrr ? "PASS" : "FAIL",
                         q4_wmma16_pf_bn32_ok ? "enabled" : "disabled");
            if (!q4_wmma16_pf_bn32_ok) ctx->destroy_pipeline(p_matmul_q4_wmma16_pf_bn32);
        } else {
            std::fprintf(stderr, "  BN=32 verify pipeline/prerequisites unavailable; disabled\n");
            q4_wmma16_pf_bn32_ok = false;
        }
        if (fuse_verify_gate_up) {
            if (p_matmul_q4_wmma16_gate_up_gelu_l2q.pipe != VK_NULL_HANDLE && q4_wmma16_ok &&
                p_matmul_q4_wmma16.pipe != VK_NULL_HANDLE &&
                p_gelu_mul_quant_q4.pipe != VK_NULL_HANDLE && p_quant_q4_act.pipe != VK_NULL_HANDLE &&
                b_gu_l2q_cnt.buf != VK_NULL_HANDLE) {
                bool oktv = selftest_verify_gate_up_l2q(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_gate_up_gelu_l2q,
                                                        p_matmul_q4_wmma16, p_gelu_mul_quant_q4, b_gelu_table, true);
                bool okrv = selftest_verify_gate_up_l2q(*ctx, p_quant_q4_act, p_matmul_q4_wmma16_gate_up_gelu_l2q,
                                                        p_matmul_q4_wmma16, p_gelu_mul_quant_q4, b_gelu_table, false);
                q4_verify_gu_l2q_ok = oktv && okrv;
                std::fprintf(stderr, "  q4 wmma16 gate_up_gelu_l2q selftest %s (tiled %s / rowmajor %s); dispatch %s\n",
                             q4_verify_gu_l2q_ok ? "PASS" : "FAIL", oktv ? "PASS" : "FAIL", okrv ? "PASS" : "FAIL",
                             q4_verify_gu_l2q_ok ? "enabled" : "disabled");
                if (!q4_verify_gu_l2q_ok) ctx->destroy_pipeline(p_matmul_q4_wmma16_gate_up_gelu_l2q);
            } else {
                std::fprintf(stderr, "  IRIS_FUSE_VERIFY_GATE_UP=1: fused verify gate+up pipeline/prerequisites unavailable; disabled\n");
                q4_verify_gu_l2q_ok = false;
            }
        }
        if (ctx->profiling) { ctx->prof_ms.clear(); ctx->prof_cnt.clear(); }
    }
    {
        uint64_t total_budget = 0, total_used = 0;
        for (uint32_t h = 0; h < ctx->memprops.memoryHeapCount; ++h) {
            total_budget += ctx->heap_budget[h];
            total_used += ctx->heap_used_ours[h];
        }
        std::fprintf(stderr, "allocation budget: heap_budget=%.2f GiB heap_used_ours=%.2f GiB (MAX_T=%u MAX_SEQ=%u kv_slots=%d draft=%d taps=%zu)\n",
                     total_budget / (1024.0*1024.0*1024.0), total_used / (1024.0*1024.0*1024.0),
                     MAX_T, MAX_SEQ, kv_slots, draft ? 1 : 0, draft ? draft->target_layers.size() : (size_t)0);
    }
#if defined(POSIX_FADV_DONTNEED)
    if (fd_guard.fd >= 0) { int fr = ::posix_fadvise(fd_guard.fd, 0, 0, POSIX_FADV_DONTNEED); if (fr) std::fprintf(stderr, "fadvise DONTNEED failed: %s\n", std::strerror(fr)); }
#endif
    fd_guard.close();
}

void Model::allocate_activations() {
    auto mk = [&](uint64_t elems, uint64_t elem_bytes) { return ctx->create_buffer(checked_mul_u64(elems, elem_bytes, "activation bytes"), true); };
    const uint32_t dmax_act = (uint32_t)std::max(cfg.head_dim_full, cfg.head_dim_sliding);
    b_ids = mk(MAX_T, 4);
    b_x = mk(checked_mul_u64(MAX_T, (uint64_t)cfg.hidden, "b_x"), 4);
    b_tmp = mk(checked_mul_u64(MAX_T, (uint64_t)cfg.hidden, "b_tmp"), 4);
    {
        uint64_t tmp_row = std::max<uint64_t>((uint64_t)cfg.hidden, checked_mul_u64((uint64_t)cfg.n_heads, dmax_act, "tmp_row"));
        b_tmp2 = mk(checked_mul_u64(MAX_T, tmp_row, "b_tmp2"), 4);
    }
    b_y = mk(checked_mul_u64(MAX_T, (uint64_t)cfg.hidden, "b_y"), 4);
    b_q = mk(checked_mul_u64(MAX_T, checked_mul_u64((uint64_t)cfg.n_heads, dmax_act, "b_q row"), "b_q"), 4);
    b_k = mk(checked_mul_u64(MAX_T, checked_mul_u64((uint64_t)cfg.n_kv, dmax_act, "b_k row"), "b_k"), 4);
    b_v = mk(checked_mul_u64(MAX_T, checked_mul_u64((uint64_t)cfg.n_kv, dmax_act, "b_v row"), "b_v"), 4);
    b_attn = mk(checked_mul_u64(MAX_T, checked_mul_u64((uint64_t)cfg.n_heads, dmax_act, "b_attn row"), "b_attn"), 4);
    b_scores = mk(checked_mul_u64(checked_mul_u64((ref_attn || ref_dec_attn) ? MAX_T : 1u, (uint64_t)cfg.n_heads, "b_scores rh"), MAX_SEQ, "b_scores"), 4);
    b_gate = mk(checked_mul_u64(MAX_T, (uint64_t)cfg.intermediate, "b_gate"), 4);
    b_up = mk(checked_mul_u64(MAX_T, (uint64_t)cfg.intermediate, "b_up"), 4);
    b_mlp = mk(checked_mul_u64(MAX_T, (uint64_t)cfg.intermediate, "b_mlp"), 4);
    if (fuse_gate_up_l2_quant || fuse_verify_gate_up) {
        uint64_t cnt_n = (((uint64_t)MAX_T + 127ull) / 128ull) * (((uint64_t)cfg.intermediate + 127ull) / 128ull);
        b_gu_l2q_cnt = mk(std::max<uint64_t>(cnt_n, 1ull), 4);
        if (b_gu_l2q_cnt.mapped && b_gu_l2q_cnt.bytes) std::memset(b_gu_l2q_cnt.mapped, 0, b_gu_l2q_cnt.bytes);
    }
    if (sparse_up_gate || gate_up_fused) {
        b_sparse_up_stats = ctx->create_buffer(8, sparse_up_stats_on);
        if (b_sparse_up_stats.mapped) std::memset(b_sparse_up_stats.mapped, 0, 8);
    }
    if (sparse_down_gate) {
        b_sd_mask = mk((uint64_t)((cfg.intermediate + 31u) / 32u), 4);
        b_sparse_down_stats = ctx->create_buffer(8, sparse_down_stats_on);
        if (b_sparse_down_stats.mapped) std::memset(b_sparse_down_stats.mapped, 0, 8);
    }
    b_ple_token = mk((uint64_t)MAX_T * cfg.n_layers * cfg.ple_dim, 4);
    b_ple_proj = mk((uint64_t)MAX_T * cfg.n_layers * cfg.ple_dim, 4);
    b_ple_tmp = mk((uint64_t)MAX_T * cfg.n_layers * cfg.ple_dim, 4);
    b_ple = mk((uint64_t)MAX_T * cfg.n_layers * cfg.ple_dim, 4);
    b_ple_gate = mk((uint64_t)MAX_T * cfg.ple_dim, 4);
    b_ple_gate2 = mk((uint64_t)MAX_T * cfg.ple_dim, 4);
    b_logits = ctx->create_buffer(checked_mul_u64((uint64_t)LM_CHUNK * cfg.vocab, 4, "b_logits bytes"), true, /*prefer_cached=*/true);
    b_argmax = ctx->create_buffer(checked_mul_u64((uint64_t)LM_CHUNK * 4, 4, "b_argmax bytes"), true, /*prefer_cached=*/true); // (u32 index, f32 max) + optional (f32 margin, f32 max2)
    if (gpu_spec_sample) {
        uint32_t srows = draft ? (uint32_t)draft->block_size + 1u : 9u;
        if (srows < 2u) srows = 2u;
        if (srows > LM_CHUNK) srows = LM_CHUNK;
        spec_rows = srows;
        spec_layout = spec_layout_for((uint32_t)cfg.vocab, srows, gpu_spec_fast_stats);
        b_spec_stats = ctx->create_buffer((uint64_t)spec_layout.total_words * 4ull, false);
        b_spec_out = ctx->create_buffer(256ull, true, /*prefer_cached=*/true);
        if (b_spec_out.mapped) std::memset(b_spec_out.mapped, 0, 256);
        b_spec_rng = ctx->create_buffer(64ull * 8ull, true);
        if (b_spec_rng.mapped) std::memset(b_spec_rng.mapped, 0, 64ull * 8ull);
        b_spec_in = ctx->create_buffer(16ull * 4ull, true);
        if (b_spec_in.mapped) std::memset(b_spec_in.mapped, 0, 16ull * 4ull);
        const uint32_t mwords = ((uint32_t)cfg.vocab + 31u) / 32u;
        b_gram_mask = ctx->create_buffer((uint64_t)spec_rows * (uint64_t)mwords * 4ull, true);
        if (b_gram_mask.mapped) std::memset(b_gram_mask.mapped, 0xFF, (size_t)b_gram_mask.bytes);
    }
    {
        uint32_t max_in = (uint32_t)cfg.intermediate;
        if ((uint32_t)(cfg.n_heads * dmax_act) > max_in) max_in = (uint32_t)(cfg.n_heads * dmax_act);
        if ((uint32_t)cfg.hidden > max_in) max_in = (uint32_t)cfg.hidden;
        if ((uint32_t)cfg.ple_dim > max_in) max_in = (uint32_t)cfg.ple_dim;
        if (dflash_enabled) {
            uint32_t din = draft ? (uint32_t)(draft->target_layers.size() * draft->hidden) : 5u * (uint32_t)cfg.hidden;
            if (din > max_in) max_in = din;
            if (draft) {
                if (draft->block_size > (int)MAX_T)
                    throw std::runtime_error("draft block_size exceeds MAX_T");
                if ((uint32_t)draft->ff > max_in) max_in = (uint32_t)draft->ff;
                uint32_t dnh = (uint32_t)(draft->n_heads * draft->head_dim);
                if (dnh > max_in) max_in = dnh;
            }
        }
        uint64_t words = (uint64_t)MAX_T * (max_in / Q8_BLOCK) * 9;
        b_xq = ctx->create_buffer(words * 4, true);
        b_xq4_data = ctx->create_buffer((uint64_t)MAX_T * max_in, true);
        b_xq4_meta = ctx->create_buffer((uint64_t)MAX_T * (max_in / Q4_GROUP) * 4, true);
        if (side_max_k > 0) {
            b_side_x = ctx->create_buffer((uint64_t)MAX_T * side_max_k * 4, true);
            b_side_xq = ctx->create_buffer((uint64_t)MAX_T * (side_max_k / 32u) * 9u * 4, true);
            b_side_y = ctx->create_buffer((uint64_t)MAX_T * side_max_out * 4, true);
            b_side_dbg = ctx->create_buffer(4u * 9u * 4u, true);
        }
        uint32_t dmax = (uint32_t)cfg.head_dim_full;
        if ((uint32_t)cfg.head_dim_sliding > dmax) dmax = (uint32_t)cfg.head_dim_sliding;
        // Two-pass FA2 is the only consumer of b_fa2_scores; when the online FA2
        // path (or ref attention) is active only 1 row is reserved (never touched),
        // unless IRIS_FAST_PHASE_GATE can route small-T DFlash prefill to two-pass.
        const bool phase_gate_alloc = env_on("IRIS_FAST_PHASE_GATE") && !env_on("IRIS_FAST_FORCE_SMALL");
        const bool fa2_two_pass_possible = !ref_attn && !ref_dec_attn &&
                                           (!fa2_online || (phase_gate_alloc && dflash_enabled));
        uint64_t fa2_score_rows = fa2_two_pass_possible ? (uint64_t)MAX_T : 1ull;
        b_fa2_scores = ctx->create_buffer(fa2_score_rows * cfg.n_heads * MAX_SEQ * 4, true);
        const uint64_t dec_splits = batch_verify_attn ? (8ull * 64ull) : 64ull;
        b_dec_o = ctx->create_buffer(dec_splits * cfg.n_heads * dmax * 4, true);
        b_dec_ml = ctx->create_buffer(dec_splits * cfg.n_heads * 2 * 4, true);
    }
    {
        b_gelu_table = ctx->create_buffer(65536u * 2, true);
        uint8_t* dst = (uint8_t*)b_gelu_table.mapped;
        const float SQ = 0.79788456080286535587989211986876f;
        const float AC = 0.044715f;
        for (int i = 0; i < 65536; ++i) {
            float x = fp16_to_f32((uint16_t)i);
            float gv = 0.5f * x * (1.0f + std::tanhf(SQ * x * (1.0f + AC * x * x)));
            uint16_t h = f32_to_fp16(gv);
            dst[2 * i] = (uint8_t)(h & 0xFF);
            dst[2 * i + 1] = (uint8_t)(h >> 8);
        }
    }

    kv_k.assign(cfg.first_shared, VkBuf{});
    kv_v.assign(cfg.first_shared, VkBuf{});
    for (int i = 0; i < cfg.first_shared; ++i) {
        uint64_t elems = (uint64_t)MAX_SEQ * (uint64_t)std::max(1, kv_slots) * cfg.n_kv * layers[i].D;
        kv_k[i] = mk(elems, 2); // f16 KV cache arena (kv_slots per-slot regions)
        kv_v[i] = mk(elems, 2);
    }
    if (dflash_enabled) {
        uint32_t ntaps = draft ? (uint32_t)draft->target_layers.size() : 5u;
        b_dflash_feats = mk((uint64_t)MAX_T * ntaps * cfg.hidden, 4);
        if (draft) {
            uint64_t dt = (uint64_t)draft->n_kv * draft->head_dim;
            b_draft_fcin = mk((uint64_t)MAX_T * draft->target_layers.size() * draft->hidden, 4);
            b_draft_inp = mk((uint64_t)MAX_T * draft->hidden, 4);
            b_draft_norm = mk((uint64_t)MAX_T * draft->hidden, 4);
            b_draft_kproj = mk((uint64_t)MAX_T * dt, 4);
            b_draft_vproj = mk((uint64_t)MAX_T * dt, 4);
            b_draft_k = mk((uint64_t)MAX_T * dt, 4);
            b_draft_v = mk((uint64_t)MAX_T * dt, 4);
            draft_kv_slots = std::max(1, kv_slots);
            draft_kv_valid_lo.assign((size_t)draft_kv_slots, 0);
            draft_kv_valid_hi.assign((size_t)draft_kv_slots, 0);
            draft_kv_k.resize((size_t)draft_kv_slots * draft->n_layers);
            draft_kv_v.resize((size_t)draft_kv_slots * draft->n_layers);
            for (int s = 0; s < draft_kv_slots; ++s) {
                for (int l = 0; l < draft->n_layers; ++l) {
                    size_t idx = (size_t)s * draft->n_layers + (size_t)l;
                    draft_kv_k[idx] = ctx->create_buffer((uint64_t)MAX_SEQ * dt * 2, true);
                    draft_kv_v[idx] = ctx->create_buffer((uint64_t)MAX_SEQ * dt * 2, true);
                }
            }
            uint64_t B = (uint64_t)draft->block_size;
            b_draft_ids = mk(B, 4);
            b_draft_x = mk(B * draft->hidden, 4);
            b_draft_q = mk(B * draft->n_heads * draft->head_dim, 4);
            b_draft_qn = mk(B * draft->n_heads * draft->head_dim, 4);
            b_draft_knoise = mk(B * dt, 4);
            b_draft_vnoise = mk(B * dt, 4);
            b_draft_attn = mk(B * draft->n_heads * draft->head_dim, 4);
            b_draft_o = mk(B * draft->hidden, 4);
            b_draft_gate = mk(B * draft->ff, 4);
            b_draft_up = mk(B * draft->ff, 4);
            b_draft_out = mk(B * draft->hidden, 4);
        }
    }
}

void Model::forward(const int* tokens, int T, int pos0, Cmd& cmd, bool auto_inject_draft, bool verify_decode_attn, bool commit_prefix, int kv_slot, const int* row_pos, const int* row_slot, int prefill_tail_rows, int total_prompt_len) {
    if (has_q4 && !q4_ok) throw std::runtime_error("Q4 weights loaded but Q4 kernels are not ready (self-test failed)");
    if (T <= 0 || T > (int)MAX_T) throw std::runtime_error("T out of range");
    if ((row_pos == nullptr) != (row_slot == nullptr))
        throw std::runtime_error("row_pos and row_slot must be provided together");
    const bool batch_rows = (row_pos != nullptr && row_slot != nullptr);
    if (batch_rows) {
        if (T > 4) throw std::runtime_error("micro-batch decode supports B <= 4");
        if (kv_slot != 0) throw std::runtime_error("micro-batch decode does not take a single kv_slot");
        if (!dump_dir.empty()) throw std::runtime_error("micro-batch decode does not support dump_dir");
        if (dflash_enabled) throw std::runtime_error("micro-batch decode is mutually exclusive with DFlash");
        for (int i = 0; i < T; ++i) {
            if (row_pos[i] < 0 || row_pos[i] >= (int)MAX_SEQ) throw std::runtime_error("micro-batch row pos out of range");
            if (row_slot[i] < 0 || row_slot[i] >= std::max(1, kv_slots)) throw std::runtime_error("micro-batch row slot out of range");
        }
    } else {
        if (kv_slot < 0 || kv_slot >= std::max(1, kv_slots)) throw std::runtime_error("kv_slot out of range");
        if (pos0 < 0 || pos0 > (int)MAX_SEQ || T > (int)MAX_SEQ - pos0) throw std::runtime_error("context exceeds MAX_SEQ");
    }
    const uint32_t kv_row_off_slot = (uint32_t)kv_slot * MAX_SEQ;

    auto dump = [&](VkBuf& b, size_t nfloats, const std::string& name) {
        if (dump_dir.empty()) return;
        cmd.flush();
        std::vector<float> tmp(nfloats);
        ctx->download(b, tmp.data(), (uint64_t)nfloats * 4, 0);
        std::string path = dump_dir + "/" + name + ".bin";
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 4, nfloats, f); std::fclose(f); }
    };
    auto dump_raw = [&](VkBuf& b, size_t nbytes, const std::string& name) {
        if (dump_dir.empty()) return;
        cmd.flush();
        std::vector<uint8_t> tmp(nbytes);
        ctx->download(b, tmp.data(), (uint64_t)nbytes, 0);
        std::string path = dump_dir + "/" + name + ".bin";
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 1, nbytes, f); std::fclose(f); }
    };
    bool dumped_xq = false;

    // ids upload (host visible). IRIS_DECODE_RING: ring_defer_ids defers the 4-byte
    // b_ids patch to submit time (after the previous ring slot's fence signals) so the
    // host never writes b_ids while a submitted slot that reads it is in flight.
    if (!tokens) throw std::runtime_error("forward called with null tokens");
    std::vector<int32_t> ids(T);
    for (int i = 0; i < T; ++i) {
        if (tokens[i] < 0 || tokens[i] >= cfg.vocab)
            throw std::runtime_error("token id out of vocab range: " + std::to_string(tokens[i]));
        ids[i] = tokens[i];
    }
    if (!ring_defer_ids) std::memcpy(b_ids.mapped, ids.data(), T * 4);

    const uint32_t H = cfg.hidden;
    const uint32_t NL = cfg.n_layers;
    const uint32_t VPLE = NL * cfg.ple_dim;
    int cur_T = T;
    int cur_pos0 = pos0;
    int cur_row_base = 0;
    bool elided_all = false;
    auto q4_swizzle_group = [&](uint32_t in_dim, uint32_t bn_cols) -> uint32_t {
        if (q4_swizzle_auto) {
            uint64_t ng = in_dim / 128u;
            uint64_t tile_bytes = (uint64_t)bn_cols * ng * 68ull;
            if (tile_bytes == 0ull) return 0u;
            uint64_t gn = (1536ull * 1024ull) / tile_bytes;
            if (gn < 2ull) gn = 2ull;
            if (gn > 16ull) gn = 16ull;
            return (uint32_t)gn;
        }
        return q4_bk32_swizzle;
    };

    auto quant = [&](VkBuf& X, uint32_t tin, uint32_t in) {
        if ((in % Q8_BLOCK) != 0u) throw std::runtime_error("Q8 quantize requires IN % 32 == 0");
        PC_QuantQ8 pq{tin, in};
        uint32_t blocks = tin * (in / Q8_BLOCK);
        cmd.dispatch(p_quant_q8, {&X, &b_xq}, &pq, sizeof(pq), (blocks + 3u) / 4u, 1, 1);
    };
    auto quant4 = [&](VkBuf& X, uint32_t tin, uint32_t in) {
        PC_QuantQ4 pq{tin, in};
        uint32_t groups = tin * (in / Q4_GROUP);
        cmd.dispatch(p_quant_q4_act, {&X, &b_xq4_data, &b_xq4_meta}, &pq, sizeof(pq), groups, 1, 1);
    };
    // IRIS_FWHT_Q3: exact block-128 FWHT rotation fused into the pre-FF activation
    // quantize (gate/up weights are FWHT-rotated Q3_AFFINE_G128). Used ONLY for the
    // pre-FF gate/up input planes — attention (Q/K/V) and down_proj inputs are never
    // rotated and keep the plain quantize_q4_act kernel.
    auto quant4f = [&](VkBuf& X, uint32_t tin, uint32_t in) {
        PC_QuantQ4 pq{tin, in};
        uint32_t groups = tin * (in / Q4_GROUP);
        cmd.dispatch(p_fwht_quant_q4_act, {&X, &b_xq4_data, &b_xq4_meta}, &pq, sizeof(pq), groups, 1, 1);
    };
    auto apply_side = [&](VkBuf& W, VkBuf& X, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y) {
        if (no_q4_side || !W.out8 || !W.outidx || tin == 0u || out == 0u) return;
        if (p_q4_side_apply.pipe != VK_NULL_HANDLE) {
            cmd.barrier();
            PC_Side ps{tin, in, out, W.outK, W.outKpad, 0u};
            cmd.dispatch(p_q4_side_apply, {&X, W.outidx, W.out8, &Y, &b_side_dbg}, &ps, sizeof(ps),
                         (out + 127u) / 128u, tin, 1);
            return;
        }
        if (p_gather_cols.pipe == VK_NULL_HANDLE || p_quant_q8.pipe == VK_NULL_HANDLE ||
            p_matmul_q8.pipe == VK_NULL_HANDLE || p_add.pipe == VK_NULL_HANDLE) return;
        PC_Gather pg{tin, in, W.outK, W.outKpad};
        uint32_t n = tin * W.outKpad;
        cmd.dispatch(p_gather_cols, {&X, W.outidx, &b_side_x}, &pg, sizeof(pg), (n + 255u) / 256u, 1, 1);
        PC_QuantQ8 pq{tin, W.outKpad};
        uint32_t blocks = tin * (W.outKpad / 32u);
        cmd.dispatch(p_quant_q8, {&b_side_x, &b_side_xq}, &pq, sizeof(pq), (blocks + 3u) / 4u, 1, 1);
        PC_Matmul pm{tin, W.outKpad, out, 1.0f};
        cmd.dispatch(p_matmul_q8, {W.out8, &b_side_xq, &b_side_y}, &pm, sizeof(pm), out, tin, 1);
        PC_Add pa{tin * out};
        uint32_t n2 = tin * out;
        cmd.dispatch(p_add, {&Y, &b_side_y}, &pa, sizeof(pa), (n2 + 255u) / 256u, 1, 1);
    };
    auto mm_q8 = [&](VkBuf& W, VkBuf& X, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y,
                     float yscale = 1.0f, bool prequant = false, bool sync = true, bool gate_up = false,
                     bool is_up = false, VkBuf* q4_d_override = nullptr, VkBuf* q4_m_override = nullptr) {
        if (W.ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) {
            if ((in % 128u) != 0u) throw std::runtime_error("Q4 matmul requires IN % 128 == 0");
            if (!prequant) quant4(X, tin, in);
            VkBuf* q4d = q4_d_override ? q4_d_override : &b_xq4_data;
            VkBuf* q4m = q4_m_override ? q4_m_override : &b_xq4_meta;
            PC_Q4 pc{tin, in, out, yscale, (uint32_t)(W.q4_meta_off / 4), (uint32_t)(W.q4_meta_stride / 4), W.q4_tiled ? 1u : 0u};
            // IRIS_SPARSE_UP_GATE: ONLY at w.up (gate_up=true is shared by BOTH w.gate and
            // w.up callers — the explicit is_up flag is the trap guard), T==1 decode,
            // Q4_AFFINE_G128, no tensor dumps. Reads b_gate (written by the w.gate matvec
            // earlier in the same submit; caller inserts cmd.barrier() when active).
            if (is_up && sparse_up_gate && tin == 1u && in <= 10240u && dump_dir.empty() &&
                p_matmul_q4_sparse_up.pipe != VK_NULL_HANDLE && b_sparse_up_stats.buf != VK_NULL_HANDLE) {
                PC_Q4Sparse pcs{tin, in, out, yscale, (uint32_t)(W.q4_meta_off / 4),
                                (uint32_t)(W.q4_meta_stride / 4), W.q4_tiled ? 1u : 0u,
                                sparse_up_eps, sparse_up_eps > 0.0f ? 0u : 1u,
                                sparse_up_stats_on ? 1u : 0u};
                cmd.dispatch(p_matmul_q4_sparse_up,
                             {&W, &W, q4d, q4m, &Y, &b_gate, &b_sparse_up_stats},
                             &pcs, sizeof(pcs), (out + 7u) / 8u, tin, 1, sync);
                ++q4_ct_sparse_up;
                apply_side(W, X, tin, in, out, Y);
                return;
            }
            if (W.q4_tiled) {
                if (tin == 1u) {
                    if (!q4_scalar_tiled_ok) throw std::runtime_error("tiled Q4 scalar pipeline unavailable");
                    if (in > 10240u) throw std::runtime_error("tiled Q4 scalar matmul requires IN <= 10240");
                    cmd.dispatch(p_matmul_q4, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 7u) / 8u, tin, 1, sync);
                    ++q4_ct_scalar_t;
                    apply_side(W, X, tin, in, out, Y);
                    return;
                }
                if (tin <= 16u) {
                    // IRIS_FUSE_VERIFY_GATE_UP=1: BM=16 BN=32 prefetch verify GEMV/GEMM (halves BN ->
                    // 80 WGs instead of 40 for w.down on 12 CUs, cutting the 4th-wave idle tail).
                    // Gate/up keep their own route (gate_up=true).
                    if (fuse_verify_gate_up && q4_wmma16_pf_bn32_ok && f16_unpack_hw_ok && !gate_up) {
                        cmd.dispatch(p_matmul_q4_wmma16_pf_bn32, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 31u) / 32u, (tin + 15u) / 16u, 1, sync);
                        apply_side(W, X, tin, in, out, Y);
                        return;
                    }
                    bool use_pf = (!gate_up) && (tin <= 8u) && q4_tiled_pf_policy_auto && q4_wmma16_pf_tiled_ok;
                    if (use_pf) {
                        cmd.dispatch(p_matmul_q4_wmma16_pf, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 15u) / 16u, 1, sync);
                        ++q4_ct_pf_t;
                    } else if (q4_wmma16_tiled_ok) {
                        cmd.dispatch(p_matmul_q4_wmma16, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 15u) / 16u, 1, sync);
                        ++q4_ct_base_t;
                    } else if (q4_wmma_tiled_ok) {
                        cmd.dispatch(p_matmul_q4_wmma, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync);
                        ++q4_ct_bm128_t;
                    } else throw std::runtime_error("no tiled Q4 verify route available");
                    apply_side(W, X, tin, in, out, Y);
                    return;
                }
                if (q4_wmma64_bn128_ok && tin >= 17u && (out % 128u) == 0u) {
                    cmd.dispatch(p_matmul_q4_wmma64_bn128, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 127u) / 128u, (tin + 63u) / 64u, 1, sync);
                    ++q4_ct_bm64_bn128_t;
                    apply_side(W, X, tin, in, out, Y);
                    return;
                }
                if (tin <= 64u && q4_wmma64_ok) {
                    cmd.dispatch(p_matmul_q4_wmma64, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 63u) / 64u, 1, sync);
                    ++q4_ct_bm64_t;
                    apply_side(W, X, tin, in, out, Y);
                    return;
                }
                if (tin > 64u && q4_wmma_bk64_ok) {
                    PC_Q4 pcb = pc;
                    pcb.tiled = (q4_swizzle_group(in, 64u) << 8u) | (pc.tiled & 1u);
                    Pipeline& p64 = q4_wmma_bk64_ring_ok ? p_matmul_q4_wmma_bk64_ring : p_matmul_q4_wmma_bk64;
                    cmd.dispatch(p64, {&W, &W, q4d, q4m, &Y}, &pcb, sizeof(pcb), (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync);
                    ++q4_ct_bm128_bk64_t;
                    apply_side(W, X, tin, in, out, Y);
                    return;
                }
                if (tin > 64u && q4_wmma_bk32_ok) {
                    PC_Q4 pcb = pc;
                    pcb.tiled = (q4_swizzle_group(in, 64u) << 8u) | (pc.tiled & 1u);
                    cmd.dispatch(p_matmul_q4_wmma_bk32, {&W, &W, q4d, q4m, &Y}, &pcb, sizeof(pcb), (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync);
                    ++q4_ct_bm128_bk32_t;
                    apply_side(W, X, tin, in, out, Y);
                    return;
                }
                if (!q4_wmma_tiled_ok) throw std::runtime_error("tiled Q4 BM128 pipeline unavailable");
                cmd.dispatch(p_matmul_q4_wmma, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync);
                ++q4_ct_bm128_t;
                apply_side(W, X, tin, in, out, Y);
                return;
            }
            if (q4_tbatch_ok && tin >= 2u && tin <= 8u) {
                cmd.dispatch(p_matmul_q4_tbatch, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 31u) / 32u, 1, 1, sync); ++q4_ct_tbatch_r;
            } else if (q4_wmma16_pf_ok && tin >= 2u && tin <= 16u) {
                cmd.dispatch(p_matmul_q4_wmma16_pf, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 15u) / 16u, 1, sync); ++q4_ct_pf_r;
            } else if (q4_wmma16_bn128_ok && tin >= 2u && tin <= 16u) {
                cmd.dispatch(p_matmul_q4_wmma16_bn128, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 127u) / 128u, (tin + 15u) / 16u, 1, sync); ++q4_ct_bn128_r;
            } else if (q4_wmma16_ok && tin >= 2u && tin <= 16u) {
                cmd.dispatch(p_matmul_q4_wmma16, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 15u) / 16u, 1, sync); ++q4_ct_base_r;
            } else if (q4_wmma_ok && tin >= 2u && (out % 64u) == 0u) {
                if (tin >= 17u && tin <= 64u && q4_wmma64_ok) {
                    cmd.dispatch(p_matmul_q4_wmma64, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 63u) / 64u, 1, sync); ++q4_ct_bm64_r;
                } else if (tin > 64u && q4_wmma_bk64_ok) {
                    PC_Q4 pcb = pc;
                    pcb.tiled = (q4_swizzle_group(in, 64u) << 8u) | (pc.tiled & 1u);
                    Pipeline& p64 = q4_wmma_bk64_ring_ok ? p_matmul_q4_wmma_bk64_ring : p_matmul_q4_wmma_bk64;
                    cmd.dispatch(p64, {&W, &W, q4d, q4m, &Y}, &pcb, sizeof(pcb), (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync); ++q4_ct_bm128_bk64_r;
                } else if (tin > 64u && q4_wmma_bk32_ok) {
                    PC_Q4 pcb = pc;
                    pcb.tiled = (q4_swizzle_group(in, 64u) << 8u) | (pc.tiled & 1u);
                    cmd.dispatch(p_matmul_q4_wmma_bk32, {&W, &W, q4d, q4m, &Y}, &pcb, sizeof(pcb), (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync); ++q4_ct_bm128_bk32_r;
                } else {
                    cmd.dispatch(p_matmul_q4_wmma, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync); ++q4_ct_bm128_r;
                }
            } else {
                if ((in / 128u) > 80u) throw std::runtime_error("Q4 scalar decode matmul requires IN <= 10240");
                cmd.dispatch(p_matmul_q4, {&W, &W, q4d, q4m, &Y}, &pc, sizeof(pc), (out + 7u) / 8u, tin, 1, sync); ++q4_ct_scalar_r;
            }
            apply_side(W, X, tin, in, out, Y);
            return;
        }
        if (W.ir_dtype == (uint32_t)DType::Q3_AFFINE_G128) {
            // IRIS_FWHT_Q3 decode path (T=1 decode and any-T prefill rows via the same
            // scalar GEMV): weights are FWHT-rotated Q3_AFFINE_G128 52 B blocks; the
            // activation planes in b_xq4_data/b_xq4_meta were produced by
            // fwht_quantize_q4_act from the pre-FF normed vector (rotated, unrotated
            // values never reach these weights). Fail-closed: no silent fallback.
            if (!fwht_q3 || p_matmul_q3.pipe == VK_NULL_HANDLE)
                throw std::runtime_error("Q3 matmul requires IRIS_FWHT_Q3=1 with passing FWHT/Q3 selftests (fail-closed)");
            if ((in % 128u) != 0u) throw std::runtime_error("Q3 matmul requires IN % 128 == 0");
            if ((in / 128u) > 80u) throw std::runtime_error("Q3 scalar decode matmul requires IN <= 10240");
            if (!prequant) quant4f(X, tin, in);
            PC_Q3 pcq3{tin, in, out, yscale};
            cmd.dispatch(p_matmul_q3, {&W, &b_xq4_data, &b_xq4_meta, &Y}, &pcq3, sizeof(pcq3),
                         (out + 7u) / 8u, tin, 1, sync);
            ++q3_ct_decode;
            return;
        }
        if (W.ir_dtype != (uint32_t)DType::Q8_0)
            throw std::runtime_error("mm_q8 unexpected weight dtype");
        if ((in % Q8_BLOCK) != 0u)
            throw std::runtime_error("Q8 matmul requires IN % 32 == 0");
        if ((uint64_t)out * (uint64_t)(in / Q8_BLOCK) * 9ull > UINT32_MAX)
            throw std::runtime_error("Q8 matmul exceeds 32-bit word offset");
        uint32_t blocks = tin * (in / Q8_BLOCK);
        if (!prequant) quant(X, tin, in);
        if (!dump_dir.empty() && !dumped_xq && tin == 1 && in == 2560 && out == 2048) {
            dumped_xq = true;
            dump_raw(b_xq, (size_t)blocks * 9 * 4, "xq_first");
        }
        if (verify_decode_attn) {
            PC_Matmul pc{(uint32_t)tin, (uint32_t)in, (uint32_t)out, yscale};
            const bool off_ok = (uint64_t)out * (uint64_t)(in / 32u) * 9ull <= UINT32_MAX;
            const bool q8_sync = q8_wmma16_pf_ok ? sync : true;
            // IRIS_Q8_VERIFY_FAST=1 (opt-in, default OFF): register-prefetched hardware-unpack
            // WMMA16 covers T=1..16 (bit-exact vs scalar p_matmul_q8) and honors sibling sync=false.
            const bool can_wmma16_pf = wmma_ok && q8_wmma16_pf_ok && f16_unpack_hw_ok &&
                                       tin >= 1u && tin <= 16u && (in % 128u) == 0u && in <= 16384u && off_ok;
            // Fix DFlash verify slow path on mixed Q8/Q4 models (e.g. q4mix):
            // scalar p_matmul_q8 re-reads every Q8 weight `tin` times (8x at nmax=7).
            // Both q8_wmma16 (T=2..16, IN%128==0) and q8_tbatch (T=2..8, IN%32==0)
            // are self-tested bit-exact (mismatch=0, maxerr=0) vs scalar p_matmul_q8.
            // Override via IRIS_Q8_VERIFY_MODE=scalar|tbatch|wmma16 (default: wmma16).
            const bool can_wmma16 = wmma_ok && q8_wmma16_ok && tin >= 2u && tin <= 16u && (in % 128u) == 0u && in <= 16384u && off_ok;
            const bool can_tbatch = q8_tbatch_ok && tin >= 2u && tin <= 8u && (in % 32u) == 0u && in <= 16384u;
            if (can_wmma16_pf && q8_verify_mode == 1) {
                cmd.dispatch(p_matmul_q8_wmma16_pf, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                             (out + 63u) / 64u, (tin + 15u) / 16u, 1, q8_sync);
            } else if (q8_verify_mode == 1 && can_wmma16) {
                cmd.dispatch(p_matmul_q8_wmma16, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                             (out + 63u) / 64u, (tin + 15u) / 16u, 1, q8_sync);
            } else if (can_tbatch && (q8_verify_mode == 2 || q8_verify_mode == 1)) {
                cmd.dispatch(p_matmul_q8_tbatch, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                             (out + 7u) / 8u, 1, 1, q8_sync);
            } else if (q8_verify_mode == 2 && can_wmma16) {
                cmd.dispatch(p_matmul_q8_wmma16, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                             (out + 63u) / 64u, (tin + 15u) / 16u, 1, q8_sync);
            } else {
                cmd.dispatch(p_matmul_q8, {&W, &b_xq, &Y}, &pc, sizeof(pc), (uint32_t)out, (uint32_t)tin, 1, q8_sync);
            }
        } else {
            q8_gemm(cmd, W, tin, in, out, Y, yscale, q8_wmma16_pf_ok ? sync : true);
        }
    };
    auto store_kv_f16 = [&](VkBuf& src, VkBuf& dst, uint32_t elems, uint32_t dst_elem_off, bool sync = true) {
        if (batch_rows) {
            PC_KvStoreRows pc{};
            pc.T = (uint32_t)T;
            pc.NKV = (uint32_t)cfg.n_kv;
            pc.D = elems / ((uint32_t)T * (uint32_t)cfg.n_kv);
            pc.seq_stride = MAX_SEQ;
            for (int i = 0; i < T; ++i) { pc.pos[i] = (uint32_t)row_pos[i]; pc.slot[i] = (uint32_t)row_slot[i]; }
            uint32_t groups = (elems / 2u + 255u) / 256u;
            cmd.dispatch(p_kv_store_rows, {&src, &dst}, &pc, sizeof(pc), groups, 1, 1, sync);
            return;
        }
        PC_F32ToF16 pf{elems / 2, dst_elem_off / 2};
        uint32_t groups = (elems / 2 + 255) / 256;
        cmd.dispatch(p_f32_to_f16, {&src, &dst}, &pf, sizeof(pf), groups, 1, 1, sync);
    };
    auto mm_f32 = [&](VkBuf& W, VkBuf& X, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y, float yscale = 1.0f) {
        PC_Matmul pc{tin, in, out, yscale};
        if (!verify_decode_attn && tin >= 2 && (in % 32u) == 0u) {
            cmd.dispatch(p_matmul_f32_tiled, {&W, &X, &Y}, &pc, sizeof(pc), (out + 31) / 32, (tin + 127) / 128, 1);
        } else if (p_matmul_f32_tbatch.pipe != VK_NULL_HANDLE && tin >= 1 && tin <= 8) {
            cmd.dispatch(p_matmul_f32_tbatch, {&W, &X, &Y}, &pc, sizeof(pc), out, 1, 1);
        } else {
            cmd.dispatch(p_matmul_f32, {&W, &X, &Y}, &pc, sizeof(pc), out, tin, 1);
        }
    };
    auto rms = [&](VkBuf& X, VkBuf& Y, uint32_t rows, uint32_t h, VkBuf& W, bool has_w, bool sync = true) {
        PC_RmsNorm pc{rows, h, cfg.rms_eps, has_w ? 1u : 0u};
        cmd.dispatch(p_rmsnorm, {&X, &Y, &W}, &pc, sizeof(pc), rows, 1, 1, sync);
    };
    auto rope = [&](VkBuf& X, uint32_t nh, uint32_t d, uint32_t rope_angles, float base, bool sync = true) {
        if (rope_angles == 0u) return;
        if (batch_rows) {
            PC_RopeRows pc{};
            pc.T = (uint32_t)T; pc.NH = nh; pc.D = d; pc.rope_angles = rope_angles; pc.base = base;
            for (int i = 0; i < T; ++i) pc.pos[i] = (uint32_t)row_pos[i];
            uint32_t threads = (uint32_t)T * nh * rope_angles;
            uint32_t groups = (threads + 63) / 64;
            cmd.dispatch(p_rope_rows, {&X}, &pc, sizeof(pc), groups, 1, 1, sync);
            return;
        }
        PC_Rope pc{(uint32_t)cur_T, nh, d, rope_angles, base, (uint32_t)cur_pos0};
        uint32_t threads = (uint32_t)cur_T * nh * rope_angles;
        uint32_t groups = (threads + 63) / 64;
        cmd.dispatch(p_rope, {&X}, &pc, sizeof(pc), groups, 1, 1, sync);
    };
    auto gelu_mul = [&](VkBuf& A, VkBuf& B, VkBuf& Y, uint32_t n) {
        PC_Gelu pc{n};
        uint32_t groups = (n + 255) / 256;
        cmd.dispatch(p_gelu_mul, {&A, &B, &Y, &b_gelu_table}, &pc, sizeof(pc), groups, 1, 1);
    };
    auto add_inplace = [&](VkBuf& A, VkBuf& B, uint32_t n) {
        PC_Add pc{n};
        uint32_t groups = (n + 255) / 256;
        cmd.dispatch(p_add, {&A, &B}, &pc, sizeof(pc), groups, 1, 1);
    };

    // ---- embeddings ----
    // IRIS_FAST_PHASE_GATE=1: on decode-exact DFlash verify (T<=16) the prefill
    // fusion/barrier bundle hurts; suppress it for that phase only. Local shadows
    // only (Model members are never mutated), so large-T prefill is unchanged.
    // IRIS_FAST_FORCE_SMALL=1 forces the gate off.
    const bool phase_gate = env_on("IRIS_FAST_PHASE_GATE") && !env_on("IRIS_FAST_FORCE_SMALL");
    const bool verify_small = phase_gate && verify_decode_attn && T <= 16 && !verify_fuse;
    // Online V3 softmax is non-bit-exact once a row spans >1 K tile. On the small-T
    // DFlash prompt prefill phase (T<=256, prefill call without verify_decode_attn) the
    // IRIS_FAST=1 preset's fa2_online_v3 changes the greedy trajectory / draft
    // acceptance (43.54 vs 52.03 t/s); keep two-pass FA2 there. Large-T prefill
    // (e.g. 4096 tokens ~890 t/s) keeps IRIS_FAST fully active.
    const bool fa2_prefill_off = phase_gate && dflash_enabled && !verify_decode_attn && T <= 256;
    const bool fa2_online_now = fa2_online && !fa2_prefill_off;
    const bool fa2_v3_now = fa2_online_v3 && !fa2_prefill_off;
    const bool fast_sync = fast_barriers && dump_dir.empty() && !verify_small && !batch_rows;
    const bool can_elide = prefill_kv_share_elide && !verify_decode_attn && !batch_rows &&
                           dump_dir.empty() && prefill_tail_rows >= 0 && prefill_tail_rows < T &&
                           cfg.first_shared > 0 && cfg.first_shared < cfg.n_layers;
    static const std::vector<int> def_taps = {6, 12, 18, 24, 36};
    const std::vector<int>& tl_ref = draft ? draft->target_layers : def_taps;
    int max_dflash_tap = -1;
    if (dflash_enabled) {
        for (int t_l : tl_ref) if (t_l > max_dflash_tap) max_dflash_tap = t_l;
    }
    int draft_keep = T;
    int draft_shift = 0;
    if (can_elide && dflash_enabled) {
        // SWA pruning in layers [first_shared, max_dflash_tap) is only sound when
        // prefix_reuse_enabled is false: with prefix reuse, a later shorter request
        // can reuse target KV at an earlier prefix whose draft_kv window would extend
        // before [P_old - swa, P_old) and read unpopulated draft KV.
        const bool all_draft_swa = draft && draft->sliding_window > 0 &&
                                   std::all_of(draft->swa_pattern.begin(), draft->swa_pattern.end(),
                                               [](bool b) { return b; });
        const bool allow_swa_prune = (!prefix_reuse_enabled || prefix_lazy_draft_kv) &&
                                     all_draft_swa && b_draft_fcin.buf != VK_NULL_HANDLE &&
                                     total_prompt_len >= pos0 + T;
        if (allow_swa_prune) {
            int win_start = std::max(0, total_prompt_len - draft->sliding_window);
            int keep_from = std::max(pos0, win_start);
            int k = (pos0 + T) - keep_from;
            if (k < 0) k = 0;
            if (k > T) k = T;
            draft_keep = k;
        }
    }
    const bool approx_tap36_now = prefill_dflash_approx_tap36 && can_elide && dflash_enabled &&
                                  max_dflash_tap > cfg.first_shared &&
                                  b_dflash_feats.buf != VK_NULL_HANDLE;
    const int target_at_first_shared = can_elide
        ? ((dflash_enabled && !approx_tap36_now) ? std::max(prefill_tail_rows, draft_keep) : prefill_tail_rows)
        : T;
    int ple_main_layers = (int)NL;
    if (can_elide) {
        if (!dflash_enabled || approx_tap36_now || max_dflash_tap <= cfg.first_shared || target_at_first_shared == 0) {
            ple_main_layers = cfg.first_shared;
        } else if (max_dflash_tap < (int)NL) {
            ple_main_layers = max_dflash_tap;
        }
    }
    const bool ple_elide_now = can_elide && (ple_main_layers < (int)NL);
    const uint32_t VPLE_main = (uint32_t)ple_main_layers * (uint32_t)cfg.ple_dim;
    uint32_t cur_ple_stride = ple_elide_now ? VPLE_main : VPLE;
    {
        float escale = std::sqrt((float)cfg.hidden);
        if (top.embed->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) {
            PC_EmbedQ4 pcq{(uint32_t)T, H, escale, (uint32_t)(top.embed->q4_meta_off / 4),
                           (uint32_t)(top.embed->q4_meta_stride / 4), top.embed->q4_tiled ? 1u : 0u};
            cmd.dispatch(p_embed_q4, {top.embed, top.embed, &b_ids, &b_x}, &pcq, sizeof(pcq), T, 1, 1, !fast_sync);
            if (top.embed->q4_tiled) ++q4_ct_embed_t; else ++q4_ct_embed_r;
        } else if (top.embed->ir_dtype == (uint32_t)DType::Q8_0) {
            if ((H % Q8_BLOCK) != 0u)
                throw std::runtime_error("Q8 embed table requires hidden % 32 == 0");
            PC_Embed pc{(uint32_t)T, H, escale};
            cmd.dispatch(p_embed, {top.embed, &b_ids, &b_x}, &pc, sizeof(pc), T, 1, 1, !fast_sync);
        } else {
            throw std::runtime_error("embed table must be Q8_0 or Q4_AFFINE_G128");
        }
        if (top.ple_embed->ir_dtype != (uint32_t)DType::Q8_0)
            throw std::runtime_error("PLE embed gather currently requires Q8 weights");
        if ((VPLE % Q8_BLOCK) != 0u)
            throw std::runtime_error("PLE embed table requires n_layers * ple_dim % 32 == 0");
        PC_Embed pcp{(uint32_t)T, VPLE, std::sqrt((float)cfg.ple_dim)};
        // PLE token gather only reads b_ids and writes b_ple_token; under fast_sync the
        // token-embed dispatch above runs without an intermediate barrier and this
        // sync=true dispatch publishes both b_x and b_ple_token before PLE proj reads b_x.
        cmd.dispatch(p_embed, {top.ple_embed, &b_ids, &b_ple_token}, &pcp, sizeof(pcp), T, 1, 1);
        const float ple_scale = 1.0f / std::sqrt((float)cfg.hidden);
        auto run_ple_proj = [&](VkBuf& X_in, uint32_t tin, uint32_t out_dim, VkBuf& Y_out) {
            // Precedence: Q4 (IRIS_PLE_PROJ_Q4) > Q8 (IRIS_PLE_PROJ_Q8) > F32 WMMA (IRIS_PLE_WMMA) > F32 tiled.
            if (top.ple_model_proj->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) {
                if (!env_on("IRIS_PLE_PROJ_Q4"))
                    throw std::runtime_error("per_layer_model_projection is Q4_AFFINE_G128; set IRIS_PLE_PROJ_Q4=1 (opt-in) or use an F32-PLE model");
                mm_q8(*top.ple_model_proj, X_in, tin, H, out_dim, Y_out, ple_scale);
            } else if (top.ple_model_proj->ir_dtype == (uint32_t)DType::Q8_0) {
                mm_q8(*top.ple_model_proj, X_in, tin, H, out_dim, Y_out, ple_scale);
            } else if (top.ple_model_proj->ir_dtype != (uint32_t)DType::F32) {
                throw std::runtime_error("per_layer_model_projection must be F32, Q8_0, or Q4_AFFINE_G128");
            } else if (ple_wmma_ok && wmma_ok && !env_on("IRIS_NO_WMMA") && tin >= 16u &&
                       (H % 16u) == 0u && (out_dim % 16u) == 0u) {
                PC_Matmul pcpw{tin, H, out_dim, ple_scale};
                // Persistent-grid dispatch (12 WGs = 12 CUs on 780M), capped by tile count.
                uint32_t ntiles = ((out_dim + 127u) / 128u) * ((tin + 255u) / 256u);
                uint32_t wgs = ntiles < 12u ? ntiles : 12u;
                cmd.dispatch(p_matmul_f32_wmma_f16, {top.ple_model_proj, &X_in, &Y_out}, &pcpw, sizeof(pcpw),
                             wgs, 1, 1);
            } else {
                mm_f32(*top.ple_model_proj, X_in, tin, H, out_dim, Y_out, ple_scale);
            }
        };
        // Stage 0: all T rows for layers [0, ple_main_layers).
        run_ple_proj(b_x, (uint32_t)T, cur_ple_stride, b_ple_proj);
        rms(b_ple_proj, b_ple_tmp, (uint32_t)T * (uint32_t)ple_main_layers, cfg.ple_dim, *top.ple_proj_norm, true);
        {
            uint32_t n_main = (uint32_t)T * cur_ple_stride;
            PC_Combine pcc{n_main, 0.7071067811865476f, cur_ple_stride, VPLE, 0u};
            cmd.dispatch(p_ple_combine, {&b_ple_tmp, &b_ple_token, &b_ple}, &pcc, sizeof(pcc),
                         (n_main + 255u) / 256u, 1, 1);
        }
        // Stage 1 (only under H1 PLE elision when prefill_tail_rows > 0): precompute full
        // [prefill_tail_rows, VPLE] PLE for the surviving tail rows into b_ple_proj (unused
        // inside the layer loop) and swap into b_ple when compacting at layer ple_main_layers.
        if (ple_elide_now && prefill_tail_rows > 0) {
            const uint32_t t_tail = (uint32_t)prefill_tail_rows;
            const uint32_t tail_row0 = (uint32_t)(T - prefill_tail_rows);
            cmd.copy_buf(b_x, b_tmp, (uint64_t)tail_row0 * (uint64_t)H * 4ull, 0,
                         (uint64_t)t_tail * (uint64_t)H * 4ull);
            run_ple_proj(b_tmp, t_tail, VPLE, b_ple_proj);
            rms(b_ple_proj, b_ple_tmp, t_tail * NL, cfg.ple_dim, *top.ple_proj_norm, true);
            uint32_t n_tail = t_tail * VPLE;
            PC_Combine pct{n_tail, 0.7071067811865476f, VPLE, VPLE, tail_row0 * VPLE};
            cmd.dispatch(p_ple_combine, {&b_ple_tmp, &b_ple_token, &b_ple_proj}, &pct, sizeof(pct),
                         (n_tail + 255u) / 256u, 1, 1);
        }
    }
    dump(b_x, (size_t)T * H, "inp_scaled");
    dump(b_ple, (size_t)T * VPLE, "ple_combined");

    // ---- layers ----
    // Runtime MAX_T > 512 multiplies each layer's GPU work; scale the opt-in
    // IRIS_PREFILL_FLUSH_STRIDE so one command buffer keeps a bounded layer-token
    // budget (same as T=512 * stride) and cannot trip the ~2s amdgpu job timeout.
    // Default MAX_T=512 behavior is unchanged.
    int eff_flush_stride = prefill_flush_stride;
    if (T > 512 && eff_flush_stride > 1) {
        int64_t cap = ((int64_t)eff_flush_stride * 512) / (int64_t)T;
        if (cap < 1) cap = 1;
        if (cap < eff_flush_stride) eff_flush_stride = (int)cap;
    }
    if (eff_flush_stride != prefill_flush_stride)
        std::fprintf(stderr, "IRIS_PREFILL_FLUSH_STRIDE=%d scaled to %d for T=%d (amdgpu submission cap)\n",
                     prefill_flush_stride, eff_flush_stride, T);
    bool preattn_quant_ready = false;
    bool preattn_q8_quant_ready = false;
    auto compact_active_rows = [&](int new_T, bool also_compact_dflash) {
        if (new_T >= cur_T) return;
        if (new_T <= 0) {
            cur_T = 0;
            elided_all = true;
            preattn_quant_ready = false;
            preattn_q8_quant_ready = false;
            return;
        }
        const int shift = cur_T - new_T;
        const uint64_t x_bytes = (uint64_t)new_T * (uint64_t)H * 4ull;
        const uint64_t x_src = (uint64_t)shift * (uint64_t)H * 4ull;
        cmd.copy_buf(b_x, b_tmp, x_src, 0, x_bytes);
        cmd.copy_buf(b_tmp, b_x, 0, 0, x_bytes);
        const uint64_t ple_bytes = (uint64_t)new_T * (uint64_t)cur_ple_stride * 4ull;
        const uint64_t ple_src = (uint64_t)shift * (uint64_t)cur_ple_stride * 4ull;
        cmd.copy_buf(b_ple, b_ple_tmp, ple_src, 0, ple_bytes);
        cmd.copy_buf(b_ple_tmp, b_ple, 0, 0, ple_bytes);
        if (also_compact_dflash && dflash_enabled && b_dflash_feats.buf != VK_NULL_HANDLE &&
            b_draft_fcin.buf != VK_NULL_HANDLE) {
            const uint64_t row_bytes = (uint64_t)tl_ref.size() * (uint64_t)H * 4ull;
            const uint64_t f_bytes = (uint64_t)new_T * row_bytes;
            const uint64_t f_src = (uint64_t)shift * row_bytes;
            cmd.copy_buf(b_dflash_feats, b_draft_fcin, f_src, 0, f_bytes);
            cmd.copy_buf(b_draft_fcin, b_dflash_feats, 0, 0, f_bytes);
            draft_shift += shift;
        }
        cur_pos0 += shift;
        cur_row_base += shift;
        cur_T = new_T;
        preattn_quant_ready = false;
        preattn_q8_quant_ready = false;
    };
    for (int i = 0; i < cfg.n_layers; ++i) {
        if (dflash_enabled && !(can_elide && draft_keep == 0)) {
            const uint32_t cap_row_off = (uint32_t)(cur_row_base - draft_shift);
            for (size_t k = 0; k < tl_ref.size(); ++k) {
                if (tl_ref[k] == i) {
                    PC_DflashCapture pc{(uint32_t)(cur_T * H), H, (uint32_t)k, (uint32_t)tl_ref.size(), cap_row_off};
                    cmd.dispatch(p_dflash_capture, {&b_x, &b_dflash_feats}, &pc, sizeof(pc),
                                 (uint32_t)((cur_T * H + 255) / 256), 1, 1);
                }
            }
        }
        if (can_elide && i == cfg.first_shared) {
            if (approx_tap36_now) {
                // H6: populate tap slots > first_shared for all T rows with layer-first_shared
                // hidden state (sound even with prefix_reuse), then compact to prefill_tail_rows
                // without shifting b_dflash_feats. The surviving tail rows overwrite their exact
                // tap>first_shared slot at row_off = cur_row_base when the loop reaches that layer.
                if (draft_keep > 0) {
                    for (size_t k = 0; k < tl_ref.size(); ++k) {
                        if (tl_ref[k] > cfg.first_shared) {
                            PC_DflashCapture pc{(uint32_t)(cur_T * H), H, (uint32_t)k, (uint32_t)tl_ref.size(), 0u};
                            cmd.dispatch(p_dflash_capture, {&b_x, &b_dflash_feats}, &pc, sizeof(pc),
                                         (uint32_t)((cur_T * H + 255) / 256), 1, 1);
                        }
                    }
                }
                compact_active_rows(prefill_tail_rows, false);
                if (elided_all) break;
                if (ple_elide_now && ple_main_layers == cfg.first_shared) {
                    cmd.copy_buf(b_ple_proj, b_ple, 0, 0, (uint64_t)cur_T * (uint64_t)VPLE * 4ull);
                    cur_ple_stride = VPLE;
                }
            } else if (!dflash_enabled || max_dflash_tap <= cfg.first_shared) {
                compact_active_rows(prefill_tail_rows, false);
                if (elided_all) break;
                if (ple_elide_now && ple_main_layers == cfg.first_shared) {
                    cmd.copy_buf(b_ple_proj, b_ple, 0, 0, (uint64_t)cur_T * (uint64_t)VPLE * 4ull);
                    cur_ple_stride = VPLE;
                }
            } else if (target_at_first_shared < cur_T) {
                compact_active_rows(target_at_first_shared, true);
                if (elided_all) break;
            }
        } else if (can_elide && dflash_enabled && !approx_tap36_now && max_dflash_tap > cfg.first_shared && i == max_dflash_tap) {
            if (prefill_tail_rows < cur_T) {
                compact_active_rows(prefill_tail_rows, false);
                if (elided_all) break;
            }
            if (ple_elide_now && ple_main_layers == max_dflash_tap && !elided_all) {
                cmd.copy_buf(b_ple_proj, b_ple, 0, 0, (uint64_t)cur_T * (uint64_t)VPLE * 4ull);
                cur_ple_stride = VPLE;
            }
        }
        LayerW& w = layers[i];
        const uint32_t D = w.D;
        const bool full = cfg.layer_types[i] == 1;
        const int src = (cfg.kv_src[i] >= 0) ? cfg.kv_src[i] : i;
        const uint32_t seq = (uint32_t)(pos0 + T);
        const bool fuse_norm_layer = fuse_norm_add && (dump_dir.empty() || i != dump_layer);

        // attention input norm (+ Q4/Q8 activation quantize)
        if (preattn_q8_quant_ready) {
            preattn_q8_quant_ready = false;
        } else if (preattn_quant_ready) {
            // Pre-attn RMSNorm + Q4 planes were already produced at the end of layer i-1 by
            // add_scale_rmsnorm_quant_q4; b_tmp (write_yn) holds the normalized f32 input for
            // out8 side-planes when needed. DFlash taps only read b_x, so b_xq4 is intact.
            preattn_quant_ready = false;
        } else {
            const bool kv_active = (cfg.kv_src[i] < 0);
            auto is4 = [&](VkBuf* b) { return b && b->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128; };
            auto is8 = [&](VkBuf* b) { return b && b->ir_dtype == (uint32_t)DType::Q8_0; };
            bool need8 = is8(w.q_proj) || (kv_active && (is8(w.k_proj) || is8(w.v_proj)));
            bool need4 = is4(w.q_proj) || (kv_active && (is4(w.k_proj) || is4(w.v_proj)));
            const bool fuse_pre = fuse_preattn_quant && H <= 4096u && (H % 128u) == 0u &&
                                  (dump_dir.empty() || i != dump_layer) && !need8 && need4 &&
                                  !verify_small;
            const bool fuse_pre8 = q8_wmma16_pf_ok && rmsnorm_quant_q8_ok && H <= 4096u && (H % 32u) == 0u &&
                                   dump_dir.empty() && need8 && !need4 && !verify_small;
            if (fuse_pre) {
                uint32_t write_y = (!no_q4_side &&
                    ((w.q_proj && w.q_proj->out8) ||
                     (kv_active && ((w.k_proj && w.k_proj->out8) || (w.v_proj && w.v_proj->out8))))) ? 1u : 0u;
                PC_RmsQuantQ4 pq{(uint32_t)cur_T, H, cfg.rms_eps, write_y};
                cmd.dispatch(p_rmsnorm_quant_q4, {&b_x, w.attn_norm, &b_xq4_data, &b_xq4_meta, &b_tmp},
                             &pq, sizeof(pq), (uint32_t)cur_T, 1, 1);
            } else if (fuse_pre8) {
                PC_RmsQuantQ8 pq8{(uint32_t)cur_T, H, cfg.rms_eps};
                cmd.dispatch(p_rmsnorm_quant_q8, {&b_x, w.attn_norm, &b_xq},
                             &pq8, sizeof(pq8), (uint32_t)cur_T, 1, 1);
            } else {
                rms(b_x, b_tmp, (uint32_t)cur_T, H, *w.attn_norm, true);
                if (i == dump_layer) dump(b_tmp, (size_t)cur_T * H, "attn_norm_" + std::to_string(i));
                if (need8) quant(b_tmp, (uint32_t)cur_T, H);
                if (need4) quant4(b_tmp, (uint32_t)cur_T, H);
            }
        }
        // Q/K/V projections overlap: all read the same quantized input, write distinct buffers.
        const bool kv_active = (cfg.kv_src[i] < 0);
        const bool l23_cut_here = prefill_l23_cut && can_elide &&
                                  (!approx_tap36_now || (draft_keep == 0 && prefill_tail_rows == 0)) &&
                                  kv_active && (i == cfg.first_shared - 1) &&
                                  (target_at_first_shared < cur_T);
        const uint32_t ro_angles = full
            ? std::min<uint32_t>(D / 2u, (uint32_t)(cfg.partial_rotary * D / 2.0f))
            : D / 2u;
        const float ro_base = full ? cfg.rope_theta_full : cfg.rope_theta_sliding;
        const bool fuse_qkv_now = fuse_qkv_norm_rope && qkv_norm_rope_ok && dump_dir.empty() &&
                                  (D == 256u || D == 512u) && ro_angles <= 256u && !verify_small && !batch_rows;
        if (l23_cut_here) {
            // E1 (IRIS_PREFILL_L23_CUT=1): Layer first_shared-1 (layer 23, full D=512) is the last
            // own-KV layer. Write K/V for all cur_T rows first, then immediately compact active rows
            // to target_at_first_shared (breaking out when 0), and compute Q only on surviving rows.
            mm_q8(*w.k_proj, b_tmp, (uint32_t)cur_T, H, cfg.n_kv * D, b_k, 1.0f, true, false);
            mm_q8(*w.v_proj, b_tmp, (uint32_t)cur_T, H, cfg.n_kv * D, b_v, 1.0f, true, true);
            if (fuse_qkv_now) {
                const uint32_t dst_off = (uint32_t)(((uint64_t)kv_row_off_slot + (uint64_t)cur_pos0) * (uint64_t)cfg.n_kv * (uint64_t)(D >> 1u));
                PC_QkvNormRope pck{(uint32_t)cur_T, (uint32_t)cfg.n_kv, D, cfg.rms_eps, 1u, ro_angles, ro_base,
                                   (uint32_t)cur_pos0, 0u, 1u, dst_off};
                PC_QkvNormRope pcv{(uint32_t)cur_T, (uint32_t)cfg.n_kv, D, cfg.rms_eps, 0u, 0u, ro_base,
                                   (uint32_t)cur_pos0, 0u, 1u, dst_off};
                cmd.dispatch(p_qkv_norm_rope_kv16, {&b_k, w.k_norm, &kv_k[i]}, &pck, sizeof(pck),
                             (uint32_t)cur_T * (uint32_t)cfg.n_kv, 1, 1, !fast_sync);
                cmd.dispatch(p_qkv_norm_rope_kv16, {&b_v, w.k_norm, &kv_v[i]}, &pcv, sizeof(pcv),
                             (uint32_t)cur_T * (uint32_t)cfg.n_kv, 1, 1, true);
            } else {
                if (fuse_norm_add || fast_draft_norm) {
                    rms(b_k, b_k, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, true, !fast_sync);
                    rms(b_v, b_v, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, false, true);
                } else {
                    rms(b_k, b_tmp2, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, true);
                    cmd.copy_buf(b_tmp2, b_k, 0, 0, (uint64_t)cur_T * cfg.n_kv * D * 4);
                    rms(b_v, b_tmp2, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, false);
                    cmd.copy_buf(b_tmp2, b_v, 0, 0, (uint64_t)cur_T * cfg.n_kv * D * 4);
                }
                rope(b_k, cfg.n_kv, D, ro_angles, ro_base, true);
                uint32_t kv_elems = (uint32_t)cur_T * cfg.n_kv * D;
                const uint32_t kv_dst_off = (uint32_t)(((uint64_t)kv_row_off_slot + (uint64_t)cur_pos0) * (uint64_t)cfg.n_kv * (uint64_t)D);
                store_kv_f16(b_k, kv_k[i], kv_elems, kv_dst_off, !fast_sync);
                store_kv_f16(b_v, kv_v[i], kv_elems, kv_dst_off, true);
            }
            compact_active_rows(target_at_first_shared, dflash_enabled);
            if (elided_all) break;
            // Re-run pre-attention norm + quant + q_proj + q_norm + rope on the compacted rows only.
            auto qis4 = w.q_proj && w.q_proj->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128;
            auto qis8 = w.q_proj && w.q_proj->ir_dtype == (uint32_t)DType::Q8_0;
            const bool fuse_q_pre = fuse_preattn_quant && H <= 4096u && (H % 128u) == 0u &&
                                    !qis8 && qis4 && !verify_small;
            const bool fuse_q_pre8 = q8_wmma16_pf_ok && rmsnorm_quant_q8_ok && H <= 4096u && (H % 32u) == 0u &&
                                     dump_dir.empty() && qis8 && !qis4 && !verify_small;
            if (fuse_q_pre) {
                uint32_t write_y = (!no_q4_side && w.q_proj && w.q_proj->out8) ? 1u : 0u;
                PC_RmsQuantQ4 pq{(uint32_t)cur_T, H, cfg.rms_eps, write_y};
                cmd.dispatch(p_rmsnorm_quant_q4, {&b_x, w.attn_norm, &b_xq4_data, &b_xq4_meta, &b_tmp},
                             &pq, sizeof(pq), (uint32_t)cur_T, 1, 1);
            } else if (fuse_q_pre8) {
                PC_RmsQuantQ8 pq8{(uint32_t)cur_T, H, cfg.rms_eps};
                cmd.dispatch(p_rmsnorm_quant_q8, {&b_x, w.attn_norm, &b_xq},
                             &pq8, sizeof(pq8), (uint32_t)cur_T, 1, 1);
            } else {
                rms(b_x, b_tmp, (uint32_t)cur_T, H, *w.attn_norm, true);
                if (qis8) quant(b_tmp, (uint32_t)cur_T, H);
                if (qis4) quant4(b_tmp, (uint32_t)cur_T, H);
            }
            mm_q8(*w.q_proj, b_tmp, (uint32_t)cur_T, H, cfg.n_heads * D, b_q, 1.0f, true, true);
            if (fuse_qkv_now) {
                PC_QkvNormRope pcq{(uint32_t)cur_T, (uint32_t)cfg.n_heads, D, cfg.rms_eps, 1u, ro_angles, ro_base,
                                   (uint32_t)cur_pos0, 1u, 0u, 0u};
                cmd.dispatch(p_qkv_norm_rope_kv16, {&b_q, w.q_norm, &b_q}, &pcq, sizeof(pcq),
                             (uint32_t)cur_T * (uint32_t)cfg.n_heads, 1, 1, true);
            } else {
                if (fuse_norm_add || fast_draft_norm) {
                    rms(b_q, b_q, (uint32_t)(cur_T * cfg.n_heads), D, *w.q_norm, true);
                } else {
                    rms(b_q, b_tmp2, (uint32_t)(cur_T * cfg.n_heads), D, *w.q_norm, true);
                    cmd.copy_buf(b_tmp2, b_q, 0, 0, (uint64_t)cur_T * cfg.n_heads * D * 4);
                }
                rope(b_q, cfg.n_heads, D, ro_angles, ro_base, true);
            }
        } else {
        mm_q8(*w.q_proj, b_tmp, (uint32_t)cur_T, H, cfg.n_heads * D, b_q, 1.0f, true, false);
        if (kv_active) {
            mm_q8(*w.k_proj, b_tmp, (uint32_t)cur_T, H, cfg.n_kv * D, b_k, 1.0f, true, false);
            mm_q8(*w.v_proj, b_tmp, (uint32_t)cur_T, H, cfg.n_kv * D, b_v, 1.0f, true, true);
        } else {
            cmd.barrier();
        }
        if (i == dump_layer) dump(b_q, (size_t)cur_T * cfg.n_heads * D, "qcur_" + std::to_string(i));
        if (fuse_qkv_now) {
            // Fused QKV norm+rope(+KV f16 store): 3 concurrent dispatches on disjoint
            // buffers ({b_q}, {b_k -> kv_k[i]}, {b_v -> kv_v[i]}) with a single barrier.
            // No downstream attention path reads b_k/b_v after this (all read kv_k/kv_v).
            auto qkv_nr = [&](VkBuf& X, VkBuf& Wb, uint32_t nh, uint32_t has_w, uint32_t rope_angles,
                              uint32_t write_x, uint32_t write_kv16, VkBuf& KV, uint32_t dst_word_off,
                              bool sync) {
                PC_QkvNormRope pc{(uint32_t)cur_T, nh, D, cfg.rms_eps, has_w, rope_angles, ro_base,
                                  (uint32_t)cur_pos0, write_x, write_kv16, dst_word_off};
                cmd.dispatch(p_qkv_norm_rope_kv16, {&X, &Wb, &KV}, &pc, sizeof(pc),
                             (uint32_t)cur_T * nh, 1, 1, sync);
            };
            if (kv_active) {
                const uint32_t dst_off = (uint32_t)(((uint64_t)kv_row_off_slot + (uint64_t)cur_pos0) * (uint64_t)cfg.n_kv * (uint64_t)(D >> 1u));
                qkv_nr(b_q, *w.q_norm, (uint32_t)cfg.n_heads, 1u, ro_angles, 1u, 0u, b_q, 0u, !fast_sync);
                qkv_nr(b_k, *w.k_norm, (uint32_t)cfg.n_kv, 1u, ro_angles, 0u, 1u, kv_k[i], dst_off, !fast_sync);
                qkv_nr(b_v, *w.k_norm, (uint32_t)cfg.n_kv, 0u, 0u, 0u, 1u, kv_v[i], dst_off, true);
            } else {
                qkv_nr(b_q, *w.q_norm, (uint32_t)cfg.n_heads, 1u, ro_angles, 1u, 0u, b_q, 0u, true);
            }
        } else if (fast_sync && kv_active && (fuse_norm_add || fast_draft_norm)) {
            rms(b_q, b_q, (uint32_t)(cur_T * cfg.n_heads), D, *w.q_norm, true, false);
            rms(b_k, b_k, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, true, false);
            rms(b_v, b_v, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, false, true);
            rope(b_q, cfg.n_heads, D, full ? (uint32_t)(cfg.partial_rotary * D / 2.0f) : D / 2, full ? cfg.rope_theta_full : cfg.rope_theta_sliding, false);
            rope(b_k, cfg.n_kv, D, full ? (uint32_t)(cfg.partial_rotary * D / 2.0f) : D / 2, full ? cfg.rope_theta_full : cfg.rope_theta_sliding, true);
            uint32_t kv_elems = (uint32_t)cur_T * cfg.n_kv * D;
            const uint32_t kv_dst_off = (uint32_t)(((uint64_t)kv_row_off_slot + (uint64_t)cur_pos0) * (uint64_t)cfg.n_kv * (uint64_t)D);
            store_kv_f16(b_k, kv_k[i], kv_elems, kv_dst_off, false);
            store_kv_f16(b_v, kv_v[i], kv_elems, kv_dst_off, true);
        } else {
            if (fuse_norm_add || fast_draft_norm) {
                rms(b_q, b_q, (uint32_t)(cur_T * cfg.n_heads), D, *w.q_norm, true);
            } else {
                rms(b_q, b_tmp2, (uint32_t)(cur_T * cfg.n_heads), D, *w.q_norm, true);
                cmd.copy_buf(b_tmp2, b_q, 0, 0, (uint64_t)cur_T * cfg.n_heads * D * 4);
            }
            if (i == dump_layer) dump(b_q, (size_t)cur_T * cfg.n_heads * D, "qcur_normed_" + std::to_string(i));
            rope(b_q, cfg.n_heads, D, full ? (uint32_t)(cfg.partial_rotary * D / 2.0f) : D / 2, full ? cfg.rope_theta_full : cfg.rope_theta_sliding);
            if (i == dump_layer) dump(b_q, (size_t)cur_T * cfg.n_heads * D, "qcur_pos_" + std::to_string(i));

            if (kv_active) {
                if (i == dump_layer) dump(b_k, (size_t)cur_T * cfg.n_kv * D, "kcur_" + std::to_string(i));
                if (fuse_norm_add || fast_draft_norm) {
                    rms(b_k, b_k, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, true);
                } else {
                    rms(b_k, b_tmp2, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, true);
                    cmd.copy_buf(b_tmp2, b_k, 0, 0, (uint64_t)cur_T * cfg.n_kv * D * 4);
                }
                if (i == dump_layer) dump(b_k, (size_t)cur_T * cfg.n_kv * D, "kcur_normed_" + std::to_string(i));
                rope(b_k, cfg.n_kv, D, full ? (uint32_t)(cfg.partial_rotary * D / 2.0f) : D / 2, full ? cfg.rope_theta_full : cfg.rope_theta_sliding);
                if (i == dump_layer) dump(b_k, (size_t)cur_T * cfg.n_kv * D, "kcur_pos_" + std::to_string(i));
                // V (v_norm has no weight)
                if (i == dump_layer) dump(b_v, (size_t)cur_T * cfg.n_kv * D, "vcur_" + std::to_string(i));
                if (fuse_norm_add || fast_draft_norm) {
                    rms(b_v, b_v, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, false);
                    if (i == dump_layer) dump(b_v, (size_t)cur_T * cfg.n_kv * D, "vcur_normed_" + std::to_string(i));
                } else {
                    rms(b_v, b_tmp2, (uint32_t)(cur_T * cfg.n_kv), D, *w.k_norm, false);
                    if (i == dump_layer) dump(b_tmp2, (size_t)cur_T * cfg.n_kv * D, "vcur_normed_" + std::to_string(i));
                    cmd.copy_buf(b_tmp2, b_v, 0, 0, (uint64_t)cur_T * cfg.n_kv * D * 4);
                }
                uint32_t kv_elems = (uint32_t)cur_T * cfg.n_kv * D;
                const uint32_t kv_dst_off2 = (uint32_t)(((uint64_t)kv_row_off_slot + (uint64_t)cur_pos0) * (uint64_t)cfg.n_kv * (uint64_t)D);
                store_kv_f16(b_k, kv_k[i], kv_elems, kv_dst_off2);
                store_kv_f16(b_v, kv_v[i], kv_elems, kv_dst_off2);
            }
        }
        } // end else (!l23_cut_here)

        // attention
        const bool dec_cap = (!ref_attn && !ref_dec_attn && dec_attn_ok && cfg.n_kv > 0 &&
                              (cfg.n_heads % cfg.n_kv) == 0 && (cfg.n_heads / cfg.n_kv) == 4 &&
                              (D == 256u || D == 512u) && (full == (D == 512u)) &&
                              p_dec_attn_combine.pipe != VK_NULL_HANDLE &&
                              ((D == 512u) ? (p_dec_attn_d512.pipe != VK_NULL_HANDLE) : (p_dec_attn_d256.pipe != VK_NULL_HANDLE)));
        const bool dec_fast = (cur_T == 1 && dec_cap);
        bool no_vda_env = false;
        if (const char* ev = std::getenv("IRIS_NO_VERIFY_DECODE_ATTN")) if (ev[0] != '\0' && ev[0] != '0') no_vda_env = true;
        const bool want_vda = verify_decode_attn && !no_vda_env && !ref_attn && !ref_dec_attn;
        if (want_vda && cur_T >= 2 && !dec_cap)
            throw std::runtime_error("verify decode-exact attention requested but decode-attn capability unavailable");
        if (batch_rows) {
            // Micro-batch decode: per-slot KV arena offset via push constants and one
            // decode-attention dispatch per active row/slot (row q_t = ri).
            if (!dec_cap) throw std::runtime_error("micro-batch decode requires decode-attention capability");
            const uint32_t slid = full ? 0u : (uint32_t)cfg.sliding_window;
            Pipeline& pda = full ? p_dec_attn_d512 : p_dec_attn_d256;
            for (int ri = 0; ri < cur_T; ++ri) {
                uint32_t pos_i = (uint32_t)row_pos[ri];
                uint32_t kv_row_off_i = (uint32_t)row_slot[ri] * MAX_SEQ;
                uint32_t kvlo = 0u;
                if (slid != 0u && pos_i + 1u > slid) kvlo = pos_i + 1u - slid;
                uint32_t kend = pos_i + 1u;
                uint32_t klen = (kend > kvlo) ? (kend - kvlo) : 0u;
                uint32_t splits = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (klen + 31u) / 32u));
                if (klen > 0u && splits > klen) splits = klen;
                PC_DecAttn pd{pos_i, kend, slid, splits, (uint32_t)cfg.n_kv, (uint32_t)cfg.n_heads, 1.0f, (uint32_t)ri, kv_row_off_i};
                cmd.dispatch(pda, {&b_q, &kv_k[src], &kv_v[src], &b_dec_o, &b_dec_ml}, &pd, sizeof(pd),
                             splits * (uint32_t)cfg.n_kv, 1, 1);
                PC_DecCombine pc{splits, (uint32_t)cfg.n_heads, D, (uint32_t)ri};
                cmd.dispatch(p_dec_attn_combine, {&b_dec_o, &b_dec_ml, &b_attn}, &pc, sizeof(pc),
                             (uint32_t)cfg.n_heads, 1, 1);
            }
        } else if (dec_fast) {
            const uint32_t slid = full ? 0u : (uint32_t)cfg.sliding_window;
            uint32_t kvlo = 0u;
            if (slid != 0u && (uint32_t)(cur_pos0 + 1) > slid) kvlo = (uint32_t)(cur_pos0 + 1) - slid;
            uint32_t kend = std::min<uint32_t>((uint32_t)(cur_pos0 + cur_T), seq);
            uint32_t klen = (kend > kvlo) ? (kend - kvlo) : 0u;
            uint32_t splits = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (klen + 31u) / 32u));
            if (klen > 0u && splits > klen) splits = klen;
            PC_DecAttn pd{(uint32_t)cur_pos0, seq, slid, splits, (uint32_t)cfg.n_kv, (uint32_t)cfg.n_heads, 1.0f, 0u, kv_row_off_slot};
            Pipeline& pda = full ? p_dec_attn_d512 : p_dec_attn_d256;
            cmd.dispatch(pda, {&b_q, &kv_k[src], &kv_v[src], &b_dec_o, &b_dec_ml}, &pd, sizeof(pd),
                         splits * (uint32_t)cfg.n_kv, 1, 1);
            PC_DecCombine pc{splits, (uint32_t)cfg.n_heads, D, 0u};
            cmd.dispatch(p_dec_attn_combine, {&b_dec_o, &b_dec_ml, &b_attn}, &pc, sizeof(pc),
                         (uint32_t)cfg.n_heads, 1, 1);
        } else if (want_vda && cur_T >= 2 && dec_cap && batch_verify_attn && batch_verify_attn_ok &&
                   f16_unpack_hw_ok && cur_T <= 8 &&
                   p_dec_attn_combine_tbatch.pipe != VK_NULL_HANDLE &&
                   ((full ? p_dec_attn_tbatch_d512.pipe : p_dec_attn_tbatch_d256.pipe) != VK_NULL_HANDLE)) {
            // IRIS_BATCH_VERIFY_ATTN=1: single-KV-read batched split-K verify attention.
            // IRIS_BATCH_VERIFY_ATTN_V2=1: WG=512 single-KV-read D=512 (nchunks=1 for T<=8) + max_splits=16 (L2-resident b_dec_o).
            const uint32_t slid = full ? 0u : (uint32_t)cfg.sliding_window;
            const uint32_t T_u = (uint32_t)cur_T;
            const bool use_d512_v2 = full && batch_verify_attn_v2 && batch_verify_attn_v2_ok &&
                                     cfg.n_heads == 8 && cfg.n_kv == 2 && D == 512u &&
                                     p_dec_attn_tbatch_d512_v2.pipe != VK_NULL_HANDLE;
            const uint32_t max_sp = use_d512_v2 ? 16u : 64u;
            uint32_t splits_max = 1u;
            for (uint32_t t = 0u; t < T_u; ++t) {
                uint32_t pos_t = (uint32_t)cur_pos0 + t;
                uint32_t kvlo = 0u;
                if (slid != 0u && pos_t + 1u > slid) kvlo = pos_t + 1u - slid;
                uint32_t kend = std::min<uint32_t>(pos_t + 1u, seq);
                uint32_t klen = (kend > kvlo) ? (kend - kvlo) : 0u;
                uint32_t splits = std::min<uint32_t>(max_sp, std::max<uint32_t>(1u, (klen + 31u) / 32u));
                if (klen > 0u && splits > klen) splits = klen;
                if (splits > splits_max) splits_max = splits;
            }
            if (use_d512_v2) {
                PC_DecAttnTbatchV2 pd{(uint32_t)cur_pos0, seq, slid, splits_max, (uint32_t)cfg.n_kv,
                                      (uint32_t)cfg.n_heads, T_u, 1.0f, kv_row_off_slot, max_sp};
                cmd.dispatch(p_dec_attn_tbatch_d512_v2, {&b_q, &kv_k[src], &kv_v[src], &b_dec_o, &b_dec_ml}, &pd, sizeof(pd),
                             splits_max * (uint32_t)cfg.n_kv, 1u, 1u);
            } else {
                const uint32_t BT = full ? 2u : 4u;
                const uint32_t nchunks = (T_u + 2u * BT - 1u) / (2u * BT);
                PC_DecAttnTbatch pd{(uint32_t)cur_pos0, seq, slid, splits_max, (uint32_t)cfg.n_kv,
                                    (uint32_t)cfg.n_heads, T_u, 1.0f, kv_row_off_slot};
                Pipeline& pdab = full ? p_dec_attn_tbatch_d512 : p_dec_attn_tbatch_d256;
                cmd.dispatch(pdab, {&b_q, &kv_k[src], &kv_v[src], &b_dec_o, &b_dec_ml}, &pd, sizeof(pd),
                             splits_max * (uint32_t)cfg.n_kv, nchunks, 1);
            }
            PC_DecCombineTbatch pcb{splits_max, (uint32_t)cfg.n_heads, D, (uint32_t)cur_pos0,
                                    seq, slid, T_u, max_sp};
            cmd.dispatch(p_dec_attn_combine_tbatch, {&b_dec_o, &b_dec_ml, &b_attn}, &pcb, sizeof(pcb),
                         (uint32_t)cfg.n_heads, T_u, 1);
        } else if (want_vda && cur_T >= 2 && dec_cap) {
            const uint32_t slid = full ? 0u : (uint32_t)cfg.sliding_window;
            Pipeline& pda = full ? p_dec_attn_d512 : p_dec_attn_d256;
            for (uint32_t t = 0u; t < (uint32_t)cur_T; ++t) {
                uint32_t pos_t = (uint32_t)cur_pos0 + t;
                uint32_t kvlo = 0u;
                if (slid != 0u && pos_t + 1u > slid) kvlo = pos_t + 1u - slid;
                uint32_t kend = std::min<uint32_t>(pos_t + 1u, seq);
                uint32_t klen = (kend > kvlo) ? (kend - kvlo) : 0u;
                uint32_t splits = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (klen + 31u) / 32u));
                if (klen > 0u && splits > klen) splits = klen;
                PC_DecAttn pd{pos_t, seq, slid, splits, (uint32_t)cfg.n_kv, (uint32_t)cfg.n_heads, 1.0f, t, kv_row_off_slot};
                cmd.dispatch(pda, {&b_q, &kv_k[src], &kv_v[src], &b_dec_o, &b_dec_ml}, &pd, sizeof(pd),
                             splits * (uint32_t)cfg.n_kv, 1, 1);
                PC_DecCombine pc{splits, (uint32_t)cfg.n_heads, D, t};
                cmd.dispatch(p_dec_attn_combine, {&b_dec_o, &b_dec_ml, &b_attn}, &pc, sizeof(pc),
                             (uint32_t)cfg.n_heads, 1, 1);
            }
        } else if (cur_T > 1 && !ref_attn && !ref_dec_attn) {
            if (cfg.n_heads != 8 || cfg.n_kv != 2 || D != (full ? 512u : 256u))
                throw std::runtime_error("FA2 kernels require n_heads==8, n_kv==2, D==(full?512:256)");
            uint32_t ntiles = ((uint32_t)cur_T + 3u) / 4u;
            if (fa2_online_now) {
                PC_FA2Online pf{(uint32_t)cur_T, seq, (uint32_t)cur_pos0, full ? 0u : (uint32_t)cfg.sliding_window,
                                ntiles, 1.0f, kv_row_off_slot};
                const bool fa2_v5_now = fa2_online_v5 && !fa2_prefill_off;
                const bool fa2_v4_now = !fa2_v5_now && fa2_online_v4 && !fa2_prefill_off;
                Pipeline& pfa = fa2_v5_now ? (full ? p_fa2_d512_online_v5 : p_fa2_d256_online_v5)
                              : fa2_v4_now ? (full ? p_fa2_d512_online_v4 : p_fa2_d256_online_v4)
                              : fa2_v3_now ? (full ? p_fa2_d512_online_v3 : p_fa2_d256_online_v3)
                              : fa2_online_v2 ? (full ? p_fa2_d512_online_v2 : p_fa2_d256_online_v2)
                                              : (full ? p_fa2_d512_online : p_fa2_d256_online);
                uint32_t ngroups = fa2_v5_now ? ((ntiles + 3u) / 4u)
                                 : (fa2_v4_now || fa2_v3_now) ? ((ntiles + 1u) / 2u)
                                                              : ntiles;
                cmd.dispatch(pfa, {&b_q, &kv_k[src], &kv_v[src], &b_attn}, &pf, sizeof(pf),
                             ngroups * (uint32_t)cfg.n_kv, 1, 1);
            } else {
                PC_FA2 pf{(uint32_t)cur_T, seq, (uint32_t)cur_pos0, full ? 0u : (uint32_t)cfg.sliding_window,
                          ntiles, MAX_SEQ, 1.0f, kv_row_off_slot};
                Pipeline& pfa = full ? p_fa2_d512 : p_fa2_d256;
                cmd.dispatch(pfa, {&b_q, &kv_k[src], &kv_v[src], &b_attn, &b_fa2_scores}, &pf, sizeof(pf),
                             ntiles * (uint32_t)cfg.n_kv, 1, 1);
            }
        } else {
            const uint32_t slid = full ? 0u : (uint32_t)cfg.sliding_window;
            PC_AttnScores pc{(uint32_t)cur_T, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv, D, seq, (uint32_t)cur_pos0, slid, 1.0f, kv_row_off_slot};
            cmd.dispatch(p_attn_scores, {&b_q, &kv_k[src], &b_scores}, &pc, sizeof(pc), (uint32_t)(cur_T * cfg.n_heads), 1, 1);
            PC_Softmax psm{(uint32_t)(cur_T * cfg.n_heads), seq, (uint32_t)cfg.n_heads, (uint32_t)cur_pos0, slid};
            cmd.dispatch(p_softmax, {&b_scores}, &psm, sizeof(psm), (uint32_t)(cur_T * cfg.n_heads), 1, 1);
            PC_AttnValue pav{(uint32_t)cur_T, (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv, D, seq, (uint32_t)cur_pos0, slid, kv_row_off_slot};
            cmd.dispatch(p_attn_value, {&b_scores, &kv_v[src], &b_attn}, &pav, sizeof(pav), (uint32_t)(cur_T * cfg.n_heads), 1, 1);
        }
        // o_proj: [cur_T, n_heads*D] -> [cur_T, hidden]
        mm_q8(*w.o_proj, b_attn, (uint32_t)cur_T, cfg.n_heads * D, H, b_tmp);
        const bool gate_need8 = (w.gate->ir_dtype == (uint32_t)DType::Q8_0) ||
                                (w.up->ir_dtype == (uint32_t)DType::Q8_0);
        // IRIS_FWHT_Q3: both gate/up Q3_AFFINE_G128 (load-time invariant guarantees the
        // pair matches). Their pre-FF input planes come from fwht_quantize_q4_act.
        const bool mlp_q3 = fwht_q3 &&
                            w.gate->ir_dtype == (uint32_t)DType::Q3_AFFINE_G128 &&
                            w.up->ir_dtype == (uint32_t)DType::Q3_AFFINE_G128;
        const bool gate_need4 = (w.gate->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) ||
                                (w.up->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) ||
                                mlp_q3;
        const bool no_fuse_attn_mlp = env_on("IRIS_NO_FUSE_ATTN_MLP");
        const bool fuse_attn_mlp = (H <= 4096u) && (H % 128u) == 0u &&
                                   (dump_dir.empty() || i != dump_layer) &&
                                   !no_fuse_attn_mlp &&
                                   (gate_need4 != gate_need8) && !verify_small &&
                                   !mlp_q3; // fused add_rmsnorm quantizes UNrotated values
        if (fuse_attn_mlp) {
            if (gate_need4) {
                uint32_t write_yn = 1u;
                if (fuse_preattn_quant && !verify_small) {
                    write_yn = (!no_q4_side &&
                                ((w.gate && w.gate->out8) || (w.up && w.up->out8))) ? 1u : 0u;
                }
                PC_AddRmsQ4 pc4{(uint32_t)cur_T, H, cfg.rms_eps, write_yn};
                cmd.dispatch(p_add_rmsnorm_quant_q4,
                             {&b_tmp, &b_x, w.post_attn_norm, w.pre_ff_norm, &b_xq4_data, &b_xq4_meta, &b_tmp2},
                             &pc4, sizeof(pc4), (uint32_t)cur_T, 1, 1);
            } else {
                PC_AddRms pc{(uint32_t)cur_T, H, cfg.rms_eps};
                cmd.dispatch(p_add_rmsnorm_quant_q8,
                             {&b_tmp, &b_x, w.post_attn_norm, w.pre_ff_norm, &b_xq},
                             &pc, sizeof(pc), (uint32_t)cur_T, 1, 1);
            }
        } else {
            rms(b_tmp, b_tmp2, (uint32_t)cur_T, H, *w.post_attn_norm, true);
            add_inplace(b_x, b_tmp2, (uint32_t)cur_T * H);
            dump(b_x, (size_t)cur_T * H, "attn_out_" + std::to_string(i));

            // MLP
            rms(b_x, b_tmp, (uint32_t)cur_T, H, *w.pre_ff_norm, true);
            if (i == dump_layer) dump(b_tmp, (size_t)cur_T * H, "ffn_norm_" + std::to_string(i));
            if (gate_need8) quant(b_tmp, (uint32_t)cur_T, H);
            if (gate_need4) {
                if (mlp_q3) quant4f(b_tmp, (uint32_t)cur_T, H);
                else quant4(b_tmp, (uint32_t)cur_T, H);
            }
        }
        VkBuf& gate_act_x = (fuse_attn_mlp && gate_need4) ? b_tmp2 : b_tmp;
        const uint32_t inter = (uint32_t)cfg.intermediate;
        const bool fuse_gu_dtype = w.gate && w.up &&
            w.gate->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 &&
            w.up->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 &&
            w.gate->q4_meta_stride == w.up->q4_meta_stride &&
            w.gate->q4_tiled == w.up->q4_tiled &&
            !w.gate->out8 && !w.up->out8;
        const bool fuse_gu_now = fuse_gate_up_gelu && q4_gate_up_gelu_ok && fuse_gu_dtype &&
            cur_T >= 16 && !(verify_decode_attn && cur_T <= 16) && !verify_small && dump_dir.empty() && (H % 128u) == 0u &&
            (inter % 64u) == 0u &&
            (w.down->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 ||
             w.down->ir_dtype == (uint32_t)DType::Q8_0);
        bool fuse_gu_l2q_done = false;
        const uint64_t l2q_cnt_need_v = (uint64_t)(inter / Q4_GROUP) * 4ull;
        const bool fuse_gu_verify_now = !fuse_gu_now && fuse_verify_gate_up && q4_verify_gu_l2q_ok &&
            f16_unpack_hw_ok && fuse_gu_dtype && cur_T >= 2 && cur_T <= 16 && dump_dir.empty() &&
            (H % 128u) == 0u && (inter % 128u) == 0u && w.down &&
            w.down->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 && !w.down->out8 &&
            p_matmul_q4_wmma16_gate_up_gelu_l2q.pipe != VK_NULL_HANDLE &&
            b_gu_l2q_cnt.buf != VK_NULL_HANDLE && b_gu_l2q_cnt.bytes >= l2q_cnt_need_v &&
            b_gate.bytes >= (uint64_t)cur_T * (uint64_t)inter &&
            b_up.bytes >= (uint64_t)cur_T * (uint64_t)(inter / Q4_GROUP) * 4ull;
        bool fuse_gu_verify_done = false;
        if (fuse_gu_now) {
            PC_GateUpGelu pg{(uint32_t)cur_T, H, inter, 1.0f,
                             (uint32_t)(w.gate->q4_meta_off / 4),
                             (uint32_t)(w.up->q4_meta_off / 4),
                             (uint32_t)(w.gate->q4_meta_stride / 4),
                             (w.gate->q4_tiled ? 1u : 0u) | (q4_swizzle_group(H, 64u) << 8u)};
            const bool can_fuse_down_q4 = (dump_dir.empty() || i != dump_layer) &&
                w.down && w.down->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128;
            const uint64_t l2q_cnt_need = (uint64_t)(((uint32_t)cur_T + 127u) / 128u) *
                                          (uint64_t)(inter / Q4_GROUP) * 4ull;
            const bool fuse_gu_l2q_now = fuse_gate_up_l2_quant && q4_gate_up_gelu_l2q_ok &&
                can_fuse_down_q4 && (inter % 128u) == 0u &&
                b_gu_l2q_cnt.buf != VK_NULL_HANDLE && b_gu_l2q_cnt.bytes >= l2q_cnt_need &&
                b_gate.bytes >= (uint64_t)cur_T * (uint64_t)inter &&
                b_up.bytes >= (uint64_t)cur_T * (uint64_t)(inter / Q4_GROUP) * 4ull;
            if (fuse_gu_l2q_now) {
                // Disjoint quantized output buffers (b_gate = QD, b_up = QM; unused when fuse_gu_now)
                // avoid any RAW/WAR hazard against the K-loop's b_xq4_data/b_xq4_meta inputs.
                cmd.dispatch(p_matmul_q4_wmma_gate_up_gelu_l2q,
                             {w.gate, w.gate, w.up, w.up, &b_xq4_data, &b_xq4_meta, &b_mlp, &b_gelu_table, &b_gate, &b_up, &b_gu_l2q_cnt},
                             &pg, sizeof(pg), (inter + 31u) / 32u, ((uint32_t)cur_T + 127u) / 128u, 1, true);
                fuse_gu_l2q_done = true;
            } else {
                Pipeline& pgu = q4_gate_up_gelu_ring_ok ? p_matmul_q4_wmma_gate_up_gelu_ring : p_matmul_q4_wmma_gate_up_gelu;
                cmd.dispatch(pgu,
                             {w.gate, w.gate, w.up, w.up, &b_xq4_data, &b_xq4_meta, &b_mlp, &b_gelu_table},
                             &pg, sizeof(pg), (inter + 31u) / 32u, ((uint32_t)cur_T + 127u) / 128u, 1, true);
            }
        } else if (fuse_gu_verify_now) {
            // IRIS_FUSE_VERIFY_GATE_UP=1: BM=16 BN=32 fused gate+up+gelu+L2-q4 (gm=0 only, T<=16).
            // Writes coherent f32 b_mlp (unused by down when overrides are passed) + disjoint
            // b_gate (QD) / b_up (QM), the same RAW/WAR-free pattern as the E4 prefill dispatch.
            PC_GateUpGelu pg{(uint32_t)cur_T, H, inter, 1.0f,
                             (uint32_t)(w.gate->q4_meta_off / 4),
                             (uint32_t)(w.up->q4_meta_off / 4),
                             (uint32_t)(w.gate->q4_meta_stride / 4),
                             w.gate->q4_tiled ? 1u : 0u};
            cmd.dispatch(p_matmul_q4_wmma16_gate_up_gelu_l2q,
                         {w.gate, w.gate, w.up, w.up, &b_xq4_data, &b_xq4_meta, &b_mlp, &b_gelu_table, &b_gate, &b_up, &b_gu_l2q_cnt},
                         &pg, sizeof(pg), (inter + 31u) / 32u, (uint32_t)(cur_T + 15) / 16u, 1, true);
            fuse_gu_verify_done = true;
        } else {
        const bool gu_fused_dtype = w.gate && w.up &&
            w.gate->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 &&
            w.up->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 &&
            w.gate->q4_meta_stride == w.up->q4_meta_stride &&
            w.gate->q4_tiled == w.up->q4_tiled &&
            !w.gate->out8 && !w.up->out8 && (H % 128u) == 0u && H <= 10240u;
        const bool gu_fused_now = gate_up_fused && gu_fused_dtype &&
            (uint32_t)cur_T == 1u && dump_dir.empty() &&
            p_matmul_q4_gate_up_sparse.pipe != VK_NULL_HANDLE &&
            b_sparse_up_stats.buf != VK_NULL_HANDLE;
        if (gu_fused_now) {
            PC_Q4GateUpSparse pcgu{(uint32_t)cur_T, H, inter, 1.0f,
                                   (uint32_t)(w.gate->q4_meta_off / 4),
                                   (uint32_t)(w.up->q4_meta_off / 4),
                                   (uint32_t)(w.gate->q4_meta_stride / 4),
                                   w.gate->q4_tiled ? 1u : 0u,
                                   sparse_up_eps, sparse_up_eps > 0.0f ? 0u : 1u,
                                   sparse_up_stats_on ? 1u : 0u};
            cmd.dispatch(p_matmul_q4_gate_up_sparse,
                         {w.gate, w.gate, w.up, w.up, &b_xq4_data, &b_xq4_meta, &b_up, &b_gate, &b_sparse_up_stats},
                         &pcgu, sizeof(pcgu), (inter + 7u) / 8u, (uint32_t)cur_T, 1);
            ++q4_ct_gate_up_sparse;
        } else {
            mm_q8(*w.gate, gate_act_x, (uint32_t)cur_T, H, inter, b_gate, 1.0f, true, false, true);
            if (i == dump_layer) dump(b_gate, (size_t)cur_T * inter, "ffn_gate_" + std::to_string(i));
            if (sparse_up_gate && (uint32_t)cur_T == 1u && dump_dir.empty() &&
                w.up->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 &&
                p_matmul_q4_sparse_up.pipe != VK_NULL_HANDLE)
                cmd.barrier();
            mm_q8(*w.up, gate_act_x, (uint32_t)cur_T, H, inter, b_up, 1.0f, true, true, true, true);
            if (i == dump_layer) dump(b_up, (size_t)cur_T * inter, "ffn_up_" + std::to_string(i));
        }
        }
        {
            const bool can_fuse = (dump_dir.empty() || i != dump_layer);
            const bool sd_now = sparse_down_gate && (uint32_t)cur_T == 1u && dump_dir.empty() &&
                !fuse_gu_now && w.down_T && w.down &&
                w.down->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128 &&
                !w.down->out8 && (H % 128u) == 0u && (inter % 128u) == 0u &&
                p_gelu_mul_compact.pipe != VK_NULL_HANDLE &&
                p_matmul_q4_sparse_down.pipe != VK_NULL_HANDLE &&
                b_sd_mask.buf != VK_NULL_HANDLE &&
                b_sparse_down_stats.buf != VK_NULL_HANDLE;
            if (sd_now) {
                PC_GeluCompact pgc{inter, sparse_down_eps, sparse_down_eps > 0.0f ? 0u : 1u};
                cmd.dispatch(p_gelu_mul_compact,
                             {&b_gate, &b_up, &b_gelu_table, &b_mlp, &b_sd_mask},
                             &pgc, sizeof(pgc), (inter + 255u) / 256u, 1, 1);
                PC_Q4SparseDown psd{inter, H,
                                    (uint32_t)(w.down_T->q4_meta_off / 4u),
                                    sparse_down_stats_on ? 1u : 0u};
                cmd.dispatch(p_matmul_q4_sparse_down,
                             {w.down_T, w.down_T, &b_mlp, &b_sd_mask, &b_tmp, &b_sparse_down_stats},
                             &psd, sizeof(psd), H / 128u, 1, 1);
                ++q4_ct_sparse_down;
            } else if (fuse_gu_verify_done) {
                mm_q8(*w.down, b_mlp, (uint32_t)cur_T, inter, H, b_tmp, 1.0f, true, true, false, false, &b_gate, &b_up);
            } else if (fuse_gu_l2q_done) {
                mm_q8(*w.down, b_mlp, (uint32_t)cur_T, inter, H, b_tmp, 1.0f, true, true, false, false, &b_gate, &b_up);
            } else if (fuse_gu_now && can_fuse && w.down->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) {
                PC_QuantQ4 pq{(uint32_t)cur_T, inter};
                uint32_t groups = (uint32_t)cur_T * (inter / Q4_GROUP);
                cmd.dispatch(p_quant_q4_act, {&b_mlp, &b_xq4_data, &b_xq4_meta}, &pq, sizeof(pq), groups, 1, 1);
                mm_q8(*w.down, b_mlp, (uint32_t)cur_T, inter, H, b_tmp, 1.0f, true);
            } else if (fuse_gu_now && can_fuse && w.down->ir_dtype == (uint32_t)DType::Q8_0) {
                PC_QuantQ8 pq{(uint32_t)cur_T, inter};
                uint32_t blocks = (uint32_t)cur_T * (inter / Q8_BLOCK);
                cmd.dispatch(p_quant_q8, {&b_mlp, &b_xq}, &pq, sizeof(pq), (blocks + 3u) / 4u, 1, 1);
                mm_q8(*w.down, b_mlp, (uint32_t)cur_T, inter, H, b_tmp, 1.0f, true);
            } else if (can_fuse && w.down->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) {
                PC_GeluQ4 pgq{(uint32_t)cur_T, inter, (w.down && w.down->out8 && !no_q4_side) ? 1u : 0u};
                cmd.dispatch(p_gelu_mul_quant_q4, {&b_gate, &b_up, &b_gelu_table, &b_xq4_data, &b_xq4_meta, &b_mlp},
                             &pgq, sizeof(pgq), (uint32_t)cur_T * (inter / Q4_GROUP), 1, 1);
                mm_q8(*w.down, b_mlp, (uint32_t)cur_T, inter, H, b_tmp, 1.0f, true);
            } else if (can_fuse && w.down->ir_dtype == (uint32_t)DType::Q8_0) {
                PC_QuantQ8 pq{(uint32_t)cur_T, inter};
                uint32_t blocks = (uint32_t)cur_T * (inter / Q8_BLOCK);
                cmd.dispatch(p_gelu_mul_quant_q8, {&b_gate, &b_up, &b_gelu_table, &b_xq},
                             &pq, sizeof(pq), (blocks + 3u) / 4u, 1, 1);
                mm_q8(*w.down, b_mlp, (uint32_t)cur_T, inter, H, b_tmp, 1.0f, true);
            } else {
                gelu_mul(b_gate, b_up, b_mlp, (uint32_t)cur_T * inter);
                if (i == dump_layer) dump(b_mlp, (size_t)cur_T * inter, "ffn_mlp_" + std::to_string(i));
                mm_q8(*w.down, b_mlp, (uint32_t)cur_T, inter, H, b_tmp);
            }
        }
        if (i == dump_layer) dump(b_tmp, (size_t)cur_T * H, "ffn_out_" + std::to_string(i));
        bool ple_prequant = false;
        if (fuse_norm_layer) {
            const bool ple_q4 = (w.ple_gate && w.ple_gate->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128);
            if (fuse_postff_ple && rmsnorm_add_quant_q4_ok && ple_q4 &&
                H <= 4096u && (H % 128u) == 0u && !verify_small) {
                PC_RmsAddQuantQ4 pfq{(uint32_t)cur_T, H, cfg.rms_eps};
                cmd.dispatch(p_rmsnorm_add_quant_q4, {&b_tmp, &b_x, w.post_ff_norm, &b_xq4_data, &b_xq4_meta},
                             &pfq, sizeof(pfq), (uint32_t)cur_T, 1, 1);
                ple_prequant = true;
            } else {
                PC_RmsNormAdd pr{(uint32_t)cur_T, H, cfg.rms_eps, 1u, 1.0f};
                cmd.dispatch(p_rmsnorm_add, {&b_tmp, &b_x, w.post_ff_norm}, &pr, sizeof(pr), (uint32_t)cur_T, 1, 1);
            }
        } else {
            rms(b_tmp, b_tmp2, (uint32_t)cur_T, H, *w.post_ff_norm, true);
            if (i == dump_layer) dump(b_tmp2, (size_t)cur_T * H, "ffn_post_norm_" + std::to_string(i));
            add_inplace(b_x, b_tmp2, (uint32_t)cur_T * H);
        }
        if (i == dump_layer) dump(b_x, (size_t)cur_T * H, "pe_in_" + std::to_string(i));

        // PLE per layer
        mm_q8(*w.ple_gate, b_x, (uint32_t)cur_T, H, cfg.ple_dim, b_ple_gate, 1.0f, ple_prequant);
        {
            PC_GeluPle pc{(uint32_t)(cur_T * cfg.ple_dim), (uint32_t)cfg.ple_dim, cur_ple_stride, (uint32_t)(i * cfg.ple_dim)};
            uint32_t groups = (cur_T * cfg.ple_dim + 255) / 256;
            cmd.dispatch(p_gelu_mul_ple, {&b_ple_gate, &b_ple, &b_ple_gate2, &b_gelu_table}, &pc, sizeof(pc), groups, 1, 1);
        }
        mm_q8(*w.ple_proj, b_ple_gate2, (uint32_t)cur_T, cfg.ple_dim, H, b_tmp);

        const bool fuse_interlayer_now = fuse_interlayer && !verify_small;
        const bool q8_interlayer_now = q8_wmma16_pf_ok && add_scale_rmsnorm_quant_q8_ok && !verify_small;
        const bool will_compact_next = can_elide && (
            (i + 1 == cfg.first_shared &&
             ((!dflash_enabled || max_dflash_tap <= cfg.first_shared) ? (prefill_tail_rows < cur_T) : (target_at_first_shared < cur_T))) ||
            (dflash_enabled && max_dflash_tap > cfg.first_shared && i + 1 == max_dflash_tap && prefill_tail_rows < cur_T));
        bool interlayer_fused = false;
        if ((fuse_interlayer_now || q8_interlayer_now) && !will_compact_next && i + 1 < cfg.n_layers && H <= 4096u &&
            (dump_dir.empty() || (i != dump_layer && i + 1 != dump_layer))) {
            LayerW& nw = layers[i + 1];
            const bool nkv_active = (cfg.kv_src[i + 1] < 0);
            auto nis4 = [](VkBuf* b) { return b && b->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128; };
            auto nis8 = [](VkBuf* b) { return b && b->ir_dtype == (uint32_t)DType::Q8_0 && !b->out8; };
            const bool nall4 = fuse_interlayer_now && (H % 128u) == 0u &&
                               nis4(nw.q_proj) && (!nkv_active || (nis4(nw.k_proj) && nis4(nw.v_proj)));
            const bool nall8 = q8_interlayer_now && dump_dir.empty() && (H % 32u) == 0u &&
                               p_add_scale_rmsnorm_quant_q8.pipe != VK_NULL_HANDLE &&
                               nis8(nw.q_proj) && (!nkv_active || (nis8(nw.k_proj) && nis8(nw.v_proj)));
            if (nall4) {
                uint32_t write_yn = (!no_q4_side &&
                    ((nw.q_proj && nw.q_proj->out8) ||
                     (nkv_active && ((nw.k_proj && nw.k_proj->out8) || (nw.v_proj && nw.v_proj->out8))))) ? 1u : 0u;
                PC_AddScaleRmsQ4 pc_asr{(uint32_t)cur_T, H, cfg.rms_eps, write_yn, w.layer_scalar};
                cmd.dispatch(p_add_scale_rmsnorm_quant_q4,
                             {&b_tmp, &b_x, w.ple_post_norm, nw.attn_norm, &b_xq4_data, &b_xq4_meta, &b_tmp},
                             &pc_asr, sizeof(pc_asr), (uint32_t)cur_T, 1, 1);
                interlayer_fused = true;
                preattn_quant_ready = true;
                preattn_q8_quant_ready = false;
            } else if (nall8) {
                PC_AddScaleRmsQ8 pc_asr8{(uint32_t)cur_T, H, cfg.rms_eps, w.layer_scalar};
                cmd.dispatch(p_add_scale_rmsnorm_quant_q8,
                             {&b_tmp, &b_x, w.ple_post_norm, nw.attn_norm, &b_xq},
                             &pc_asr8, sizeof(pc_asr8), (uint32_t)cur_T, 1, 1);
                interlayer_fused = true;
                preattn_quant_ready = false;
                preattn_q8_quant_ready = true;
            }
        }
        if (!interlayer_fused) {
            if (fuse_norm_layer) {
                const float post_scale = fuse_interlayer_now ? w.layer_scalar : 1.0f;
                PC_RmsNormAdd pr{(uint32_t)cur_T, H, cfg.rms_eps, 1u, post_scale};
                cmd.dispatch(p_rmsnorm_add, {&b_tmp, &b_x, w.ple_post_norm}, &pr, sizeof(pr), (uint32_t)cur_T, 1, 1);
            } else {
                rms(b_tmp, b_tmp2, (uint32_t)cur_T, H, *w.ple_post_norm, true);
                if (i == dump_layer) dump(b_tmp2, (size_t)cur_T * H, "per_layer_embd_out_" + std::to_string(i));
                add_inplace(b_x, b_tmp2, (uint32_t)cur_T * H);
            }
            const bool scale_done = fuse_norm_layer && fuse_interlayer_now;
            if (!scale_done && w.layer_scalar != 1.0f) {
                PC_Scale psc{(uint32_t)cur_T * H, w.layer_scalar};
                uint32_t groups = (cur_T * H + 255) / 256;
                cmd.dispatch(p_scale, {&b_x}, &psc, sizeof(psc), groups, 1, 1);
            }
        }
        dump(b_x, (size_t)cur_T * H, "l_out_" + std::to_string(i));
        if (cur_T > 1 && dump_dir.empty()) {
            const int stride = eff_flush_stride;
            const bool single_submit = (cur_T <= 16) && (verify_no_layer_flush || stride >= 42);
            if (!single_submit && (stride <= 1 || ((i + 1) % stride == 0) || (i + 1 == cfg.n_layers))) cmd.flush();
        }
    }
    if (elided_all && T > 1 && dump_dir.empty()) {
        const bool single_submit = (T <= 16) && (verify_no_layer_flush || eff_flush_stride >= 42);
        if (!single_submit) cmd.flush();
    }

    if (dflash_enabled) {
        if (!dump_dir.empty()) {
            dump(b_dflash_feats, (size_t)T * tl_ref.size() * H, "dflash_feats");
        }
        if (draft && auto_inject_draft) {
            const int dslot = (draft_kv_slots > 1) ? kv_slot : 0;
            if (draft_keep < T) {
                draft_kv_mark_pruned(dslot, pos0, pos0 + (T - draft_keep));
            }
            if (draft_keep > 0) {
                int orig_start = T - draft_keep;
                int feat_row0 = orig_start - draft_shift;
                draft_inject_features(cmd, draft_keep, pos0 + orig_start, feat_row0, kv_slot);
            }
        }
        if (draft) {
            bool no_block = false;
            if (const char* e = std::getenv("IRIS_NO_DFLASH_BLOCK")) if (e[0] != '\0' && e[0] != '0') no_block = true;
            const char* bt = std::getenv("IRIS_DFLASH_BLOCK_TEST");
            if (bt && !no_block) {
                int blk_id = 0, blk_pos = 0;
                if (std::sscanf(bt, "%d,%d", &blk_id, &blk_pos) == 2) {
                    if (blk_id < 0 || blk_id >= cfg.vocab)
                        throw std::runtime_error("IRIS_DFLASH_BLOCK_TEST token id out of range");
                    if (blk_pos < 0 || (uint64_t)blk_pos + (uint64_t)draft->block_size > (uint64_t)MAX_SEQ)
                        throw std::runtime_error("IRIS_DFLASH_BLOCK_TEST pos out of range");
                    auto dlog = draft_block_forward(cmd, blk_id, draft->block_size, blk_pos, kv_slot);
                    if (!dump_dir.empty()) {
                        FILE* f = std::fopen((dump_dir + "/draft_logits.bin").c_str(), "wb");
                        if (f) { std::fwrite(dlog.data(), 4, dlog.size(), f); std::fclose(f); }
                    }
                    std::fprintf(stderr, "  draft block test pos0=%d id_last=%d rows=%d\n", blk_pos, blk_id, (int)dlog.size() / cfg.vocab);
                }
            }
        }
    }

    // final norm
    if (!elided_all) {
        if (cur_row_base == 0) {
            rms(b_x, b_y, (uint32_t)cur_T, H, *top.norm, true);
        } else {
            rms(b_x, b_tmp, (uint32_t)cur_T, H, *top.norm, true);
            cmd.copy_buf(b_tmp, b_y, 0, (uint64_t)cur_row_base * (uint64_t)H * 4ull,
                         (uint64_t)cur_T * (uint64_t)H * 4ull);
        }
        dump(b_y, (size_t)T * H, "result_norm");
    }
    if (prefix_reuse_enabled && commit_prefix && !batch_rows) {
        if (prefix_pool_slots > 1) {
            // Multi-slot pool: commit into the KV slot this forward wrote to.
            prefix_pool_commit(tokens, T, pos0, kv_slot);
        } else if (kv_slot == 0) {
            prefix_commit(tokens, T, pos0);
        }
    }
}

void Model::q8_gemm(Cmd& cmd, VkBuf& W, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y, float yscale, bool sync) {
    if (W.ir_dtype != (uint32_t)DType::Q8_0)
        throw std::runtime_error("q8_gemm unexpected weight dtype");
    if ((in % Q8_BLOCK) != 0u)
        throw std::runtime_error("Q8 matmul requires IN % 32 == 0");
    if ((uint64_t)out * (uint64_t)(in / Q8_BLOCK) * 9ull > UINT32_MAX)
        throw std::runtime_error("Q8 matmul exceeds 32-bit word offset");
    PC_Matmul pc{tin, in, out, yscale};
    // IRIS_Q8_VERIFY_FAST=1: route small-T (T=1..16, IN%128==0) to BM=16 prefetched WMMA16
    // instead of BM=128 prefill WMMA (T>=2) or serial-flush matmul_q8 (T==1).
    if (wmma_ok && q8_wmma16_pf_ok && f16_unpack_hw_ok && tin >= 1u && tin <= 16u &&
        (in % 128u) == 0u && in <= 16384u) {
        cmd.dispatch(p_matmul_q8_wmma16_pf, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                     (out + 63u) / 64u, (tin + 15u) / 16u, 1, sync);
        return;
    }
    if (tin >= 2u) {
        const bool in_ok = (in % 128u) == 0u;
        const bool out_ok = (out % 64u) == 0u;
        if (wmma_ok && in_ok && out_ok) {
            Pipeline& pq8 = q8_wmma_fast_scale_ok ? p_matmul_q8_wmma_fast_scale : p_matmul_q8_wmma;
            cmd.dispatch(pq8, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                         (out + 63u) / 64u, (tin + 127u) / 128u, 1, sync);
        } else {
            if (wmma_ok && !in_ok && out_ok) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr, "q8_gemm: IN=%u not multiple of 128 (WMMA requires IN%%128==0); using tiled fallback\n", in);
                }
            }
            if (in_ok) {
                cmd.dispatch(p_matmul_q8_tiled, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                             (out + 31u) / 32u, (tin + 127u) / 128u, 1, sync);
            } else {
                cmd.dispatch(p_matmul_q8t, {&W, &b_xq, &Y}, &pc, sizeof(pc), out, (tin + 7u) / 8u, 1, sync);
            }
        }
    } else {
        cmd.dispatch(p_matmul_q8, {&W, &b_xq, &Y}, &pc, sizeof(pc), out, tin, 1, sync);
    }
}

void Model::draft_inject_features(Cmd& cmd, int T, int pos0, int feat_row0, int kv_slot) {
    if (!draft) return;
    DraftModel& D = *draft;
    const int n_dslots = std::max(1, draft_kv_slots);
    if (kv_slot < 0 || kv_slot >= n_dslots)
        throw std::runtime_error("draft_inject_features kv_slot out of range");
    if (T <= 0 || (uint32_t)T > MAX_T)
        throw std::runtime_error("draft_inject_features T out of range");
    if (feat_row0 < 0 || (uint64_t)feat_row0 + (uint64_t)T > (uint64_t)MAX_T)
        throw std::runtime_error("draft_inject_features feat_row0+T out of range");
    if (pos0 < 0 || (uint64_t)pos0 + (uint64_t)T > (uint64_t)MAX_SEQ)
        throw std::runtime_error("draft_inject_features pos0+T exceeds MAX_SEQ");
    const size_t dbase = (size_t)kv_slot * (size_t)D.n_layers;
    const uint32_t H = (uint32_t)D.hidden;
    const uint32_t ntaps = (uint32_t)D.target_layers.size();
    const uint32_t fcin = ntaps * H;
    const uint32_t dt = (uint32_t)(D.n_kv * D.head_dim);
    if ((fcin % Q8_BLOCK) != 0u || (H % Q8_BLOCK) != 0u)
        throw std::runtime_error("draft_inject_features requires Q8-aligned widths");
    if ((dt % 2u) != 0u || ((uint64_t)pos0 * (uint64_t)dt / 2ull) > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("draft_inject_features KV offset invalid");
    // 1) quantize + fc projection. Opt-in IRIS_GPU_SPEC_SAMPLE=1 only: when
    // feat_row0 == 0 read b_dflash_feats directly (no aliasing/overwrite hazard:
    // nothing writes b_dflash_feats before the quantizer reads it). With the
    // flag off the unconditional staging copy into b_draft_fcin is kept so the
    // default command stream is byte-identical to main.
    VkBuf* fqsrc = &b_draft_fcin;
    if ((gpu_spec_sample || q8_wmma16_pf_ok) && feat_row0 == 0) {
        fqsrc = &b_dflash_feats;
    } else {
        uint64_t fbytes = (uint64_t)T * fcin * 4ull;
        cmd.copy_buf(b_dflash_feats, b_draft_fcin, (uint64_t)feat_row0 * fcin * 4ull, 0, fbytes);
    }
    const bool fc_is_q4 = (D.fc->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128);
    if (fc_is_q4) {
        if ((fcin % Q4_GROUP) != 0u) throw std::runtime_error("draft Q4 fc requires fcin % 128 == 0");
        PC_QuantQ4 pq{(uint32_t)T, fcin};
        uint32_t groups = (uint32_t)T * (fcin / Q4_GROUP);
        cmd.dispatch(p_quant_q4_act, {fqsrc, &b_xq4_data, &b_xq4_meta}, &pq, sizeof(pq), groups, 1, 1);
        draft_gemm(cmd, *D.fc, (uint32_t)T, fcin, H, b_draft_inp, true);
    } else {
        {
            uint64_t blocks = (uint64_t)T * (fcin / Q8_BLOCK);
            PC_QuantQ8 pq{(uint32_t)T, fcin};
            cmd.dispatch(p_quant_q8, {fqsrc, &b_xq}, &pq, sizeof(pq), (uint32_t)((blocks + 3) / 4), 1, 1);
        }
        if (q8_wmma16_pf_ok)
            q8_gemm_draft(cmd, *D.fc, (uint32_t)T, fcin, H, b_draft_inp, true);
        else
            q8_gemm(cmd, *D.fc, (uint32_t)T, fcin, H, b_draft_inp, 1.0f);
    }
    {
        PC_RmsNorm pr{(uint32_t)T, H, D.rms_eps, 1u};
        cmd.dispatch(p_rmsnorm, {&b_draft_inp, &b_draft_norm, D.enc_output_norm}, &pr, sizeof(pr), (uint32_t)T, 1, 1);
    }
    if (!dump_dir.empty()) {
        cmd.flush();
        std::vector<float> tmp((size_t)T * H);
        ctx->download(b_draft_norm, tmp.data(), tmp.size() * 4);
        FILE* f = std::fopen((dump_dir + "/draft_enc_inp.bin").c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 4, tmp.size(), f); std::fclose(f); }
    }
    // quantize inp_g once for layer K/V projections (Q8 and/or Q4 as needed)
    bool kv_need8 = false, kv_need4 = false;
    for (int l = 0; l < D.n_layers; ++l) {
        kv_need8 = kv_need8 || (D.layers[l].attn_k->ir_dtype == (uint32_t)DType::Q8_0) ||
                   (D.layers[l].attn_v->ir_dtype == (uint32_t)DType::Q8_0);
        kv_need4 = kv_need4 || (D.layers[l].attn_k->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) ||
                   (D.layers[l].attn_v->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128);
    }
    if (kv_need8) {
        uint64_t blocks = (uint64_t)T * (H / Q8_BLOCK);
        PC_QuantQ8 pq{(uint32_t)T, H};
        cmd.dispatch(p_quant_q8, {&b_draft_norm, &b_xq}, &pq, sizeof(pq), (uint32_t)((blocks + 3) / 4), 1, 1);
    }
    if (kv_need4) {
        if ((H % Q4_GROUP) != 0u) throw std::runtime_error("draft Q4 K/V requires H % 128 == 0");
        PC_QuantQ4 pq{(uint32_t)T, H};
        uint32_t groups = (uint32_t)T * (H / Q4_GROUP);
        cmd.dispatch(p_quant_q4_act, {&b_draft_norm, &b_xq4_data, &b_xq4_meta}, &pq, sizeof(pq), groups, 1, 1);
    }
    const bool inject_indep = (q8_wmma16_pf_ok || kv_need4) && dump_dir.empty();
    for (int l = 0; l < D.n_layers; ++l) {
        auto* w = &D.layers[l];
        VkBuf* kdst = fast_draft_norm ? &b_draft_kproj : &b_draft_k;
        if (inject_indep) {
            draft_gemm(cmd, *w->attn_k, (uint32_t)T, H, dt, b_draft_kproj, true, false);
            draft_gemm(cmd, *w->attn_v, (uint32_t)T, H, dt, b_draft_vproj, true, true);
        } else {
            draft_gemm(cmd, *w->attn_k, (uint32_t)T, H, dt, b_draft_kproj, true, true);
        }
        {
            PC_RmsNorm pr{(uint32_t)(T * D.n_kv), (uint32_t)D.head_dim, D.rms_eps, 1u};
            cmd.dispatch(p_rmsnorm, {&b_draft_kproj, kdst, w->attn_k_norm}, &pr, sizeof(pr),
                         (uint32_t)(T * D.n_kv), 1, 1);
        }
        {
            PC_Rope pr{(uint32_t)T, (uint32_t)D.n_kv, (uint32_t)D.head_dim,
                       (uint32_t)(D.head_dim / 2), D.rope_theta, (uint32_t)pos0};
            uint32_t groups = ((uint32_t)T * D.n_kv * (uint32_t)(D.head_dim / 2) + 63u) / 64u;
            cmd.dispatch(p_rope, {kdst}, &pr, sizeof(pr), groups, 1, 1);
        }
        if (!inject_indep)
            draft_gemm(cmd, *w->attn_v, (uint32_t)T, H, dt, b_draft_vproj, true, true);
        // V no norm; convert both f32 -> f16 at position offset pos0
        uint32_t elems = (uint32_t)(T * dt);
        PC_F32ToF16 pf{elems / 2u, (uint32_t)((uint64_t)pos0 * dt) / 2u};
        uint32_t groups = (elems / 2u + 255u) / 256u;
        cmd.dispatch(p_f32_to_f16, {kdst, &draft_kv_k[dbase + (size_t)l]}, &pf, sizeof(pf), groups, 1, 1, !inject_indep);
        cmd.dispatch(p_f32_to_f16, {&b_draft_vproj, &draft_kv_v[dbase + (size_t)l]}, &pf, sizeof(pf), groups, 1, 1, true);
        if (l == 0 && !dump_dir.empty()) {
            cmd.flush();
            std::vector<uint16_t> tk(elems), tv(elems);
            uint64_t byte_off = (uint64_t)pos0 * dt * 2;
            ctx->download(draft_kv_k[dbase + (size_t)l], tk.data(), (uint64_t)elems * 2, byte_off);
            ctx->download(draft_kv_v[dbase + (size_t)l], tv.data(), (uint64_t)elems * 2, byte_off);
            FILE* fk = std::fopen((dump_dir + "/draft_k0.bin").c_str(), "wb");
            if (fk) { std::fwrite(tk.data(), 2, tk.size(), fk); std::fclose(fk); }
            FILE* fv = std::fopen((dump_dir + "/draft_v0.bin").c_str(), "wb");
            if (fv) { std::fwrite(tv.data(), 2, tv.size(), fv); std::fclose(fv); }
        }
    }
    draft_kv_mark_written(kv_slot, pos0, pos0 + T);
}

void Model::q8_gemm_draft(Cmd& cmd, VkBuf& W, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y, bool prequant, bool sync) {
    if (!prequant) throw std::runtime_error("q8_gemm_draft requires prequantized b_xq");
    if (W.ir_dtype != (uint32_t)DType::Q8_0)
        throw std::runtime_error("q8_gemm_draft unexpected weight dtype");
    if ((in % Q8_BLOCK) != 0u)
        throw std::runtime_error("q8_gemm_draft requires IN % 32 == 0");
    const bool off_ok = (uint64_t)out * (uint64_t)(in / 32u) * 9ull <= UINT32_MAX;
    if (wmma_ok && q8_wmma16_pf_ok && f16_unpack_hw_ok && tin >= 1u && tin <= 16u &&
        (in % 128u) == 0u && in <= 16384u && off_ok) {
        PC_Matmul pc{tin, in, out, 1.0f};
        cmd.dispatch(p_matmul_q8_wmma16_pf, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                     (out + 63u) / 64u, (tin + 15u) / 16u, 1, sync);
    } else if (wmma_ok && q8_wmma16_ok && tin >= 2u && tin <= 16u && (in % 128u) == 0u && in <= 16384u && off_ok) {
        PC_Matmul pc{tin, in, out, 1.0f};
        cmd.dispatch(p_matmul_q8_wmma16, {&W, &b_xq, &Y}, &pc, sizeof(pc),
                     (out + 63u) / 64u, (tin + 15u) / 16u, 1, sync);
    } else {
        q8_gemm(cmd, W, tin, in, out, Y, 1.0f, sync);
    }
}

void Model::draft_gemm(Cmd& cmd, VkBuf& W, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y, bool prequant, bool sync) {
    if (W.ir_dtype == (uint32_t)DType::Q8_0) {
        q8_gemm_draft(cmd, W, tin, in, out, Y, prequant, sync);
        return;
    }
    if (W.ir_dtype != (uint32_t)DType::Q4_AFFINE_G128)
        throw std::runtime_error("draft_gemm unexpected weight dtype");
    if (!prequant) throw std::runtime_error("draft_gemm Q4 requires prequantized b_xq4_data/b_xq4_meta");
    if (!q4_ok) throw std::runtime_error("draft_gemm Q4 requested but Q4 kernels not ready");
    if ((in % Q4_GROUP) != 0u) throw std::runtime_error("draft_gemm Q4 requires IN % 128 == 0");
    if ((W.q4_meta_off / 4ull) > UINT32_MAX || (W.q4_meta_stride / 4ull) > UINT32_MAX)
        throw std::runtime_error("draft_gemm Q4 meta offset/stride exceeds u32");
    PC_Q4 pc{tin, in, out, 1.0f, (uint32_t)(W.q4_meta_off / 4ull), (uint32_t)(W.q4_meta_stride / 4ull), W.q4_tiled ? 1u : 0u};
    if (W.q4_tiled) {
        if (tin == 1u && in <= 10240u && q4_scalar_tiled_ok) {
            cmd.dispatch(p_matmul_q4, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc), (out + 7u) / 8u, 1u, 1u, sync);
        } else if (tin <= 16u) {
            if (q4_wmma16_pf_bn32_ok && f16_unpack_hw_ok && p_matmul_q4_wmma16_pf_bn32.pipe != VK_NULL_HANDLE) {
                cmd.dispatch(p_matmul_q4_wmma16_pf_bn32, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                             (out + 31u) / 32u, (tin + 15u) / 16u, 1u, sync);
            } else if (q4_wmma16_pf_tiled_ok) {
                cmd.dispatch(p_matmul_q4_wmma16_pf, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                             (out + 63u) / 64u, (tin + 15u) / 16u, 1u, sync);
            } else if (q4_wmma16_tiled_ok) {
                cmd.dispatch(p_matmul_q4_wmma16, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                             (out + 63u) / 64u, (tin + 15u) / 16u, 1u, sync);
            } else if (q4_wmma_tiled_ok) {
                cmd.dispatch(p_matmul_q4_wmma, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                             (out + 63u) / 64u, (tin + 127u) / 128u, 1u, sync);
            } else {
                throw std::runtime_error("no tiled Q4 draft_gemm route available");
            }
        } else if (q4_wmma_tiled_ok) {
            cmd.dispatch(p_matmul_q4_wmma, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                         (out + 63u) / 64u, (tin + 127u) / 128u, 1u, sync);
        } else {
            throw std::runtime_error("no tiled Q4 prefill draft_gemm route available");
        }
    } else {
        if (tin == 1u && in <= 10240u) {
            cmd.dispatch(p_matmul_q4, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc), (out + 7u) / 8u, 1u, 1u, sync);
        } else if (tin <= 16u && q4_wmma16_pf_bn32_ok && f16_unpack_hw_ok && p_matmul_q4_wmma16_pf_bn32.pipe != VK_NULL_HANDLE) {
            cmd.dispatch(p_matmul_q4_wmma16_pf_bn32, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                         (out + 31u) / 32u, (tin + 15u) / 16u, 1u, sync);
        } else if (tin <= 16u && q4_wmma16_pf_ok) {
            cmd.dispatch(p_matmul_q4_wmma16_pf, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                         (out + 63u) / 64u, (tin + 15u) / 16u, 1u, sync);
        } else if (tin <= 16u && q4_wmma16_ok) {
            cmd.dispatch(p_matmul_q4_wmma16, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                         (out + 63u) / 64u, (tin + 15u) / 16u, 1u, sync);
        } else if (q4_wmma_ok && (out % 64u) == 0u) {
            cmd.dispatch(p_matmul_q4_wmma, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                         (out + 63u) / 64u, (tin + 127u) / 128u, 1u, sync);
        } else if (in <= 10240u) {
            cmd.dispatch(p_matmul_q4, {&W, &W, &b_xq4_data, &b_xq4_meta, &Y}, &pc, sizeof(pc),
                         (out + 7u) / 8u, tin, 1u, sync);
        } else {
            throw std::runtime_error("draft_gemm Q4 IN > 10240 requires WMMA Q4 pipeline");
        }
    }
}

void Model::draft_block_forward_nolh(Cmd& cmd, int id_last, int T, int pos0, int kv_slot) {
    if (!draft) throw std::runtime_error("draft_block_forward without draft model");
    DraftModel& D = *draft;
    const int n_dslots = std::max(1, draft_kv_slots);
    if (kv_slot < 0 || kv_slot >= n_dslots)
        throw std::runtime_error("draft_block_forward kv_slot out of range");
    const size_t dbase = (size_t)kv_slot * (size_t)D.n_layers;
    const uint32_t H = (uint32_t)D.hidden;
    const uint32_t FF = (uint32_t)D.ff;
    const uint32_t NH = (uint32_t)D.n_heads;
    const uint32_t NKV = (uint32_t)D.n_kv;
    const uint32_t HD = (uint32_t)D.head_dim;
    const uint32_t dt = NKV * HD;
    const uint32_t swa = (uint32_t)D.sliding_window;
    if (T <= 0 || T > D.block_size) throw std::runtime_error("draft block T out of range");
    if (pos0 < 0 || (uint64_t)pos0 + (uint64_t)T > (uint64_t)MAX_SEQ)
        throw std::runtime_error("draft block pos0+T exceeds MAX_SEQ");
    if (id_last < 0 || id_last >= cfg.vocab)
        throw std::runtime_error("draft block id_last out of vocab range");
    if (T > 1 && (D.mask_token_id < 0 || D.mask_token_id >= cfg.vocab))
        throw std::runtime_error("draft block mask_token_id out of vocab range");
    if ((H % Q8_BLOCK) != 0u || (FF % Q8_BLOCK) != 0u || ((NH * HD) % Q8_BLOCK) != 0u)
        throw std::runtime_error("draft block requires Q8-aligned widths");
    std::vector<int32_t> ids((size_t)T);
    ids[0] = id_last;
    for (int t = 1; t < T; ++t) ids[t] = D.mask_token_id;
    ctx->upload(b_draft_ids, ids.data(), (uint64_t)T * 4);
    auto dump_ctx = [&](const char* tag) {
        if (dump_dir.empty()) return;
        cmd.flush();
        uint64_t bytes_all = (uint64_t)pos0 * dt * 2;
        if (bytes_all == 0) return;
        std::vector<uint8_t> tmp((size_t)bytes_all);
        for (int l = 0; l < D.n_layers; ++l) {
            ctx->download(draft_kv_k[dbase + (size_t)l], tmp.data(), bytes_all, 0);
            std::string p = dump_dir + "/draft_ctx_k" + std::to_string(l) + "_" + tag + ".bin";
            FILE* f = std::fopen(p.c_str(), "wb");
            if (f) { std::fwrite(tmp.data(), 1, tmp.size(), f); std::fclose(f); }
            ctx->download(draft_kv_v[dbase + (size_t)l], tmp.data(), bytes_all, 0);
            p = dump_dir + "/draft_ctx_v" + std::to_string(l) + "_" + tag + ".bin";
            f = std::fopen(p.c_str(), "wb");
            if (f) { std::fwrite(tmp.data(), 1, tmp.size(), f); std::fclose(f); }
        }
    };
    auto dump_buf = [&](VkBuf& buf, size_t nfloats, const std::string& name) {
        if (dump_dir.empty()) return;
        cmd.flush();
        std::vector<float> tmp(nfloats);
        ctx->download(buf, tmp.data(), nfloats * 4);
        FILE* f = std::fopen((dump_dir + "/" + name + ".bin").c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 4, nfloats, f); std::fclose(f); }
    };
    dump_ctx("before");
    // shared target embedding gather, scaled by draft embedding_scale
    if (top.embed->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) {
        PC_EmbedQ4 pec{(uint32_t)T, H, D.embedding_scale,
                       (uint32_t)(top.embed->q4_meta_off / 4), (uint32_t)(top.embed->q4_meta_stride / 4), top.embed->q4_tiled ? 1u : 0u};
        cmd.dispatch(p_embed_q4, {top.embed, top.embed, &b_draft_ids, &b_draft_x}, &pec, sizeof(pec), (uint32_t)T, 1, 1);
        if (top.embed->q4_tiled) ++q4_ct_embed_t; else ++q4_ct_embed_r;
    } else if (top.embed->ir_dtype == (uint32_t)DType::Q8_0) {
        PC_Embed pec{(uint32_t)T, H, D.embedding_scale};
        cmd.dispatch(p_embed, {top.embed, &b_draft_ids, &b_draft_x}, &pec, sizeof(pec), (uint32_t)T, 1, 1);
    } else {
        throw std::runtime_error("draft requires Q4/Q8 shared embed");
    }
    const float kq_scale = 1.0f / std::sqrt((float)HD);
    auto quant_q8 = [&](VkBuf& src, uint32_t tin, uint32_t in) {
        PC_QuantQ8 pq{tin, in};
        uint64_t blocks = (uint64_t)tin * (in / Q8_BLOCK);
        cmd.dispatch(p_quant_q8, {&src, &b_xq}, &pq, sizeof(pq), (uint32_t)((blocks + 3) / 4), 1, 1);
    };
    auto quant_q4 = [&](VkBuf& src, uint32_t tin, uint32_t in) {
        if ((in % Q4_GROUP) != 0u) throw std::runtime_error("draft quant_q4 requires IN % 128 == 0");
        PC_QuantQ4 pq{tin, in};
        uint32_t groups = tin * (in / Q4_GROUP);
        cmd.dispatch(p_quant_q4_act, {&src, &b_xq4_data, &b_xq4_meta}, &pq, sizeof(pq), groups, 1, 1);
    };
    const bool draft_indep = q8_wmma16_pf_ok && dump_dir.empty();
    for (int l = 0; l < D.n_layers; ++l) {
        DraftLayerW* w = &D.layers[l];
        {
            PC_RmsNorm pr{(uint32_t)T, H, D.rms_eps, 1u};
            cmd.dispatch(p_rmsnorm, {&b_draft_x, &b_draft_norm, w->attn_norm}, &pr, sizeof(pr), (uint32_t)T, 1, 1);
        }
        const bool qkv_need8 = (w->attn_q->ir_dtype == (uint32_t)DType::Q8_0) ||
                               (w->attn_k->ir_dtype == (uint32_t)DType::Q8_0) ||
                               (w->attn_v->ir_dtype == (uint32_t)DType::Q8_0);
        const bool qkv_need4 = (w->attn_q->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) ||
                               (w->attn_k->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) ||
                               (w->attn_v->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128);
        if (qkv_need8) quant_q8(b_draft_norm, (uint32_t)T, H);
        if (qkv_need4) quant_q4(b_draft_norm, (uint32_t)T, H);
        const bool qkv_indep = draft_indep || (qkv_need4 && dump_dir.empty());
        draft_gemm(cmd, *w->attn_q, (uint32_t)T, H, NH * HD, b_draft_q, true, !qkv_indep);
        draft_gemm(cmd, *w->attn_k, (uint32_t)T, H, dt, b_draft_knoise, true, !qkv_indep);
        draft_gemm(cmd, *w->attn_v, (uint32_t)T, H, dt, b_draft_vnoise, true, true);
        VkBuf* qout = fast_draft_norm ? &b_draft_q : &b_draft_qn;
        VkBuf* kout = fast_draft_norm ? &b_draft_knoise : &b_draft_k;
        if (draft_indep) {
            PC_RmsNorm prq{(uint32_t)(T * NH), HD, D.rms_eps, 1u};
            cmd.dispatch(p_rmsnorm, {&b_draft_q, qout, w->attn_q_norm}, &prq, sizeof(prq),
                         (uint32_t)(T * NH), 1, 1, false);
            PC_RmsNorm prk{(uint32_t)(T * NKV), HD, D.rms_eps, 1u};
            cmd.dispatch(p_rmsnorm, {&b_draft_knoise, kout, w->attn_k_norm}, &prk, sizeof(prk),
                         (uint32_t)(T * NKV), 1, 1, true);
            PC_Rope roq{(uint32_t)T, NH, HD, HD / 2u, D.rope_theta, (uint32_t)pos0};
            uint32_t gq = ((uint32_t)T * NH * (HD / 2u) + 63u) / 64u;
            cmd.dispatch(p_rope, {qout}, &roq, sizeof(roq), gq, 1, 1, false);
            PC_Rope rok{(uint32_t)T, NKV, HD, HD / 2u, D.rope_theta, (uint32_t)pos0};
            uint32_t gk = ((uint32_t)T * NKV * (HD / 2u) + 63u) / 64u;
            cmd.dispatch(p_rope, {kout}, &rok, sizeof(rok), gk, 1, 1, true);
        } else {
            {
                PC_RmsNorm pr{(uint32_t)(T * NH), HD, D.rms_eps, 1u};
                cmd.dispatch(p_rmsnorm, {&b_draft_q, qout, w->attn_q_norm}, &pr, sizeof(pr),
                             (uint32_t)(T * NH), 1, 1);
            }
            {
                PC_Rope pr{(uint32_t)T, NH, HD, HD / 2u, D.rope_theta, (uint32_t)pos0};
                uint32_t groups = ((uint32_t)T * NH * (HD / 2u) + 63u) / 64u;
                cmd.dispatch(p_rope, {qout}, &pr, sizeof(pr), groups, 1, 1);
                if (l == 0) dump_buf(*qout, (size_t)T * NH * HD, "draft_q");
            }
            {
                PC_RmsNorm pr{(uint32_t)(T * NKV), HD, D.rms_eps, 1u};
                cmd.dispatch(p_rmsnorm, {&b_draft_knoise, kout, w->attn_k_norm}, &pr, sizeof(pr),
                             (uint32_t)(T * NKV), 1, 1);
            }
            {
                PC_Rope pr{(uint32_t)T, NKV, HD, HD / 2u, D.rope_theta, (uint32_t)pos0};
                uint32_t groups = ((uint32_t)T * NKV * (HD / 2u) + 63u) / 64u;
                cmd.dispatch(p_rope, {kout}, &pr, sizeof(pr), groups, 1, 1);
            }
        }
        {
            uint32_t ctx_min = 0u;
            if (prefix_lazy_draft_kv) {
                int lo = (kv_slot < (int)draft_kv_valid_lo.size()) ? draft_kv_valid_lo[(size_t)kv_slot] : 0;
                int hi = (kv_slot < (int)draft_kv_valid_hi.size()) ? draft_kv_valid_hi[(size_t)kv_slot] : 0;
                if (lo >= hi || hi < pos0) {
                    ctx_min = (uint32_t)pos0;
                } else {
                    ctx_min = (uint32_t)std::max(0, lo);
                }
            }
            PC_DraftAttn pa{(uint32_t)T, NH, NKV, MAX_SEQ, (uint32_t)pos0, swa, kq_scale, ctx_min};
            const bool use_draft_v2 = batch_verify_attn && draft_attn_v2_ok && f16_unpack_hw_ok &&
                                      T >= 1 && T <= 8 && NH == 32u && NKV == 8u && HD == 128u &&
                                      p_draft_attn_d128_v2.pipe != VK_NULL_HANDLE;
            if (use_draft_v2) {
                const uint32_t ntiles = ((uint32_t)T + 3u) / 4u;
                cmd.dispatch(p_draft_attn_d128_v2, {qout, &draft_kv_k[dbase + (size_t)l], &draft_kv_v[dbase + (size_t)l], kout, &b_draft_vnoise, &b_draft_attn},
                             &pa, sizeof(pa), ntiles * NKV, 1, 1);
            } else {
                cmd.dispatch(p_draft_attn, {qout, &draft_kv_k[dbase + (size_t)l], &draft_kv_v[dbase + (size_t)l], kout, &b_draft_vnoise, &b_draft_attn},
                             &pa, sizeof(pa), (uint32_t)((T * NH + 7) / 8), 1, 1);
            }
            if (l == 0) dump_buf(b_draft_attn, (size_t)T * NH * HD, "draft_attn0");
        }
        if (w->attn_output->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) quant_q4(b_draft_attn, (uint32_t)T, NH * HD);
        else quant_q8(b_draft_attn, (uint32_t)T, NH * HD);
        draft_gemm(cmd, *w->attn_output, (uint32_t)T, NH * HD, H, b_draft_o, true);
        if (l == 0) dump_buf(b_draft_o, (size_t)T * H, "draft_oproj0");
        {
            PC_Add pc{(uint32_t)(T * H)};
            cmd.dispatch(p_add, {&b_draft_x, &b_draft_o}, &pc, sizeof(pc), (uint32_t)((T * H + 255) / 256), 1, 1);
        }
        {
            PC_RmsNorm pr{(uint32_t)T, H, D.rms_eps, 1u};
            cmd.dispatch(p_rmsnorm, {&b_draft_x, &b_draft_norm, w->ffn_norm}, &pr, sizeof(pr), (uint32_t)T, 1, 1);
        }
        const bool gu_need8 = (w->ffn_gate->ir_dtype == (uint32_t)DType::Q8_0) ||
                              (w->ffn_up->ir_dtype == (uint32_t)DType::Q8_0);
        const bool gu_need4 = (w->ffn_gate->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) ||
                              (w->ffn_up->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128);
        if (gu_need8) quant_q8(b_draft_norm, (uint32_t)T, H);
        if (gu_need4) quant_q4(b_draft_norm, (uint32_t)T, H);
        const bool gu_indep = draft_indep || (gu_need4 && dump_dir.empty());
        draft_gemm(cmd, *w->ffn_gate, (uint32_t)T, H, FF, b_draft_gate, true, !gu_indep);
        draft_gemm(cmd, *w->ffn_up, (uint32_t)T, H, FF, b_draft_up, true, true);
        if (l == 0) { dump_buf(b_draft_gate, (size_t)T * FF, "draft_gate0"); dump_buf(b_draft_up, (size_t)T * FF, "draft_up0"); }
        if (w->ffn_down->ir_dtype == (uint32_t)DType::Q4_AFFINE_G128) {
            if (!silu_mul_quant_q4_ok || (FF % Q4_GROUP) != 0u)
                throw std::runtime_error("draft Q4 ffn_down requires silu_mul_quant_q4_ok and FF % 128 == 0");
            PC_QuantQ4 pc{(uint32_t)T, FF};
            uint32_t groups = (uint32_t)T * (FF / Q4_GROUP);
            cmd.dispatch(p_silu_mul_quant_q4, {&b_draft_gate, &b_draft_up, &b_xq4_data, &b_xq4_meta}, &pc, sizeof(pc), groups, 1, 1);
        } else {
            PC_QuantQ8 pc{(uint32_t)T, FF};
            uint32_t groups = (uint32_t)((T * (int)(FF / Q8_BLOCK) + 3) / 4);
            cmd.dispatch(p_silu_mul_quant_q8, {&b_draft_gate, &b_draft_up, &b_xq}, &pc, sizeof(pc), groups, 1, 1);
        }
        draft_gemm(cmd, *w->ffn_down, (uint32_t)T, FF, H, b_draft_o, true);
        {
            PC_Add pc{(uint32_t)(T * H)};
            cmd.dispatch(p_add, {&b_draft_x, &b_draft_o}, &pc, sizeof(pc), (uint32_t)((T * H + 255) / 256), 1, 1);
        }
        if (!dump_dir.empty()) {
            cmd.flush();
            std::vector<float> tmp((size_t)T * H);
            ctx->download(b_draft_x, tmp.data(), tmp.size() * 4);
            FILE* f = std::fopen((dump_dir + "/draft_lout_" + std::to_string(l) + ".bin").c_str(), "wb");
            if (f) { std::fwrite(tmp.data(), 4, tmp.size(), f); std::fclose(f); }
        }
    }
    {
        PC_RmsNorm pr{(uint32_t)T, H, D.rms_eps, 1u};
        cmd.dispatch(p_rmsnorm, {&b_draft_x, &b_draft_out, D.output_norm}, &pr, sizeof(pr), (uint32_t)T, 1, 1);
    }
    if (!dump_dir.empty()) {
        cmd.flush();
        std::vector<float> tmp((size_t)T * H);
        ctx->download(b_draft_out, tmp.data(), tmp.size() * 4);
        FILE* f = std::fopen((dump_dir + "/draft_out.bin").c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 4, tmp.size(), f); std::fclose(f); }
    }
    dump_ctx("after");
}

std::vector<float> Model::draft_block_forward(Cmd& cmd, int id_last, int T, int pos0, int kv_slot) {
    draft_block_forward_nolh(cmd, id_last, T, pos0, kv_slot);
    return lm_head_rows_from(cmd, b_draft_out, 0, T, false);
}

struct PC_SpecRowStats {
    uint32_t pass;
    uint32_t rows;
    uint32_t vocab;
    uint32_t top_k;
    uint32_t wgs;
    float softcap;
    uint32_t flags;
    uint32_t mask_words;
    uint32_t mask_row0;
    uint32_t logits_row0;
    uint32_t o_cand;
    uint32_t o_tie;
    uint32_t o_keys;
};
struct PC_SpecRowStatsV2 {
    uint32_t pass;
    uint32_t rows;
    uint32_t vocab;
    uint32_t top_k;
    uint32_t wgs;
    float softcap;
    uint32_t flags;
    uint32_t mask_words;
    uint32_t mask_row0;
    uint32_t logits_row0;
    uint32_t o_cand;
    uint32_t o_hist;
    uint32_t o_bucket;
    uint32_t o_keys;
};
struct PC_SpecRowStatsV2Fin {
    uint32_t rows;
    uint32_t vocab;
    uint32_t top_k;
    uint32_t o_cand;
    uint32_t o_bucket;
    uint32_t o_keys;
};
struct PC_SpecReject {
    uint32_t mode;
    uint32_t rows;
    uint32_t top_k;
    float temp;
    float top_p;
    float min_p;
    uint32_t rng_start;
    uint32_t out_row0;
    uint32_t o_cand;
    uint32_t o_qids;
    uint32_t o_qp;
    uint32_t o_qlen;
};

Model::SpecLayout Model::spec_layout_for(uint32_t vocab, uint32_t rows, bool fast_stats) {
    Model::SpecLayout L{};
    L.state_words = 0u;
    uint64_t off = (uint64_t)rows * 8ull;          // state
    L.o_cand = (uint32_t)off; off += (uint64_t)rows * 1024ull; // 512 x (key,id)
    L.o_qids = (uint32_t)off; off += (uint64_t)rows * 512ull;  // q ids
    L.o_qp = (uint32_t)off; off += (uint64_t)rows * 512ull;    // q probs
    L.o_qlen = (uint32_t)off; off += (uint64_t)rows * 1ull;    // q len
    L.o_tie = (uint32_t)off; off += (uint64_t)rows * 64ull;    // per-chunk tie counts
    if (fast_stats) {
        L.o_hist = (uint32_t)off; off += (uint64_t)rows * 2048ull;   // 11-bit bucket histogram
        L.o_bucket = (uint32_t)off; off += (uint64_t)rows * 8192ull; // <=4096 x (key,id) boundary bucket
    }
    L.o_keys = (uint32_t)off; off += (uint64_t)rows * (uint64_t)vocab; // ordered keys
    L.total_words = (uint32_t)off;
    return L;
}

static void spec_dispatch_row_stats_v2(Cmd& cmd, Pipeline& pmain, Pipeline& pfin,
                                       VkBuf& logits, VkBuf& stats, VkBuf& mask,
                                       uint32_t V, uint32_t rows, uint32_t top_k, float softcap,
                                       bool use_mask, uint32_t mask_words, uint32_t mask_row0,
                                       uint32_t logits_row0, const Model::SpecLayout& L) {
    const uint32_t wgs = 64u;
    PC_SpecRowStatsV2 pc{};
    pc.rows = rows;
    pc.vocab = V;
    pc.top_k = top_k;
    pc.wgs = wgs;
    pc.softcap = softcap;
    pc.flags = use_mask ? 1u : 0u;
    pc.mask_words = mask_words;
    pc.mask_row0 = mask_row0;
    pc.logits_row0 = logits_row0;
    pc.o_cand = L.o_cand;
    pc.o_hist = L.o_hist;
    pc.o_bucket = L.o_bucket;
    pc.o_keys = L.o_keys;
    pc.pass = 0u;
    cmd.dispatch(pmain, {&logits, &stats, &mask}, &pc, sizeof(pc), rows, 1u, 1u);
    pc.pass = 1u;
    cmd.dispatch(pmain, {&logits, &stats, &mask}, &pc, sizeof(pc), wgs, rows, 1u);
    pc.pass = 2u;
    cmd.dispatch(pmain, {&logits, &stats, &mask}, &pc, sizeof(pc), rows, 1u, 1u);
    pc.pass = 3u;
    cmd.dispatch(pmain, {&logits, &stats, &mask}, &pc, sizeof(pc), wgs, rows, 1u);
    PC_SpecRowStatsV2Fin pcf{rows, V, top_k, L.o_cand, L.o_bucket, L.o_keys};
    cmd.dispatch(pfin, {&stats}, &pcf, sizeof(pcf), rows, 1u, 1u);
}

static void spec_dispatch_row_stats(Cmd& cmd, Pipeline& pipe, VkBuf& logits, VkBuf& stats, VkBuf& mask,
                                    uint32_t V, uint32_t rows, uint32_t top_k, float softcap,
                                    bool use_mask, uint32_t mask_words, uint32_t mask_row0,
                                    uint32_t logits_row0, const Model::SpecLayout& L) {
    const uint32_t wgs = 64u;
    PC_SpecRowStats pc{};
    pc.rows = rows;
    pc.vocab = V;
    pc.top_k = top_k;
    pc.wgs = wgs;
    pc.softcap = softcap;
    pc.flags = use_mask ? 1u : 0u;
    pc.mask_words = mask_words;
    pc.mask_row0 = mask_row0;
    pc.logits_row0 = logits_row0;
    pc.o_cand = L.o_cand;
    pc.o_tie = L.o_tie;
    pc.o_keys = L.o_keys;
    pc.pass = 0u;
    cmd.dispatch(pipe, {&logits, &stats, &mask}, &pc, sizeof(pc), wgs, rows, 1);
    for (uint32_t p = 1u; p <= 4u; ++p) {
        pc.pass = p;
        cmd.dispatch(pipe, {&logits, &stats, &mask}, &pc, sizeof(pc), rows, 1, 1);
    }
    pc.pass = 5u;
    cmd.dispatch(pipe, {&logits, &stats, &mask}, &pc, sizeof(pc), wgs, rows, 1);
    pc.pass = 6u;
    cmd.dispatch(pipe, {&logits, &stats, &mask}, &pc, sizeof(pc), wgs, rows, 1);
}

static void spec_dispatch_reject(Cmd& cmd, Pipeline& pipe, VkBuf& stats, VkBuf& out, VkBuf& rng,
                                 VkBuf& in, uint32_t mode, uint32_t rows, uint32_t top_k,
                                 float temp, float top_p, float min_p, uint32_t rng_start,
                                 uint32_t out_row0, const Model::SpecLayout& L) {
    PC_SpecReject pc{};
    pc.mode = mode;
    pc.rows = rows;
    pc.top_k = top_k;
    pc.temp = temp;
    pc.top_p = top_p;
    pc.min_p = min_p;
    pc.rng_start = rng_start;
    pc.out_row0 = out_row0;
    pc.o_cand = L.o_cand;
    pc.o_qids = L.o_qids;
    pc.o_qp = L.o_qp;
    pc.o_qlen = L.o_qlen;
    cmd.dispatch(pipe, {&stats, &out, &rng, &in}, &pc, sizeof(pc), 1, 1, 1);
}

void Model::spec_row_stats(Cmd& cmd, int rows, int logits_row0, int mask_row0, int mask_words,
                           bool use_mask, bool softcap, int top_k) {
    if (!gpu_spec_sample) throw std::runtime_error("spec_row_stats called with GPU_SPEC_SAMPLE disabled");
    if (rows <= 0 || (uint32_t)rows > spec_rows || (uint64_t)logits_row0 + (uint64_t)rows > (uint64_t)LM_CHUNK)
        throw std::runtime_error("spec_row_stats rows/logits_row0 out of range");
    if (top_k <= 0 || top_k > 512 || top_k > cfg.vocab)
        throw std::runtime_error("spec_row_stats top_k out of supported range");
    if (use_mask) {
        if ((uint32_t)mask_words != (((uint32_t)cfg.vocab + 31u) / 32u))
            throw std::runtime_error("spec_row_stats mask_words mismatch");
        if (mask_row0 < 0 || (uint32_t)mask_row0 + (uint32_t)rows > spec_rows)
            throw std::runtime_error("spec_row_stats mask_row0 out of range");
    }
    const float sc = (softcap && cfg.softcap > 0.0f) ? cfg.softcap : 0.0f;
    if (gpu_spec_fast_stats_ok && p_spec_row_stats_v2.pipe != VK_NULL_HANDLE &&
        p_spec_row_stats_v2_finalize.pipe != VK_NULL_HANDLE) {
        spec_dispatch_row_stats_v2(cmd, p_spec_row_stats_v2, p_spec_row_stats_v2_finalize,
                                   b_logits, b_spec_stats, b_gram_mask,
                                   (uint32_t)cfg.vocab, (uint32_t)rows, (uint32_t)top_k, sc, use_mask,
                                   (uint32_t)std::max(1, mask_words), (uint32_t)std::max(0, mask_row0),
                                   (uint32_t)logits_row0, spec_layout);
    } else {
        spec_dispatch_row_stats(cmd, p_spec_row_stats, b_logits, b_spec_stats, b_gram_mask,
                                (uint32_t)cfg.vocab, (uint32_t)rows, (uint32_t)top_k, sc, use_mask,
                                (uint32_t)std::max(1, mask_words), (uint32_t)std::max(0, mask_row0),
                                (uint32_t)logits_row0, spec_layout);
    }
}

void Model::spec_draft_sample(Cmd& cmd, int rows, int top_k, float temp, float top_p, float min_p,
                              int rng_start, int out_row0) {
    if (!gpu_spec_sample) throw std::runtime_error("spec_draft_sample called with GPU_SPEC_SAMPLE disabled");
    // P2 #4: also bound out_row0 + rows against the stats q-region rows
    // (o_qids/o_qp/o_qlen have spec_rows entries before o_tie/o_keys) using
    // overflow-safe 64-bit arithmetic.
    if (rows <= 0 || (uint32_t)rows > spec_rows || out_row0 < 0 ||
        3ull * ((uint64_t)out_row0 + (uint64_t)rows) > 48ull ||
        (uint64_t)out_row0 + (uint64_t)rows > (uint64_t)spec_rows)
        throw std::runtime_error("spec_draft_sample rows/out_row0 out of range");
    if (rng_start < 0 || (uint64_t)rng_start + (uint64_t)rows > 64ull)
        throw std::runtime_error("spec_draft_sample rng_start out of range");
    if (top_k <= 0 || top_k > 512 || top_k > cfg.vocab)
        throw std::runtime_error("spec_draft_sample top_k out of supported range");
    spec_dispatch_reject(cmd, p_spec_reject, b_spec_stats, b_spec_out, b_spec_rng, b_spec_in,
                         0u, (uint32_t)rows, (uint32_t)top_k, temp, top_p, min_p,
                         (uint32_t)rng_start, (uint32_t)out_row0, spec_layout);
}

void Model::spec_verify_sample(Cmd& cmd, int m, int top_k, float temp, float top_p, float min_p,
                               int rng_start) {
    if (!gpu_spec_sample) throw std::runtime_error("spec_verify_sample called with GPU_SPEC_SAMPLE disabled");
    if (m < 0 || m > 16 || (uint64_t)m + 1ull > (uint64_t)spec_rows)
        throw std::runtime_error("spec_verify_sample m out of range");
    // P2 #3: rejection coins use rng_start + [0..m] plus the residual/bonus
    // draw (<= rng_start + m + 1); guard the max coin index with the
    // overflow-safe rng_start + m + 2 <= 64 check.
    if (m < 0 || rng_start < 0 || (uint64_t)rng_start + (uint64_t)m + 2ull > 64ull)
        throw std::runtime_error("spec_verify_sample rng_start out of range");
    if (top_k <= 0 || top_k > 512 || top_k > cfg.vocab)
        throw std::runtime_error("spec_verify_sample top_k out of supported range");
    spec_dispatch_reject(cmd, p_spec_reject, b_spec_stats, b_spec_out, b_spec_rng, b_spec_in,
                         1u, (uint32_t)m, (uint32_t)top_k, temp, top_p, min_p,
                         (uint32_t)rng_start, 0u, spec_layout);
}

void Model::spec_upload_rng(const double* u, int count) {
    if (!b_spec_rng.mapped) throw std::runtime_error("spec rng buffer not mapped");
    if (count <= 0 || count > 64) throw std::runtime_error("spec rng count out of range");
    ctx->upload(b_spec_rng, u, (uint64_t)count * 8ull);
}
void Model::spec_upload_drafts(const int32_t* ids, int count) {
    if (!b_spec_in.mapped) throw std::runtime_error("spec drafts buffer not mapped");
    if (count < 0 || count > 16) throw std::runtime_error("spec drafts count out of range");
    if (count > 0) ctx->upload(b_spec_in, ids, (uint64_t)count * 4ull);
}
void Model::spec_upload_mask(const uint32_t* bits, int rows, int mask_words) {
    if (!b_gram_mask.mapped) throw std::runtime_error("spec mask buffer not mapped");
    if (rows <= 0 || (uint32_t)rows > spec_rows || mask_words <= 0 ||
        mask_words != (int)(((uint32_t)cfg.vocab + 31u) / 32u))
        throw std::runtime_error("spec mask upload out of range");
    ctx->upload(b_gram_mask, bits, (uint64_t)rows * (uint64_t)mask_words * 4ull);
}
void Model::spec_read_out(uint32_t* dst, int nwords) {
    if (nwords <= 0 || nwords > 64) throw std::runtime_error("spec_read_out nwords out of range");
    ctx->download(b_spec_out, dst, (uint64_t)nwords * 4ull);
}
void Model::spec_read_q(int row, int n, int32_t* ids, float* p, uint32_t* len) {
    if (!b_spec_stats.buf) throw std::runtime_error("spec stats buffer missing");
    int lim = std::min(n, 512);
    ctx->download(b_spec_stats, ids, (uint64_t)lim * 4ull,
                  (uint64_t)(spec_layout.o_qids + (uint32_t)row * 512u) * 4ull);
    ctx->download(b_spec_stats, p, (uint64_t)lim * 4ull,
                  (uint64_t)(spec_layout.o_qp + (uint32_t)row * 512u) * 4ull);
    uint32_t l = 0;
    ctx->download(b_spec_stats, &l, 4ull, (uint64_t)(spec_layout.o_qlen + (uint32_t)row) * 4ull);
    *len = l;
}

bool Model::selftest_spec_sample(bool use_v2) {
    if (!ctx || p_spec_row_stats.pipe == VK_NULL_HANDLE || p_spec_reject.pipe == VK_NULL_HANDLE ||
        p_softcap.pipe == VK_NULL_HANDLE) {
        std::fprintf(stderr, "  spec sample selftest prerequisites missing\n");
        return false;
    }
    if (use_v2 && (p_spec_row_stats_v2.pipe == VK_NULL_HANDLE ||
                   p_spec_row_stats_v2_finalize.pipe == VK_NULL_HANDLE)) {
        std::fprintf(stderr, "  spec sample v2 selftest prerequisites missing\n");
        return false;
    }
    auto dispatch_stats = [&](Cmd& cmd, uint32_t V, uint32_t rows, uint32_t top_k, float sc,
                              bool use_mask, uint32_t mwords, uint32_t mrow0, uint32_t lrow0,
                              const SpecLayout& L) {
        if (use_v2) {
            spec_dispatch_row_stats_v2(cmd, p_spec_row_stats_v2, p_spec_row_stats_v2_finalize,
                                       b_logits, b_spec_stats, b_gram_mask, V, rows, top_k, sc,
                                       use_mask, mwords, mrow0, lrow0, L);
        } else {
            spec_dispatch_row_stats(cmd, p_spec_row_stats, b_logits, b_spec_stats, b_gram_mask,
                                    V, rows, top_k, sc, use_mask, mwords, mrow0, lrow0, L);
        }
    };
    if (b_spec_stats.bytes < 4096 || b_spec_out.bytes < 256 || b_spec_rng.bytes < 64ull * 8ull ||
        b_spec_in.bytes < 16ull * 4ull || b_gram_mask.bytes < 4096 || b_logits.bytes < 4096) {
        std::fprintf(stderr, "  spec sample selftest buffers too small\n");
        return false;
    }
    const int Vfull = cfg.vocab;
    const int Vsmall = std::min(Vfull, 8192);
    if (Vsmall < 64) {
        std::fprintf(stderr, "  spec sample selftest FAIL (vocab too small: %d); failing closed\n", Vsmall);
        return false;
    }
    const int max_v = Vfull;
    const uint32_t mask_words_small = ((uint32_t)Vsmall + 31u) / 32u;
    const uint32_t mask_words_full = ((uint32_t)Vfull + 31u) / 32u;
    const SpecLayout Ls = spec_layout_for((uint32_t)Vsmall, 3u, use_v2);
    const SpecLayout Lf = spec_layout_for((uint32_t)Vfull, 3u, use_v2);
    if ((uint64_t)Ls.total_words * 4ull > b_spec_stats.bytes) {
        std::fprintf(stderr, "  spec sample selftest stats buffer too small for V=%d\n", Vsmall);
        return false;
    }
    if (Vfull > Vsmall && (uint64_t)Lf.total_words * 4ull > b_spec_stats.bytes) {
        std::fprintf(stderr, "  spec sample selftest stats buffer too small for V=%d\n", Vfull);
        return false;
    }
    if ((uint64_t)3ull * mask_words_small * 4ull > b_gram_mask.bytes ||
        (uint64_t)3ull * mask_words_full * 4ull > b_gram_mask.bytes) {
        std::fprintf(stderr, "  spec sample selftest mask buffer too small\n");
        return false;
    }
    // Fail-closed eligibility checks (top_k=0 / >512 must never use the GPU path).
    if (gpu_spec_eligible(0, 1.0f) || gpu_spec_eligible(513, 1.0f) || gpu_spec_eligible(40, 1.1f)) {
        std::fprintf(stderr, "  spec sample selftest fail-closed eligibility FAIL\n");
        return false;
    }

    struct Case {
        const char* name;
        int top_k;
        float top_p;
        float min_p;
        bool softcap;
        bool use_mask;
        int kind; // 0 normal, 1 ties, 2 all-inf, 3 inf-ties, 4 mask, 5 nan, 6 greedy, 7 keep1
        uint32_t seed;
    };
    std::vector<Case> cases;
    const int kvals[2] = {40, 50};
    const float pvals[2] = {1.0f, 0.95f};
    const float mvals[2] = {0.0f, 0.05f};
    const bool svals[2] = {false, true};
    uint32_t cseed = 1;
    for (int ki = 0; ki < 2; ++ki)
        for (int pi = 0; pi < 2; ++pi)
            for (int mi = 0; mi < 2; ++mi)
                for (int si = 0; si < 2; ++si) {
                    // Two seeded rows per parameter combo = 32 base rows.
                    for (int rep = 0; rep < 2; ++rep) {
                        Case c{};
                        c.name = "grid";
                        c.top_k = kvals[ki];
                        c.top_p = pvals[pi];
                        c.min_p = mvals[mi];
                        c.softcap = svals[si];
                        c.use_mask = false;
                        c.kind = 0;
                        c.seed = cseed++;
                        cases.push_back(c);
                    }
                }
    cases.push_back({"ties", 50, 1.0f, 0.0f, false, false, 1, cseed++});
    cases.push_back({"all-inf", 40, 0.95f, 0.0f, false, false, 2, cseed++});
    cases.push_back({"inf-ties", 40, 1.0f, 0.0f, false, false, 3, cseed++});
    cases.push_back({"grammar-mask", 50, 0.95f, 0.05f, true, true, 4, cseed++});
    cases.push_back({"nan", 40, 0.95f, 0.0f, false, false, 5, cseed++});
    cases.push_back({"greedy-temp0", 50, 1.0f, 0.0f, true, false, 6, cseed++});
    cases.push_back({"keep1-minp", 50, 1.0f, 0.9f, false, false, 7, cseed++});
    cases.push_back({"overflow-bucket", 50, 1.0f, 0.0f, false, false, 8, cseed++});

    VkBuf btmp = ctx->create_buffer((uint64_t)max_v * 4ull, false);
    struct BufGuard {
        VkCtx* c; VkBuf* b;
        ~BufGuard() { if (c && b) c->destroy_buffer(*b); }
    } btmp_guard{ctx, &btmp};

    auto sample_with_u = [](const SampleDist& d, double u) -> int32_t {
        if (d.ids.empty()) return -1;
        double acc = 0.0;
        int chosen = (int)d.ids.size() - 1;
        for (size_t i = 0; i < d.ids.size(); ++i) {
            acc += (double)d.p[i];
            if (u < acc) { chosen = (int)i; break; }
        }
        return d.ids[chosen];
    };
    auto dist_lookup = [](const SampleDist& d, int32_t id) -> float {
        for (size_t i = 0; i < d.ids.size(); ++i) if (d.ids[i] == id) return d.p[i];
        return 0.0f;
    };
    auto sample_residual_u = [&](const SampleDist& pd, const SampleDist& qd, double u) -> int32_t {
        SampleDist rd;
        double norm = 0.0;
        for (size_t i = 0; i < pd.ids.size(); ++i) {
            float w = pd.p[i] - dist_lookup(qd, pd.ids[i]);
            if (w > 0.0f) { rd.ids.push_back(pd.ids[i]); rd.p.push_back(w); norm += (double)w; }
        }
        if (rd.ids.empty() || norm <= 0.0) return sample_with_u(pd, u);
        for (size_t i = 0; i < rd.p.size(); ++i) rd.p[i] = (float)((double)rd.p[i] / norm);
        return sample_with_u(rd, u);
    };
    auto apply_mask_ref = [](std::vector<float>& row, const std::vector<uint32_t>& mbits, int V) {
        const float ninf = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (((mbits[(size_t)i >> 5] >> (i & 31)) & 1u) == 0u) row[(size_t)i] = ninf;
            if (std::isnan(row[(size_t)i])) row[(size_t)i] = ninf;
        }
    };
    // Run p_softcap shader on `rows` raw rows (stride V) -> ref rows (softcapped).
    // Must honor the per-case `softcap` flag exactly like the GPU path's
    // `sc = (softcap && cfg.softcap > 0) ? cfg.softcap : 0`; otherwise cases
    // with softcap=false would be compared against a softcapped reference.
    auto softcap_ref = [&](const std::vector<float>& raw, int rows, int V, bool softcap,
                           std::vector<float>& out) -> bool {
        if (!softcap || cfg.softcap <= 0.0f) { out = raw; return true; }
        ctx->upload(btmp, raw.data(), (uint64_t)rows * (uint64_t)V * 4ull);
        {
            Cmd c(*ctx);
            PC_Softcap psc{(uint32_t)((uint64_t)rows * (uint64_t)V), cfg.softcap};
            uint32_t groups = (uint32_t)(((uint64_t)rows * (uint64_t)V + 255ull) / 256ull);
            c.dispatch(p_softcap, {&btmp}, &psc, sizeof(psc), groups, 1, 1);
            c.submit_wait();
        }
        out.resize((size_t)rows * V);
        ctx->download(btmp, out.data(), (uint64_t)rows * (uint64_t)V * 4ull);
        return true;
    };

    auto gen_row = [&](int V, const Case& c, uint32_t tag) -> std::vector<float> {
        std::vector<float> r((size_t)V);
        const uint32_t s = c.seed * 131u + tag * 17u + 3u;
        for (int i = 0; i < V; ++i) {
            float x = std::sin((float)i * 0.0137f + (float)(s % 97u) * 0.11f) * 3.1f
                    + std::cos((float)i * 0.0041f + (float)(s % 53u) * 0.07f) * 1.7f
                    + ((i % 211 == (int)(s % 211u)) ? 4.3f : 0.0f);
            r[(size_t)i] = x;
        }
        return r;
    };

    auto fail = [&](const Case& c, const char* what) {
        std::fprintf(stderr, "  spec selftest FAIL case=%s (%s) top_k=%d top_p=%.2f min_p=%.2f softcap=%d\n",
                     c.name, what, c.top_k, c.top_p, c.min_p, (int)c.softcap);
    };

    int tested = 0;
    bool ok = true;
    const double uni[4] = {0.3728, 0.7112, 0.1934, 0.5000};
    std::vector<int32_t> g_ids(512);
    std::vector<float> g_p(512);

    for (const Case& c : cases) {
        const int V = Vsmall;
        const uint32_t mwords = mask_words_small;
        std::vector<float> raw = gen_row(V, c, 0);
        std::vector<uint32_t> mbits;
        if (c.use_mask) {
            mbits.assign(mwords, 0xFFFFFFFFu);
            for (int id = 0; id < V; ++id) {
                bool keep = (id % 7 != 2) && (id % 13 != 5);
                if (!keep) mbits[(size_t)id >> 5] &= ~(1u << (id & 31));
            }
            if ((V & 31) != 0) mbits[mwords - 1] &= ((1u << (V & 31)) - 1u);
        }
        if (c.kind == 1) {
            // Exact ties entirely inside top-k: 5 equal maxima + distinct tail.
            raw.assign((size_t)V, 0.0f);
            for (int i = 0; i < V; ++i) raw[(size_t)i] = 1.0f - (float)i * 1e-4f;
            for (int t = 0; t < 5; ++t) raw[(size_t)(20 + t)] = 8.0f;
            raw[0] = 7.5f;
        } else if (c.kind == 2) {
            raw.assign((size_t)V, -std::numeric_limits<float>::infinity());
        } else if (c.kind == 3) {
            raw.assign((size_t)V, 0.0f);
            for (int i = 0; i < V; ++i) raw[(size_t)i] = 0.25f - (float)i * 1e-4f;
            raw[17] = std::numeric_limits<float>::infinity();
            raw[99] = std::numeric_limits<float>::infinity();
            raw[301] = std::numeric_limits<float>::infinity();
        } else if (c.kind == 5) {
            for (int i = 0; i < V; i += 29) raw[(size_t)i] = std::numeric_limits<float>::quiet_NaN();
            raw[1234] = 9.5f; // unique finite max
        } else if (c.kind == 7) {
            raw.assign((size_t)V, 0.0f);
            raw[55] = 9.0f; // keep1 via huge min_p
        } else if (c.kind == 8) {
            // Forces N_bucket > 4096 inside [1.0, 1.25) with top_p=1.0, min_p=0.0 so
            // spec_row_stats_v2_finalize's overflow==1 radix + tie collect is verified against qcpu.
            raw.assign((size_t)V, 1.0f);
            for (int i = 0; i < 60; ++i) raw[(size_t)(100 + i * 7)] = 1.05f + 0.001f * (float)i;
            raw[10] = 4.0f; raw[25] = 3.5f; raw[40] = 3.0f;
        }
        const float temp = (c.kind == 6) ? 0.0f : 0.6f;
        SampleParams sp{};
        sp.temp = temp;
        sp.top_p = c.top_p;
        sp.top_k = c.top_k;
        sp.min_p = c.min_p;
        sp.repeat_penalty = 1.0f;
        sp.repeat_last_n = 0;
        sp.seed = 1234;

        // CPU reference logits: softcap first (via p_softcap GPU for bit-exactness),
        // then grammar mask + NaN -> -inf.
        std::vector<float> ref_raw;
        if (!softcap_ref(raw, 1, V, c.softcap, ref_raw)) { ok = false; fail(c, "softcap_ref"); break; }
        if (c.use_mask) apply_mask_ref(ref_raw, mbits, V);
        else {
            const float ninf = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < V; ++i) if (std::isnan(ref_raw[(size_t)i])) ref_raw[(size_t)i] = ninf;
        }
        Sampler smp(sp);
        std::vector<int32_t> empty_recent;
        SampleDist qcpu = smp.dist(ref_raw.data(), V, empty_recent);

        // Upload draft row + mask + rng, run GPU row_stats + draft sample.
        ctx->upload(b_logits, raw.data(), (uint64_t)V * 4ull, 0);
        if (c.use_mask) ctx->upload(b_gram_mask, mbits.data(), (uint64_t)mwords * 4ull, 0);
        ctx->upload(b_spec_rng, uni, 4ull * 8ull, 0);
        {
            Cmd cmd(*ctx);
            const float sc = (c.softcap && cfg.softcap > 0.0f) ? cfg.softcap : 0.0f;
            dispatch_stats(cmd, (uint32_t)V, 1u, (uint32_t)c.top_k, sc, c.use_mask, mwords, 0u, 0u, Ls);
            spec_dispatch_reject(cmd, p_spec_reject, b_spec_stats, b_spec_out, b_spec_rng, b_spec_in,
                                 0u, 1u, (uint32_t)c.top_k, temp, c.top_p, c.min_p, 0u, 0u, Ls);
            cmd.submit_wait();
        }
        uint32_t outw[64];
        ctx->download(b_spec_out, outw, 12ull, 0);
        int32_t g_draft = (int32_t)outw[0];
        float g_qd = 0.0f, g_qmax = 0.0f;
        std::memcpy(&g_qd, &outw[1], 4);
        std::memcpy(&g_qmax, &outw[2], 4);
        uint32_t gqlen = 0;
        ctx->download(b_spec_stats, &gqlen, 4ull, (uint64_t)(Ls.o_qlen + 0u) * 4ull);
        if (gqlen == 0u || gqlen > (uint32_t)c.top_k || gqlen > 512u) {
            fail(c, "gpu qlen invalid"); ok = false; break;
        }
        ctx->download(b_spec_stats, g_ids.data(), (uint64_t)gqlen * 4ull,
                      (uint64_t)(Ls.o_qids + 0u) * 4ull);
        ctx->download(b_spec_stats, g_p.data(), (uint64_t)gqlen * 4ull,
                      (uint64_t)(Ls.o_qp + 0u) * 4ull);

        // Compare truncated distributions.
        double max_pdiff = 0.0;
        bool all_inf = (c.kind == 2);
        if (!all_inf) {
            if (gqlen != qcpu.ids.size()) {
                fail(c, "dist len mismatch"); ok = false; break;
            }
            std::unordered_map<int32_t, float> gp;
            gp.reserve(gqlen * 2u + 1u);
            for (uint32_t j = 0; j < gqlen; ++j) gp[g_ids[j]] = g_p[j];
            if (gp.size() != gqlen) { fail(c, "gpu dist duplicate ids"); ok = false; break; }
            for (size_t j = 0; j < qcpu.ids.size(); ++j) {
                auto it = gp.find(qcpu.ids[j]);
                float gv = (it == gp.end()) ? 0.0f : it->second;
                if (it == gp.end()) { fail(c, "cpu id missing in gpu dist"); ok = false; break; }
                max_pdiff = std::max(max_pdiff, std::fabs((double)gv - (double)qcpu.p[j]));
            }
            if (!ok) break;
        } else {
            if (gqlen != 1u) { fail(c, "all-inf gpu support != 1"); ok = false; break; }
            max_pdiff = std::fabs((double)g_p[0] - 1.0);
        }
        if (max_pdiff > 1e-6) {
            std::fprintf(stderr, "  spec selftest FAIL case=%s max|p_gpu-p_cpu|=%.3g\n", c.name, max_pdiff);
            ok = false; break;
        }
        // q_max = max probability in truncated dist.
        double cpu_maxp = 0.0;
        for (float p : qcpu.p) cpu_maxp = std::max(cpu_maxp, (double)p);
        if (std::fabs((double)g_qmax - cpu_maxp) > 1e-6) {
            std::fprintf(stderr, "  spec selftest FAIL case=%s q_max gpu=%.7g cpu=%.7g\n",
                         c.name, (double)g_qmax, cpu_maxp);
            ok = false; break;
        }
        const bool exact_ids = !(c.kind == 1 || c.kind == 2 || c.kind == 3);
        if (exact_ids) {
            int32_t cpu_draft = sample_with_u(qcpu, uni[0]);
            if (g_draft != cpu_draft) {
                std::fprintf(stderr, "  spec selftest FAIL case=%s greedy/sample mismatch gpu=%d cpu=%d\n",
                             c.name, g_draft, cpu_draft);
                ok = false; break;
            }
            float cpu_qd = dist_lookup(qcpu, g_draft);
            if (std::fabs((double)g_qd - (double)cpu_qd) > 1e-6) {
                std::fprintf(stderr, "  spec selftest FAIL case=%s q_d gpu=%.7g cpu=%.7g\n",
                             c.name, (double)g_qd, (double)cpu_qd);
                ok = false; break;
            }
        } else if (g_draft < 0 || g_draft >= V) {
            fail(c, "gpu draft id out of vocab"); ok = false; break;
        }
        if (c.kind == 6) {
            // Greedy temp<=0 one-hot must match the CPU argmax winner exactly.
            int32_t cpu_draft = smp.dist(ref_raw.data(), V, empty_recent).ids[0];
            if (g_draft != cpu_draft) {
                std::fprintf(stderr, "  spec selftest FAIL greedy mismatch gpu=%d cpu=%d\n", g_draft, cpu_draft);
                ok = false; break;
            }
        }

        // Verify (m=1) + bonus compare. Target rows use the same mask snapshot
        // semantics (row0 = first verify snapshot, row1 = bonus snapshot).
        std::vector<float> tgt_raw0 = gen_row(V, c, 1);
        std::vector<float> tgt_raw1 = gen_row(V, c, 2);
        std::vector<float> tgt_all((size_t)2 * V);
        std::memcpy(tgt_all.data(), tgt_raw0.data(), (size_t)V * 4ull);
        std::memcpy(tgt_all.data() + V, tgt_raw1.data(), (size_t)V * 4ull);
        // CPU p0/p1
        std::vector<float> ref0((size_t)V), ref1((size_t)V);
        {
            if (!softcap_ref(tgt_raw0, 1, V, c.softcap, ref0)) { ok = false; fail(c, "softcap_ref p0"); break; }
            if (!softcap_ref(tgt_raw1, 1, V, c.softcap, ref1)) { ok = false; fail(c, "softcap_ref p1"); break; }
            if (c.use_mask) { apply_mask_ref(ref0, mbits, V); apply_mask_ref(ref1, mbits, V); }
            else {
                const float ninf = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < V; ++i) {
                    if (std::isnan(ref0[(size_t)i])) ref0[(size_t)i] = ninf;
                    if (std::isnan(ref1[(size_t)i])) ref1[(size_t)i] = ninf;
                }
            }
        }
        SampleDist p0cpu = smp.dist(ref0.data(), V, empty_recent);
        SampleDist p1cpu = smp.dist(ref1.data(), V, empty_recent);

        // Upload 2 target raw rows + masks (same mask snapshot), drafts=GPU id.
        ctx->upload(b_logits, tgt_all.data(), (uint64_t)2 * V * 4ull, 0);
        if (c.use_mask) {
            std::vector<uint32_t> m2(mbits);
            m2.insert(m2.end(), mbits.begin(), mbits.end());
            ctx->upload(b_gram_mask, m2.data(), (uint64_t)2 * mwords * 4ull, 0);
        }
        int32_t did = g_draft;
        ctx->upload(b_spec_in, &did, 4ull, 0);
        {
            Cmd cmd(*ctx);
            const float sc = (c.softcap && cfg.softcap > 0.0f) ? cfg.softcap : 0.0f;
            dispatch_stats(cmd, (uint32_t)V, 2u, (uint32_t)c.top_k, sc, c.use_mask, mwords, 0u, 0u, Ls);
            spec_dispatch_reject(cmd, p_spec_reject, b_spec_stats, b_spec_out, b_spec_rng, b_spec_in,
                                 1u, 1u, (uint32_t)c.top_k, temp, c.top_p, c.min_p, 1u, 0u, Ls);
            cmd.submit_wait();
        }
        ctx->download(b_spec_out, outw + 48, 16ull, 48ull * 4ull);
        int32_t g_acc = (int32_t)outw[48];
        int32_t g_bonus = (int32_t)outw[49];
        if (g_acc < 0 || g_acc > 1 || g_bonus < 0 || g_bonus >= V) {
            fail(c, "verify out of range"); ok = false; break;
        }
        if (exact_ids) {
            double cursor_u = 1.0;
            float pd = dist_lookup(p0cpu, did);
            float qd = dist_lookup(qcpu, did);
            bool accept;
            if (pd <= 0.0f) accept = false;
            else if (pd >= qd) accept = true;
            else { accept = (uni[(int)cursor_u] < (double)pd / (double)qd); cursor_u += 1.0; }
            int32_t cpu_bonus;
            int32_t cpu_acc;
            if (accept) {
                cpu_acc = 1;
                cpu_bonus = sample_with_u(p1cpu, uni[(int)cursor_u]);
            } else {
                cpu_acc = 0;
                cpu_bonus = sample_residual_u(p0cpu, qcpu, uni[(int)cursor_u]);
            }
            if (g_acc != cpu_acc || g_bonus != cpu_bonus) {
                std::fprintf(stderr, "  spec selftest FAIL case=%s verify gpu=(%d,%d) cpu=(%d,%d)\n",
                             c.name, g_acc, g_bonus, cpu_acc, cpu_bonus);
                ok = false; break;
            }
        }
        tested++;
    }

    // Full-vocab V=262144 coverage (one row, fused softcap + candidate extraction).
    if (ok && Vfull > Vsmall) {
        const int V = Vfull;
        Case c{"full-vocab", 50, 0.95f, 0.05f, true, false, 0, 4242u};
        std::vector<float> raw((size_t)V);
        for (int i = 0; i < V; ++i)
            raw[(size_t)i] = std::sin((float)(i % 4099) * 0.017f) * 4.0f + std::cos((float)(i % 733) * 0.031f) * 2.0f;
        raw[12345] = 9.0f;
        raw[200000] = 8.5f;
        std::vector<float> ref_raw;
        if (!softcap_ref(raw, 1, V, c.softcap, ref_raw)) return false;
        {
            const float ninf = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < V; ++i) if (std::isnan(ref_raw[(size_t)i])) ref_raw[(size_t)i] = ninf;
        }
        SampleParams sp{};
        sp.temp = 0.6f; sp.top_p = 0.95f; sp.top_k = 50; sp.min_p = 0.05f;
        sp.repeat_penalty = 1.0f; sp.repeat_last_n = 0; sp.seed = 1234;
        Sampler smp(sp);
        std::vector<int32_t> empty_recent;
        SampleDist qcpu = smp.dist(ref_raw.data(), V, empty_recent);
        ctx->upload(b_logits, raw.data(), (uint64_t)V * 4ull, 0);
        ctx->upload(b_spec_rng, uni, 4ull * 8ull, 0);
        {
            Cmd cmd(*ctx);
            const float sc = cfg.softcap > 0.0f ? cfg.softcap : 0.0f;
            dispatch_stats(cmd, (uint32_t)V, 1u, 50u, sc, false, mask_words_full, 0u, 0u, Lf);
            spec_dispatch_reject(cmd, p_spec_reject, b_spec_stats, b_spec_out, b_spec_rng, b_spec_in,
                                 0u, 1u, 50u, 0.6f, 0.95f, 0.05f, 0u, 0u, Lf);
            cmd.submit_wait();
        }
        uint32_t outw[64];
        ctx->download(b_spec_out, outw, 12ull, 0);
        int32_t g_draft = (int32_t)outw[0];
        float g_qd = 0.0f, g_qmax = 0.0f;
        std::memcpy(&g_qd, &outw[1], 4);
        std::memcpy(&g_qmax, &outw[2], 4);
        uint32_t gqlen = 0;
        ctx->download(b_spec_stats, &gqlen, 4ull, (uint64_t)(Lf.o_qlen) * 4ull);
        std::vector<int32_t> ids(512);
        std::vector<float> ps(512);
        if (gqlen == 0u || gqlen > 50u) { fail(c, "full qlen"); return false; }
        ctx->download(b_spec_stats, ids.data(), (uint64_t)gqlen * 4ull, (uint64_t)Lf.o_qids * 4ull);
        ctx->download(b_spec_stats, ps.data(), (uint64_t)gqlen * 4ull, (uint64_t)Lf.o_qp * 4ull);
        double maxdiff = 0.0;
        if (gqlen != qcpu.ids.size()) { fail(c, "full len mismatch"); return false; }
        std::unordered_map<int32_t, float> gp;
        for (uint32_t j = 0; j < gqlen; ++j) gp[ids[j]] = ps[j];
        for (size_t j = 0; j < qcpu.ids.size(); ++j) {
            auto it = gp.find(qcpu.ids[j]);
            if (it == gp.end()) { fail(c, "full id missing"); return false; }
            maxdiff = std::max(maxdiff, std::fabs((double)it->second - (double)qcpu.p[j]));
        }
        int32_t cpu_draft = sample_with_u(qcpu, uni[0]);
        if (maxdiff > 1e-6 || g_draft != cpu_draft) {
            std::fprintf(stderr, "  spec selftest FAIL full-vocab maxdiff=%.3g gpu_id=%d cpu_id=%d\n",
                         maxdiff, g_draft, cpu_draft);
            return false;
        }
        (void)g_qd; (void)g_qmax;
        tested++;
    }
    std::fprintf(stderr, "  spec sample%s selftest rows_tested=%d %s\n", use_v2 ? " v2" : "", tested, ok ? "PASS" : "FAIL");
    return ok && tested >= 32;
}

void Model::lm_head_chunk(Cmd& cmd, VkBuf& src, int start, int cn, bool softcap, bool verify_scalar,
                          bool defer_softcap) {
    const uint32_t edt = top.embed->ir_dtype;
    if (edt != (uint32_t)DType::Q8_0 && edt != (uint32_t)DType::Q4_AFFINE_G128)
        throw std::runtime_error("lm_head weight must be Q8_0 or Q4_AFFINE_G128");
    if (start < 0 || cn <= 0 || (uint32_t)cn > LM_CHUNK)
        throw std::runtime_error("lm_head_chunk start/cn out of range");
    const uint64_t src_off = (uint64_t)start * (uint64_t)cfg.hidden * 4ull;
    const uint64_t copy_bytes = (uint64_t)cn * (uint64_t)cfg.hidden * 4ull;
    if (src_off > src.bytes || copy_bytes > src.bytes - src_off || copy_bytes > b_tmp.bytes)
        throw std::runtime_error("lm_head_chunk source/tmp bounds exceeded");
    const uint64_t logits_bytes = (uint64_t)cn * (uint64_t)cfg.vocab * 4ull;
    if (logits_bytes > b_logits.bytes)
        throw std::runtime_error("lm_head_chunk logits buffer too small");
    // copy hidden rows [start .. start+cn] into b_tmp. Opt-in
    // IRIS_GPU_SPEC_SAMPLE=1 only: skip the staging copy when start==0 (all
    // callers pass b_y / b_draft_out which the quantizer can read directly and
    // nothing in this routine overwrites src before quantization). With the
    // flag off the unconditional copy keeps the default command stream
    // byte-identical to main.
    const bool elide_copy = gpu_spec_sample && start == 0;
    if (!elide_copy) cmd.copy_buf(src, b_tmp, src_off, 0, copy_bytes);
    VkBuf& qsrc = elide_copy ? src : b_tmp;
    if (edt == (uint32_t)DType::Q4_AFFINE_G128) {
        if (!q4_ok) throw std::runtime_error("Q4 lm_head requested but Q4 kernels not ready");
        if ((cfg.hidden % 128) != 0 || (cfg.hidden / 128) > 80)
            throw std::runtime_error("Q4 lm_head requires HIDDEN % 128 == 0 and <= 10240");
        if ((top.embed->q4_meta_off / 4ull) > UINT32_MAX || (top.embed->q4_meta_stride / 4ull) > UINT32_MAX)
            throw std::runtime_error("Q4 lm_head meta offset exceeds 32-bit word offset");
        PC_QuantQ4 pq{(uint32_t)cn, (uint32_t)cfg.hidden};
        uint32_t groups = (uint32_t)cn * ((uint32_t)cfg.hidden / Q4_GROUP);
        cmd.dispatch(p_quant_q4_act, {&qsrc, &b_xq4_data, &b_xq4_meta}, &pq, sizeof(pq), groups, 1, 1);
        PC_Q4 pc{(uint32_t)cn, (uint32_t)cfg.hidden, (uint32_t)cfg.vocab, 1.0f,
                 (uint32_t)(top.embed->q4_meta_off / 4), (uint32_t)(top.embed->q4_meta_stride / 4), top.embed->q4_tiled ? 1u : 0u};
        if (top.embed->q4_tiled) {
            if (cn == 1) {
                if (!q4_scalar_tiled_ok) throw std::runtime_error("tiled Q4 scalar lm_head unavailable");
                cmd.dispatch(p_matmul_q4, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                             &pc, sizeof(pc), (uint32_t)((cfg.vocab + 7) / 8), 1u, 1);
                ++q4_ct_scalar_t;
            } else if (cn <= 16) {
                bool use_pf = (cn <= 8) && q4_tiled_pf_policy_auto && q4_wmma16_pf_tiled_ok;
                if (use_pf) {
                    cmd.dispatch(p_matmul_q4_wmma16_pf, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                                 &pc, sizeof(pc), (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 15) / 16), 1);
                    ++q4_ct_pf_t;
                } else if (q4_wmma16_tiled_ok) {
                    cmd.dispatch(p_matmul_q4_wmma16, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                                 &pc, sizeof(pc), (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 15) / 16), 1);
                    ++q4_ct_base_t;
                } else if (q4_wmma_tiled_ok && (cfg.vocab % 64) == 0) {
                    cmd.dispatch(p_matmul_q4_wmma, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                                 &pc, sizeof(pc), (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 127) / 128), 1);
                    ++q4_ct_bm128_t;
                } else throw std::runtime_error("no tiled Q4 lm_head route available");
            } else {
                cmd.dispatch(p_matmul_q4_wmma, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                             &pc, sizeof(pc), (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 127) / 128), 1);
                ++q4_ct_bm128_t;
            }
        } else if (q4_tbatch_ok && cn >= 2 && cn <= 8) {
            cmd.dispatch(p_matmul_q4_tbatch, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                         &pc, sizeof(pc), (uint32_t)((cfg.vocab + 31) / 32), 1, 1); ++q4_ct_tbatch_r;
        } else if (q4_wmma16_pf_ok && cn >= 2 && cn <= 16) {
            cmd.dispatch(p_matmul_q4_wmma16_pf, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                         &pc, sizeof(pc), (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 15) / 16), 1); ++q4_ct_pf_r;
        } else if (q4_wmma16_bn128_ok && cn >= 2 && cn <= 16) {
            cmd.dispatch(p_matmul_q4_wmma16_bn128, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                         &pc, sizeof(pc), (uint32_t)((cfg.vocab + 127) / 128), (uint32_t)((cn + 15) / 16), 1); ++q4_ct_bn128_r;
        } else if (q4_wmma16_ok && cn >= 2 && cn <= 16) {
            cmd.dispatch(p_matmul_q4_wmma16, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                         &pc, sizeof(pc), (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 15) / 16), 1); ++q4_ct_base_r;
        } else if (q4_wmma_ok && cn >= 2 && (cfg.vocab % 64) == 0) {
            cmd.dispatch(p_matmul_q4_wmma, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                         &pc, sizeof(pc), (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 127) / 128), 1); ++q4_ct_bm128_r;
        } else {
            cmd.dispatch(p_matmul_q4, {top.embed, top.embed, &b_xq4_data, &b_xq4_meta, &b_logits},
                         &pc, sizeof(pc), (uint32_t)((cfg.vocab + 7) / 8), (uint32_t)cn, 1); ++q4_ct_scalar_r;
        }
    } else {
        if ((cfg.hidden % Q8_BLOCK) != 0)
            throw std::runtime_error("Q8 lm_head requires HIDDEN % 32 == 0");
        if ((uint64_t)cfg.vocab * (uint64_t)(cfg.hidden / Q8_BLOCK) * 9ull > UINT32_MAX)
            throw std::runtime_error("Q8 lm_head exceeds 32-bit word offset");
        {
            PC_QuantQ8 pq{(uint32_t)cn, (uint32_t)cfg.hidden};
            uint32_t blocks = (uint32_t)cn * ((uint32_t)cfg.hidden / Q8_BLOCK);
            cmd.dispatch(p_quant_q8, {&qsrc, &b_xq}, &pq, sizeof(pq), (blocks + 3u) / 4u, 1, 1);
        }
        if (verify_scalar) {
            PC_Matmul pc{(uint32_t)cn, (uint32_t)cfg.hidden, (uint32_t)cfg.vocab, 1.0f};
            // Q8 verify lm_head: route cn rows in [2..16] to the WMMA16 kernel.
            // It is bit-exact with the scalar kernel (self-test q8_wmma16_ok,
            // Rev14.13 mismatch=0) but streams the embed weight exactly once
            // instead of once per row (~35 ms saved per 5-row verify cycle).
            if (wmma16_lmhead && cn >= 2 && cn <= 16 && (cfg.vocab % 64) == 0 && (cfg.hidden % 128) == 0 &&
                cfg.hidden <= 16384 && (uint64_t)cfg.vocab * (uint64_t)(cfg.hidden / 32) * 9ull <= UINT32_MAX) {
                Pipeline& plmh = (wmma_ok && q8_wmma16_pf_ok && f16_unpack_hw_ok) ? p_matmul_q8_wmma16_pf : p_matmul_q8_wmma16;
                cmd.dispatch(plmh, {top.embed, &b_xq, &b_logits}, &pc, sizeof(pc),
                             (uint32_t)((cfg.vocab + 63) / 64), (uint32_t)((cn + 15) / 16), 1);
            } else {
                cmd.dispatch(p_matmul_q8, {top.embed, &b_xq, &b_logits}, &pc, sizeof(pc), (uint32_t)cfg.vocab, (uint32_t)cn, 1);
            }
        } else {
            q8_gemm(cmd, *top.embed, (uint32_t)cn, (uint32_t)cfg.hidden, (uint32_t)cfg.vocab, b_logits, 1.0f);
        }
    }
    if (softcap && cfg.softcap > 0.0f && !defer_softcap) {
        const uint64_t n64 = (uint64_t)cn * (uint64_t)cfg.vocab;
        if (n64 > UINT32_MAX)
            throw std::runtime_error("softcap element count exceeds uint32");
        const uint32_t n = (uint32_t)n64;
        PC_Softcap psc{n, cfg.softcap};
        const uint32_t groups = (uint32_t)((n64 + 255ull) / 256ull);
        cmd.dispatch(p_softcap, {&b_logits}, &psc, sizeof(psc), groups, 1, 1);
    }
}

std::vector<float> Model::lm_head_rows_from(Cmd& cmd, VkBuf& src, int start, int count, bool softcap, bool verify_scalar) {
    const uint32_t edt = top.embed->ir_dtype;
    if (edt != (uint32_t)DType::Q8_0 && edt != (uint32_t)DType::Q4_AFFINE_G128)
        throw std::runtime_error("lm_head weight must be Q8_0 or Q4_AFFINE_G128");
    if (start < 0 || count < 0)
        throw std::runtime_error("lm_head_rows_from start/count out of range");
    if (count == 0) return {};
    const uint64_t src_off = (uint64_t)start * (uint64_t)cfg.hidden * 4ull;
    const uint64_t src_bytes = (uint64_t)count * (uint64_t)cfg.hidden * 4ull;
    if (src_off > src.bytes || src_bytes > src.bytes - src_off)
        throw std::runtime_error("lm_head_rows_from source bounds exceeded");
    std::vector<float> result((size_t)count * cfg.vocab);
    int done = 0;
    while (done < count) {
        int cn = std::min<int>(LM_CHUNK, count - done);
        lm_head_chunk(cmd, src, start + done, cn, softcap, verify_scalar);
        cmd.flush();
        // download
        ctx->download(b_logits, result.data() + (size_t)done * cfg.vocab, (uint64_t)cn * cfg.vocab * 4, 0);
        done += cn;
    }
    return result;
}

std::vector<Model::ArgmaxRow> Model::argmax_rows_from(Cmd& cmd, VkBuf& src, int start, int count, bool softcap, bool verify_scalar,
                                                      int mask_row0, int mask_words, bool want_margin) {
    const uint32_t edt = top.embed->ir_dtype;
    if (edt != (uint32_t)DType::Q8_0 && edt != (uint32_t)DType::Q4_AFFINE_G128)
        throw std::runtime_error("lm_head weight must be Q8_0 or Q4_AFFINE_G128");
    if (p_argmax.pipe == VK_NULL_HANDLE) throw std::runtime_error("argmax_rows pipeline unavailable");
    if (start < 0 || count < 0)
        throw std::runtime_error("argmax_rows_from start/count out of range");
    if (count == 0) return {};
    const uint64_t src_off = (uint64_t)start * (uint64_t)cfg.hidden * 4ull;
    const uint64_t src_bytes = (uint64_t)count * (uint64_t)cfg.hidden * 4ull;
    if (src_off > src.bytes || src_bytes > src.bytes - src_off)
        throw std::runtime_error("argmax_rows_from source bounds exceeded");
    const uint64_t row_bytes = (want_margin && argmax_margin_ok) ? 16ull : 8ull;
    if (b_argmax.bytes < (uint64_t)std::min<int>(LM_CHUNK, count) * row_bytes)
        throw std::runtime_error("argmax_rows_from b_argmax buffer too small");
    const bool use_mask = (mask_row0 >= 0);
    if (use_mask) {
        if (!b_gram_mask.buf) throw std::runtime_error("argmax_rows_from mask requested but b_gram_mask unavailable");
        if (mask_words != (int)(((uint32_t)cfg.vocab + 31u) / 32u))
            throw std::runtime_error("argmax_rows_from mask_words mismatch");
        if (mask_row0 + count > (int)spec_rows)
            throw std::runtime_error("argmax_rows_from mask_row0 out of range");
    }
    const bool do_margin = want_margin && argmax_margin_ok;
    std::vector<ArgmaxRow> result((size_t)count);
    int done = 0;
    while (done < count) {
        int cn = std::min<int>(LM_CHUNK, count - done);
        // lm_head for this chunk stays on the GPU in b_logits (same routing as the
        // host-download path, so the f32 logits bits are identical).
        lm_head_chunk(cmd, src, start + done, cn, softcap, verify_scalar);
        // row-wise argmax on the GPU: one workgroup per row, exact first-index
        // tie-breaking (matches the CPU strict less-than scan bit-for-bit).
        PC_Argmax pam{(uint32_t)cn, (uint32_t)cfg.vocab, use_mask ? 1u : 0u,
                      use_mask ? (uint32_t)mask_words : 0u,
                      use_mask ? (uint32_t)(mask_row0 + done) : 0u,
                      do_margin ? (uint32_t)cn : 0u};
        VkBuf* mask_buf = use_mask ? &b_gram_mask : &b_argmax;
        cmd.dispatch(p_argmax, {&b_logits, &b_argmax, mask_buf}, &pam, sizeof(pam), (uint32_t)cn, 1, 1);
        cmd.flush();
        // read back only cn * 8 (or cn * 16 with margin) bytes
        uint32_t pairs[(size_t)LM_CHUNK * 4];
        ctx->download(b_argmax, pairs, (uint64_t)cn * (do_margin ? 16ull : 8ull), 0);
        for (int r = 0; r < cn; ++r) {
            ArgmaxRow row;
            row.id = (int32_t)pairs[2 * r + 0];
            std::memcpy(&row.val, &pairs[2 * r + 1], 4);
            if (do_margin) std::memcpy(&row.margin, &pairs[2 * (cn + r) + 0], 4);
            result[(size_t)done + r] = row;
        }
        done += cn;
    }
    return result;
}

std::vector<float> Model::lm_head_rows(Cmd& cmd, int start, int count) {
    return lm_head_rows_from(cmd, b_y, start, count, true);
}

// Opt-in IRIS_DECODE_RING=1 (default OFF): two-slot decode command-buffer ring.
// Slot A executes token N on the GPU while the CPU records token N+1's
// forward + lm_head + GPU argmax into slot B (b_ids upload deferred to submit time).
// Correctness invariants enforced here:
//  - b_ids (HOST_COHERENT) is written only when NO slot that reads it is in flight:
//    the patch happens after the in-flight slot's fence has signalled and before the
//    next slot is submitted.
//  - b_argmax is read back only after that slot's fence signals (host-coherent memory).
//  - a slot's command buffer and descriptor pools are freed/reused only after its own
//    submit fence has been waited (fence-gated slot reuse); each slot owns its own
//    VkCommandBuffer + VkDescriptorPool set + VkFence.
//  - the first command in each slot's CB is a compute/transfer memory barrier, which
//    makes all writes from earlier submissions (submission order) visible to this CB.
//  - DFlash / microbatch / profiling / dump_dir / non-coherent buffers fail closed to
//    the caller's legacy loop before any token is emitted.
bool Model::decode_ring_greedy(int32_t first_tok, int pos0, int kv_slot, int max_tokens,
                               const std::function<bool(int32_t)>& emit) {
    if (!env_on("IRIS_DECODE_RING")) return false;  // default OFF: legacy path untouched
    auto fail = [&](const char* why) {
        if (!decode_ring_fallback_logged) {
            decode_ring_fallback_logged = true;
            std::fprintf(stderr, "IRIS_DECODE_RING=1 unavailable: %s; falling back to legacy decode\n", why);
        }
        return false;
    };
    if (ctx->profiling) return fail("IRIS_PROFILE profiling active (shared query pool)");
    if (dflash_enabled || draft) return fail("DFlash active");
    if (kv_slots > 1 && prefix_pool_slots <= 1) return fail("microbatch KV slots active");
    if (!dump_dir.empty()) return fail("dump_dir active");
    if (!b_ids.mapped || !b_ids.host_visible || !b_ids.coherent)
        return fail("b_ids is not host-coherent mapped memory");
    if (!b_argmax.mapped || !b_argmax.host_visible || !b_argmax.coherent)
        return fail("b_argmax is not host-coherent mapped memory");
    if (p_argmax.pipe == VK_NULL_HANDLE) return fail("argmax_rows pipeline unavailable");
    if (kv_slot < 0 || kv_slot >= std::max(1, kv_slots)) return fail("kv_slot out of range");
    if (first_tok < 0 || first_tok >= cfg.vocab) return fail("first_tok out of vocab range");
    if (max_tokens <= 0) return true;
    if (pos0 < 0 || pos0 >= (int)MAX_SEQ) return fail("position out of range");
    const int64_t max_legal = (int64_t)MAX_SEQ - (int64_t)pos0 + 1;
    if ((int64_t)max_tokens > max_legal) max_tokens = (int)max_legal;
    if (max_tokens <= 0) return true;
    if (!decode_ring_logged) {
        decode_ring_logged = true;
        std::fprintf(stderr,
                     "IRIS_DECODE_RING=1 active (two-slot decode CB ring, deferred 4B b_ids patch, fence-gated slot reuse)\n");
    }
    if (max_tokens == 1) { emit(first_tok); return true; }  // no forward needed (always handled by ring)

    std::unique_ptr<Cmd> cmds[2] = {std::make_unique<Cmd>(*ctx), std::make_unique<Cmd>(*ctx)};
    VkFence fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool slot_inflight[2] = {false, false};
    for (int i = 0; i < 2; ++i) {
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        try {
            vk_check(vkCreateFence(ctx->dev, &fi, nullptr, &fences[i]), "vkCreateFence(decode ring)");
        } catch (...) {
            for (int j = 0; j < 2; ++j) if (fences[j]) vkDestroyFence(ctx->dev, fences[j], nullptr);
            throw;
        }
    }

    // Record one deferred forward + lm_head + GPU-argmax token step into slot `s`.
    // Requires slot s to be idle (its submission fence, if any, already waited).
    auto record_step = [&](int s, int pos) {
        if (slot_inflight[s]) throw std::runtime_error("decode ring: recording into in-flight slot");
        Cmd& c = *cmds[s];
        c.reuse_reset();  // fence-gated: slot s's GPU work already completed
        // First command of the CB: cross-submission memory barrier so writes from
        // earlier submissions (the previous slot's KV/activation writes) are visible.
        c.barrier();
        int32_t dummy = 0;
        ring_defer_ids = true;  // b_ids 4-byte patch is deferred to submit time
        try {
            forward(&dummy, 1, pos, c, /*auto_inject_draft=*/true, /*verify_decode_attn=*/false,
                    /*commit_prefix=*/false, kv_slot);
        } catch (...) {
            ring_defer_ids = false;
            throw;
        }
        ring_defer_ids = false;
        // lm_head row + GPU argmax: identical ops/routing to argmax_rows_from(), kept
        // in this slot's CB so the slot can be submitted with one fence and no flush.
        lm_head_chunk(c, b_y, 0, 1, /*softcap=*/true, /*verify_scalar=*/false);
        PC_Argmax pam{1u, (uint32_t)cfg.vocab, 0u, 0u, 0u, 0u};
        c.dispatch(p_argmax, {&b_logits, &b_argmax, &b_argmax}, &pam, sizeof(pam), 1u, 1u, 1u);
    };

    auto submit_slot = [&](int s) {
        cmds[s]->submit_fence(fences[s]);
        slot_inflight[s] = true;
    };

    // Wait slot `s`'s fence and read its (u32 index, f32 max) row from host-coherent
    // b_argmax. No slot is in flight afterwards, so the next b_ids patch is race-free.
    auto wait_slot_token = [&](int s) -> int32_t {
        cmds[s]->wait_in_flight(true);
        slot_inflight[s] = false;
        uint32_t pr[2] = {0u, 0u};
        ctx->download(b_argmax, pr, 8, 0);  // b_argmax is mapped + HOST_COHERENT
        return (int32_t)pr[0];
    };

    int pos = pos0;
    int32_t tok = first_tok;
    bool have_pending = false;  // a slot already holds a deferred recording for `pos`
    int pending_slot = -1;
    int pending_pos = -1;
    int next_slot = 0;          // slot for a non-pending forward (first iteration only)
    bool stopped = false;
    try {
        for (int step = 0; step < max_tokens && !stopped; ++step) {
            if (!emit(tok)) { stopped = true; break; }
            if (step + 1 >= max_tokens) break;

            int s = have_pending ? pending_slot : next_slot;
            int fpos = have_pending ? pending_pos : pos;
            if (!have_pending) record_step(s, fpos);
            have_pending = false;

            // `tok` is now known: deferred 4-byte host-coherent b_ids patch while NO
            // slot is in flight, plus the host prefix-KV commit forward() skipped when
            // commit_prefix=false (same condition as forward's tail).
            std::memcpy(b_ids.mapped, &tok, 4);
            if (prefix_reuse_enabled) {
                int ti = (int)tok;
                if (prefix_pool_slots > 1) prefix_pool_commit(&ti, 1, fpos, kv_slot);
                else if (kv_slot == 0) prefix_commit(&ti, 1, fpos);
            }
            submit_slot(s);
            pos = fpos + 1;

            // Speculatively record the NEXT forward into the other slot while slot s
            // executes on the GPU. The next token's value is not needed for recording
            // (b_ids patch is deferred); the recording is only submitted if the token
            // read from slot s continues decode, otherwise it is discarded unsubmitted.
            int other = 1 - s;
            if (step + 2 < max_tokens) {
                record_step(other, pos);
                have_pending = true;
                pending_slot = other;
                pending_pos = pos;
            }
            // Wait for slot s (fence-gated reuse: slot s is only recycled after this).
            tok = wait_slot_token(s);
            if (tok < 0 || tok >= cfg.vocab)
                throw std::runtime_error("decode ring argmax token out of vocab range: " + std::to_string(tok));
        }
        // Any pending unsubmitted recording (EOS / stop / max_tokens) is dropped: its
        // Cmd is freed by unique_ptr teardown and no GPU work was ever submitted for it.
        have_pending = false;
    } catch (...) {
        vkQueueWaitIdle(ctx->queue);  // ensure no GPU use of cbs/fences before teardown
        for (int i = 0; i < 2; ++i) {
            if (cmds[i]) cmds[i]->in_flight_fence = VK_NULL_HANDLE;
            cmds[i].reset();
        }
        for (int i = 0; i < 2; ++i) if (fences[i]) vkDestroyFence(ctx->dev, fences[i], nullptr);
        throw;
    }
    for (int i = 0; i < 2; ++i) cmds[i].reset();
    for (int i = 0; i < 2; ++i) if (fences[i]) vkDestroyFence(ctx->dev, fences[i], nullptr);
    return true;
}

void Model::draft_kv_mark_written(int dslot, int w_lo, int w_hi) {
    const int n_dslots = std::max(1, draft_kv_slots);
    if (dslot < 0 || dslot >= n_dslots || w_hi <= w_lo) return;
    if ((int)draft_kv_valid_lo.size() < n_dslots) draft_kv_valid_lo.resize((size_t)n_dslots, 0);
    if ((int)draft_kv_valid_hi.size() < n_dslots) draft_kv_valid_hi.resize((size_t)n_dslots, 0);
    int& lo = draft_kv_valid_lo[(size_t)dslot];
    int& hi = draft_kv_valid_hi[(size_t)dslot];
    if (lo >= hi) {
        lo = w_lo;
        hi = w_hi;
    } else if (w_lo <= hi && w_hi >= lo) {
        if (w_lo < lo) lo = w_lo;
        if (w_hi > hi) hi = w_hi;
    } else {
        lo = w_lo;
        hi = w_hi;
    }
}

void Model::draft_kv_mark_pruned(int dslot, int p_lo, int p_hi) {
    const int n_dslots = std::max(1, draft_kv_slots);
    if (dslot < 0 || dslot >= n_dslots || p_hi <= p_lo) return;
    if ((int)draft_kv_valid_lo.size() < n_dslots) draft_kv_valid_lo.resize((size_t)n_dslots, 0);
    if ((int)draft_kv_valid_hi.size() < n_dslots) draft_kv_valid_hi.resize((size_t)n_dslots, 0);
    int& lo = draft_kv_valid_lo[(size_t)dslot];
    int& hi = draft_kv_valid_hi[(size_t)dslot];
    if (lo >= hi) return;
    if (p_lo < hi && p_hi > lo) {
        lo = std::max(lo, p_hi);
        if (lo >= hi) { lo = 0; hi = 0; }
    }
}

void Model::reset_draft_kv_state() {
    for (auto& b : draft_kv_k) if (b.mapped && b.bytes) std::memset(b.mapped, 0, b.bytes);
    for (auto& b : draft_kv_v) if (b.mapped && b.bytes) std::memset(b.mapped, 0, b.bytes);
    const int n_dslots = std::max(1, draft_kv_slots);
    draft_kv_valid_lo.assign((size_t)n_dslots, 0);
    draft_kv_valid_hi.assign((size_t)n_dslots, 0);
}

void Model::reset_draft_kv_from(int start_pos, int kv_slot) {
    if (!draft || draft_kv_k.empty()) return;
    const int n_dslots = std::max(1, draft_kv_slots);
    if (kv_slot < 0 || kv_slot >= n_dslots)
        throw std::runtime_error("reset_draft_kv_from kv_slot out of range");
    if (start_pos < 0) start_pos = 0;
    if ((int)draft_kv_valid_lo.size() < n_dslots) draft_kv_valid_lo.resize((size_t)n_dslots, 0);
    if ((int)draft_kv_valid_hi.size() < n_dslots) draft_kv_valid_hi.resize((size_t)n_dslots, 0);
    if (draft_kv_valid_hi[(size_t)kv_slot] > start_pos)
        draft_kv_valid_hi[(size_t)kv_slot] = start_pos;
    if (draft_kv_valid_lo[(size_t)kv_slot] >= draft_kv_valid_hi[(size_t)kv_slot]) {
        draft_kv_valid_lo[(size_t)kv_slot] = 0;
        draft_kv_valid_hi[(size_t)kv_slot] = 0;
    }
    if (start_pos >= (int)MAX_SEQ) return;
    const size_t dbase = (size_t)kv_slot * (size_t)draft->n_layers;
    const uint64_t dt = (uint64_t)draft->n_kv * draft->head_dim;
    const uint64_t byte_off = (uint64_t)start_pos * dt * 2;
    for (int l = 0; l < draft->n_layers; ++l) {
        size_t idx = dbase + (size_t)l;
        if (idx >= draft_kv_k.size()) break;
        auto& bk = draft_kv_k[idx];
        auto& bv = draft_kv_v[idx];
        if (bk.mapped && bk.bytes > byte_off)
            std::memset((char*)bk.mapped + byte_off, 0, bk.bytes - byte_off);
        if (bv.mapped && bv.bytes > byte_off)
            std::memset((char*)bv.mapped + byte_off, 0, bv.bytes - byte_off);
    }
}

void Model::reset_kv_state() {
    // Target KV storage is owned only by layers 0..first_shared-1 (kv_k/kv_v are
    // sized cfg.first_shared = 24). Layers 24..41 alias a source layer via
    // cfg.kv_src and own no buffers here, so they are never duplicated or reset twice.
    for (auto& b : kv_k) if (b.mapped && b.bytes) std::memset(b.mapped, 0, b.bytes);
    for (auto& b : kv_v) if (b.mapped && b.bytes) std::memset(b.mapped, 0, b.bytes);
    // Full draft KV reset (all draft layers), then cached exact-token history.
    reset_draft_kv_state();
    kv_token_history.clear();
    // Multi-slot LRU prefix pool metadata (unused when prefix_pool_slots == 1).
    prefix_slots_meta.clear();
    prefix_active_slot = -1;
    prefix_slot_clock = 0;
}

Model::PrefixReusePlan Model::prefix_reuse_plan(const std::vector<int>& tokens) {
    PrefixReusePlan plan;
    const int n = (int)tokens.size();
    const int old_n = (int)kv_token_history.size();
    int lim = std::min(old_n, n);
    int lcp = 0;
    while (lcp < lim && kv_token_history[(size_t)lcp] == tokens[(size_t)lcp]) ++lcp;
    plan.prev_valid = old_n;
    plan.reuse_pos = lcp;
    // Divergence = cached token differs at lcp, or cached tail past the new
    // request has to be discarded. Pure extension (old token sequence stays an
    // exact prefix) is the only non-divergent case.
    plan.divergence = (lcp < old_n);
    plan.exact_hit = (n == old_n && lcp == n);
    const int exact_computed = (lcp >= n) ? std::min(1, n) : (n - lcp);
    if (fuzzy_prefix_enabled && !plan.exact_hit && exact_computed > fuzzy_prefix_min_saved) {
        const bool can_shift = kv_rope_shift_ok && p_kv_rope_shift_f16.pipe != VK_NULL_HANDLE &&
                               b_mlp.buf != VK_NULL_HANDLE;
        FuzzyMatchResult fm = find_best_fuzzy_match(kv_token_history, tokens, lcp,
                                                    fuzzy_prefix_halo, fuzzy_prefix_tail,
                                                    fuzzy_prefix_min_saved, can_shift, MAX_SEQ);
        if (fm.hit) {
            const int fuzzy_computed = (fm.r_end - lcp) + (n - fm.s_end);
            if (exact_computed - fuzzy_computed >= fuzzy_prefix_min_saved) {
                plan.fuzzy_hit = true;
                plan.fuzzy_r_end = fm.r_end;
                plan.fuzzy_s_end = fm.s_end;
                plan.fuzzy_delta = fm.delta;
                plan.fuzzy_saved_tok = fm.saved_tok;
            }
        }
    }
    // Cached history only remains valid for the common prefix [0, lcp); prefill_with_plan
    // re-commits Segment 1 [lcp, r_end), reused [r_end, s_end), and Segment 2 [s_end, n).
    kv_token_history.resize((size_t)lcp);
    if (plan.fuzzy_hit) {
        const int keep_hi = std::max(n, plan.fuzzy_s_end - plan.fuzzy_delta);
        if (keep_hi < old_n) {
            reset_draft_kv_from(keep_hi, 0);
            plan.draft_kv_reset = true;
        }
    } else if (plan.divergence) {
        // Keep the reused prefix [0, lcp) warm in draft KV; invalidate only the tail.
        reset_draft_kv_from(lcp, 0);
        plan.draft_kv_reset = true;
    } else if (plan.reuse_pos == 0) {
        if (!draft_kv_valid_lo.empty()) draft_kv_valid_lo[0] = 0;
        if (!draft_kv_valid_hi.empty()) draft_kv_valid_hi[0] = 0;
    }
    return plan;
}

void Model::prefix_commit(const int* tokens, int T, int pos0) {
    if (!tokens || T <= 0 || pos0 < 0) return;
    if ((uint64_t)pos0 + (uint64_t)T > (uint64_t)MAX_SEQ) {
        kv_token_history.clear();
        return;
    }
    if (pos0 > (int)kv_token_history.size()) {
        // Non-contiguous prefill leaves a gap in cached history: drop the claim.
        kv_token_history.clear();
        return;
    }
    // Forward from pos0 overwrites any stale cached rows from pos0 onward.
    kv_token_history.resize((size_t)pos0);
    kv_token_history.insert(kv_token_history.end(), tokens, tokens + T);
}

// ---- Multi-slot LRU prefix-KV pool (serve-only, prefix_pool_slots > 1) ----
// Minimum LCP (tokens) for a multi-slot prefix hit. Every chat prompt shares a
// short role/template prefix (common special tokens) across unrelated users;
// without a floor that trivial overlap would make each request "match" the most
// recently occupied slot and clobber warm system prefixes, defeating the pool.
// A genuinely shared system/user prefix is far longer than this floor.
static constexpr int kPrefixPoolMinReuse = 32;

Model::PrefixSlotPlan Model::prefix_pool_plan(const std::vector<int>& tokens) {
    PrefixSlotPlan plan;
    prefix_pool_slots = std::min(prefix_pool_slots, std::max(1, kv_slots));
    const int S = std::max(1, prefix_pool_slots);
    if ((int)prefix_slots_meta.size() != S) prefix_slots_meta.resize((size_t)S);
    const int n = (int)tokens.size();

    int best_slot = 0, best_lcp = -1;
    std::vector<int> slot_lcps((size_t)S, 0);
    for (int s = 0; s < S; ++s) {
        const auto& m = prefix_slots_meta[(size_t)s];
        const int old_n = (int)m.tokens.size();
        const int lim = std::min(old_n, n);
        int lcp = 0;
        while (lcp < lim && m.tokens[(size_t)lcp] == tokens[(size_t)lcp]) ++lcp;
        slot_lcps[(size_t)s] = lcp;
        // Longest common prefix wins; ties go to the LRU slot (smallest
        // last_used; never-used slots carry 0 so they are preferred).
        if (best_lcp < 0 || lcp > best_lcp ||
            (lcp == best_lcp && m.last_used < prefix_slots_meta[(size_t)best_slot].last_used)) {
            best_slot = s;
            best_lcp = lcp;
        }
    }

    int slot = best_slot;
    int reuse_pos = best_lcp;
    if (best_lcp < kPrefixPoolMinReuse) {
        // Miss: nothing worth reusing across slots. Pick the LRU victim slot
        // (unused slots have last_used == 0 and win over any occupied slot) and
        // discard its history; recompute from position 0.
        slot = 0;
        for (int s = 1; s < S; ++s) {
            if (prefix_slots_meta[(size_t)s].last_used <
                prefix_slots_meta[(size_t)slot].last_used)
                slot = s;
        }
        reuse_pos = 0;
    }

    const int exact_reuse = std::min(reuse_pos, n);
    const int exact_computed = (exact_reuse >= n) ? std::min(1, n) : (n - exact_reuse);
    FuzzyMatchResult best_fm{};
    int best_fm_slot = -1;
    int best_fm_lcp = 0;
    int best_fm_computed = exact_computed;
    if (fuzzy_prefix_enabled && n > 0 && exact_computed > fuzzy_prefix_min_saved) {
        const bool can_shift = kv_rope_shift_ok && p_kv_rope_shift_f16.pipe != VK_NULL_HANDLE &&
                               b_mlp.buf != VK_NULL_HANDLE;
        for (int s = 0; s < S; ++s) {
            const auto& m = prefix_slots_meta[(size_t)s];
            if (m.tokens.empty()) continue;
            const int lcp_s = slot_lcps[(size_t)s];
            const bool sw_s = (prefix_active_slot >= 0 && s != prefix_active_slot);
            int tail_min_s = std::max(1, fuzzy_prefix_tail);
            if (dflash_enabled && draft && draft_kv_slots <= 1 && sw_s)
                tail_min_s = std::max(tail_min_s, draft->sliding_window);
            FuzzyMatchResult fm = find_best_fuzzy_match(m.tokens, tokens, lcp_s,
                                                        fuzzy_prefix_halo, tail_min_s,
                                                        fuzzy_prefix_min_saved, can_shift, MAX_SEQ);
            if (!fm.hit) continue;
            const int f_comp = (fm.r_end - lcp_s) + (n - fm.s_end);
            if (exact_computed - f_comp < fuzzy_prefix_min_saved) continue;
            if (best_fm_slot < 0 || f_comp < best_fm_computed ||
                (f_comp == best_fm_computed &&
                 m.last_used < prefix_slots_meta[(size_t)best_fm_slot].last_used)) {
                best_fm = fm;
                best_fm_slot = s;
                best_fm_lcp = lcp_s;
                best_fm_computed = f_comp;
            }
        }
    }
    if (best_fm_slot >= 0) {
        slot = best_fm_slot;
        reuse_pos = best_fm_lcp;
        plan.fuzzy_hit = true;
        plan.fuzzy_r_end = best_fm.r_end;
        plan.fuzzy_s_end = best_fm.s_end;
        plan.fuzzy_delta = best_fm.delta;
        plan.fuzzy_saved_tok = best_fm.saved_tok;
    }

    PrefixSlotState& meta = prefix_slots_meta[(size_t)slot];
    plan.slot = slot;
    plan.prev_valid = (int)meta.tokens.size();
    plan.reuse_pos = reuse_pos;
    plan.divergence = (reuse_pos < plan.prev_valid);
    plan.exact_hit = (!plan.fuzzy_hit && n == plan.prev_valid && reuse_pos == n);
    plan.switched_slot = (prefix_active_slot >= 0 && slot != prefix_active_slot);
    plan.evicted = (!plan.fuzzy_hit && plan.prev_valid > 0 && reuse_pos == 0);
    plan.evicted_valid = plan.evicted ? plan.prev_valid : 0;
    // Cached history in the selected slot only remains valid for [0, reuse_pos).
    meta.tokens.resize((size_t)reuse_pos);
    meta.last_used = ++prefix_slot_clock;
    if (plan.fuzzy_hit) {
        if (draft_kv_slots > 1) {
            const int keep_hi = std::max(n, plan.fuzzy_s_end - plan.fuzzy_delta);
            if (keep_hi < plan.prev_valid) {
                reset_draft_kv_from(keep_hi, slot);
                plan.draft_kv_reset = true;
            }
        } else if (plan.switched_slot) {
            reset_draft_kv_state();
            plan.draft_kv_reset = true;
            plan.fuzzy_skip_draft_shift = true;
        } else {
            const int keep_hi = std::max(n, plan.fuzzy_s_end - plan.fuzzy_delta);
            if (keep_hi < plan.prev_valid) {
                reset_draft_kv_from(keep_hi, 0);
                plan.draft_kv_reset = true;
            }
        }
    } else if (draft_kv_slots > 1) {
        // Per-slot draft KV: keep other slots intact and reset only the diverged tail.
        if (plan.divergence) {
            reset_draft_kv_from(reuse_pos, slot);
            plan.draft_kv_reset = true;
        } else if (reuse_pos == 0) {
            if ((size_t)slot < draft_kv_valid_lo.size()) draft_kv_valid_lo[(size_t)slot] = 0;
            if ((size_t)slot < draft_kv_valid_hi.size()) draft_kv_valid_hi[(size_t)slot] = 0;
        }
    } else {
        // Shared single draft KV arena: full reset on slot switch, tail-only on divergence.
        if (plan.switched_slot) {
            reset_draft_kv_state();
            plan.draft_kv_reset = true;
        } else if (plan.divergence) {
            reset_draft_kv_from(reuse_pos, 0);
            plan.draft_kv_reset = true;
        } else if (reuse_pos == 0) {
            if (!draft_kv_valid_lo.empty()) draft_kv_valid_lo[0] = 0;
            if (!draft_kv_valid_hi.empty()) draft_kv_valid_hi[0] = 0;
        }
    }
    prefix_active_slot = slot;
    return plan;
}

void Model::prefix_pool_commit(const int* tokens, int T, int pos0, int slot) {
    if (prefix_slots_meta.empty()) {
        prefix_pool_slots = std::min(prefix_pool_slots, std::max(1, kv_slots));
        prefix_slots_meta.resize((size_t)std::max(1, prefix_pool_slots));
    }
    if (slot < 0 || slot >= (int)prefix_slots_meta.size()) return;
    if (!tokens || T <= 0 || pos0 < 0) return;
    auto& hist = prefix_slots_meta[(size_t)slot].tokens;
    if ((uint64_t)pos0 + (uint64_t)T > (uint64_t)MAX_SEQ) {
        hist.clear();
        return;
    }
    if (pos0 > (int)hist.size()) {
        // Non-contiguous prefill leaves a gap in cached history: drop the claim.
        hist.clear();
        return;
    }
    // Forward from pos0 overwrites any stale cached rows from pos0 onward.
    hist.resize((size_t)pos0);
    hist.insert(hist.end(), tokens, tokens + T);
}

void Model::apply_fuzzy_kv_shift(Cmd& cmd, int src_pos0, int dst_pos0, int count, int kv_slot,
                                 int total_prompt_len, int prev_valid, bool shift_draft) {
    if (count <= 0) return;
    if (kv_slot < 0 || kv_slot >= std::max(1, kv_slots))
        throw std::runtime_error("apply_fuzzy_kv_shift kv_slot out of range");
    if (src_pos0 < 0 || dst_pos0 < 0 ||
        (uint64_t)src_pos0 + (uint64_t)count > (uint64_t)MAX_SEQ ||
        (uint64_t)dst_pos0 + (uint64_t)count > (uint64_t)MAX_SEQ)
        throw std::runtime_error("apply_fuzzy_kv_shift position range exceeds MAX_SEQ");
    const int delta = dst_pos0 - src_pos0;
    if (delta == 0) return;
    if (!kv_rope_shift_ok || p_kv_rope_shift_f16.pipe == VK_NULL_HANDLE || b_mlp.buf == VK_NULL_HANDLE || b_mlp.bytes == 0)
        throw std::runtime_error("apply_fuzzy_kv_shift called without ready kv_rope_shift_f16 pipeline/scratch");

    auto shift_pair = [&](VkBuf& bk, VkBuf& bv, uint64_t slot_base_words,
                          uint32_t nh, uint32_t D, uint32_t ro_angles, float ro_base) {
        if (D == 0u || (D & 1u) != 0u || D > 512u || nh == 0u)
            throw std::runtime_error("apply_fuzzy_kv_shift invalid head dimensions");
        const uint64_t row_words = (uint64_t)nh * (uint64_t)(D >> 1u);
        const uint64_t row_bytes = row_words * 4ull;
        if (row_bytes == 0ull || b_mlp.bytes < row_bytes)
            throw std::runtime_error("apply_fuzzy_kv_shift scratch buffer too small for 1 KV row");
        const int max_ch = (int)std::min<uint64_t>((uint64_t)count,
                                                   std::min<uint64_t>(b_mlp.bytes / row_bytes, 4096ull));
        auto do_chunk = [&](int off, int ch) {
            const uint64_t src_w = slot_base_words + (uint64_t)(src_pos0 + off) * row_words;
            const uint64_t dst_w = slot_base_words + (uint64_t)(dst_pos0 + off) * row_words;
            const uint64_t nbytes = (uint64_t)ch * row_bytes;
            if (dst_w > (uint64_t)UINT32_MAX)
                throw std::runtime_error("apply_fuzzy_kv_shift word offset exceeds 32-bit range");
            // Value cache: position-invariant, overlap-safe staged copy via b_mlp.
            cmd.copy_buf(bv, b_mlp, src_w * 4ull, 0, nbytes);
            cmd.copy_buf(b_mlp, bv, 0, dst_w * 4ull, nbytes);
            // Key cache: stage into b_mlp then apply half-split R(delta) into dst.
            cmd.copy_buf(bk, b_mlp, src_w * 4ull, 0, nbytes);
            PC_KvRopeShift pc{(uint32_t)ch, nh, D, ro_angles, ro_base, (int32_t)delta, 0u, (uint32_t)dst_w};
            cmd.dispatch(p_kv_rope_shift_f16, {&b_mlp, &bk}, &pc, sizeof(pc), (uint32_t)ch * nh, 1, 1);
        };
        if (delta > 0) {
            // Right shift: process chunks from tail to head so overlapping ranges never clobber unread rows.
            for (int end = count; end > 0; end -= max_ch) {
                int ch = std::min(max_ch, end);
                do_chunk(end - ch, ch);
            }
        } else {
            // Left shift: process chunks from head to tail.
            for (int off = 0; off < count; off += max_ch) {
                int ch = std::min(max_ch, count - off);
                do_chunk(off, ch);
            }
        }
    };

    // Controlled-approximation differential KV shift: rotates/moves [src_pos0, src_pos0+count)
    // across all own-KV layers (including full-attention 5,11,17,23 with partial_rotary NoPE
    // bit-exact preservation) and per-slot DFlash draft_kv (W=1024). Segment 1 [a, r_end) and
    // Segment 2 [s_end, P) recompute exact KV for edited/halo/tail spans; quality (KL/top1/tau)
    // is validated empirically, and IRIS_SERVE_FUZZY_HALO may be raised (e.g. 1024) as needed.
    for (int l = 0; l < cfg.first_shared; ++l) {
        if (kv_k[(size_t)l].buf == VK_NULL_HANDLE || kv_v[(size_t)l].buf == VK_NULL_HANDLE) continue;
        const uint32_t D = (uint32_t)layers[(size_t)l].D;
        const bool full = (cfg.layer_types[(size_t)l] == 1);
        const uint32_t ro_angles = full
            ? std::min<uint32_t>(D / 2u, (uint32_t)(cfg.partial_rotary * D / 2.0f))
            : (D / 2u);
        const float ro_base = full ? cfg.rope_theta_full : cfg.rope_theta_sliding;
        const uint64_t row_words = (uint64_t)cfg.n_kv * (uint64_t)(D >> 1u);
        const uint64_t slot_base_words = (uint64_t)kv_slot * (uint64_t)MAX_SEQ * row_words;
        shift_pair(kv_k[(size_t)l], kv_v[(size_t)l], slot_base_words,
                   (uint32_t)cfg.n_kv, D, ro_angles, ro_base);
    }

    if (dflash_enabled && draft && !draft_kv_k.empty() && shift_draft) {
        const int dslot = (draft_kv_slots > 1) ? kv_slot : 0;
        const size_t dbase = (size_t)dslot * (size_t)draft->n_layers;
        const uint32_t dD = (uint32_t)draft->head_dim;
        const uint32_t dnh = (uint32_t)draft->n_kv;
        const uint32_t dro = dD / 2u;
        const uint64_t drow_bytes = (uint64_t)dnh * (uint64_t)dD * 2ull;
        for (int l = 0; l < draft->n_layers; ++l) {
            size_t idx = dbase + (size_t)l;
            if (idx >= draft_kv_k.size() || idx >= draft_kv_v.size()) break;
            shift_pair(draft_kv_k[idx], draft_kv_v[idx], 0ull, dnh, dD, dro, draft->rope_theta);
        }
        // When delta < 0 (deletion), host reset_draft_kv_from preserved [P, src_pos0 + count)
        // until the shift finished; zero that stale tail now on the GPU.
        const int clear_hi = std::min((int)MAX_SEQ, std::min(prev_valid, src_pos0 + count));
        if (total_prompt_len >= 0 && clear_hi > total_prompt_len && (drow_bytes % 4ull) == 0ull) {
            const uint64_t zoff = (uint64_t)total_prompt_len * drow_bytes;
            const uint64_t zbytes = (uint64_t)(clear_hi - total_prompt_len) * drow_bytes;
            bool did_fill = false;
            for (int l = 0; l < draft->n_layers; ++l) {
                size_t idx = dbase + (size_t)l;
                if (idx >= draft_kv_k.size() || idx >= draft_kv_v.size()) break;
                if (zoff + zbytes <= draft_kv_k[idx].bytes) {
                    vkCmdFillBuffer(cmd.cb, draft_kv_k[idx].buf, zoff, zbytes, 0u);
                    did_fill = true;
                }
                if (zoff + zbytes <= draft_kv_v[idx].bytes) {
                    vkCmdFillBuffer(cmd.cb, draft_kv_v[idx].buf, zoff, zbytes, 0u);
                    did_fill = true;
                }
            }
            if (did_fill) cmd.barrier();
        }
        if ((int)draft_kv_valid_lo.size() > dslot && (int)draft_kv_valid_hi.size() > dslot) {
            int& lo = draft_kv_valid_lo[(size_t)dslot];
            int& hi = draft_kv_valid_hi[(size_t)dslot];
            int lo_s = std::max(lo, src_pos0);
            int hi_s = std::min(hi, src_pos0 + count);
            if (lo < hi && lo_s < hi_s) {
                lo = lo_s + delta;
                hi = hi_s + delta;
                if (total_prompt_len >= 0 && hi > total_prompt_len) hi = total_prompt_len;
                if (lo >= hi) { lo = 0; hi = 0; }
            } else {
                lo = 0;
                hi = 0;
            }
        }
    }
}

int Model::prefill_with_plan(const std::vector<int>& ids, const PrefixReusePlan& plan,
                             Cmd& cmd, int kv_slot) {
    const int P = (int)ids.size();
    if (P <= 0) throw std::runtime_error("prefill_with_plan called with empty token sequence");
    if ((uint64_t)P > (uint64_t)MAX_SEQ)
        throw std::runtime_error("prefill_with_plan prompt exceeds MAX_SEQ");
    int lastT = 0;
    if (!plan.fuzzy_hit) {
        int compute_from = std::min(plan.reuse_pos, P);
        if (compute_from >= P) compute_from = P - 1;
        if (compute_from < 0) compute_from = 0;
        for (int pos = compute_from; pos < P;) {
            int T = std::min<int>((int)MAX_T, P - pos);
            int tail_rows = (pos + T < P) ? 0 : 1;
            forward(ids.data() + pos, T, pos, cmd, true, false, true, kv_slot, nullptr, nullptr, tail_rows, P);
            lastT = T;
            pos += T;
        }
        return lastT;
    }

    const int a = plan.reuse_pos;
    const int r_end = plan.fuzzy_r_end;
    const int s_end = plan.fuzzy_s_end;
    const int delta = plan.fuzzy_delta;
    const int saved = s_end - r_end;
    const int src_pos0 = r_end - delta;
    if (a < 0 || r_end < a || saved <= 0 || s_end >= P ||
        src_pos0 < 0 || src_pos0 + saved > plan.prev_valid || plan.prev_valid > (int)MAX_SEQ) {
        throw std::runtime_error("prefill_with_plan invalid fuzzy plan bounds");
    }

    // 1) Shift/re-rotate cached KV [r_end - delta, s_end - delta) -> [r_end, s_end) before Segment 1 overwrites.
    if (delta != 0) {
        apply_fuzzy_kv_shift(cmd, src_pos0, r_end, saved, kv_slot, P, plan.prev_valid, !plan.fuzzy_skip_draft_shift);
    }

    // 2) Segment 1: recompute edited span + sliding-window halo [a, r_end) (tail_rows=0 elides shared tail).
    for (int pos = a; pos < r_end;) {
        int T = std::min<int>((int)MAX_T, r_end - pos);
        forward(ids.data() + pos, T, pos, cmd, true, false, true, kv_slot, nullptr, nullptr, 0, P);
        pos += T;
    }

    // 3) Advance KV token history across the reused block [r_end, s_end) so Segment 2 commits contiguously.
    if (prefix_reuse_enabled) {
        if (prefix_pool_slots > 1) prefix_pool_commit(ids.data() + r_end, saved, r_end, kv_slot);
        else if (kv_slot == 0) prefix_commit(ids.data() + r_end, saved, r_end);
    }

    // 4) Segment 2: recompute trailing suffix/tail [s_end, P) producing final hidden state in b_y[lastT - 1].
    for (int pos = s_end; pos < P;) {
        int T = std::min<int>((int)MAX_T, P - pos);
        int tail_rows = (pos + T < P) ? 0 : 1;
        forward(ids.data() + pos, T, pos, cmd, true, false, true, kv_slot, nullptr, nullptr, tail_rows, P);
        lastT = T;
        pos += T;
    }
    return lastT;
}

void Model::debug_dump_target_kv(Cmd& cmd, const std::string& dir, int64_t positions, int kv_slot) {
    if (kv_slot < 0 || kv_slot >= std::max(1, kv_slots))
        throw std::runtime_error("debug_dump_target_kv kv_slot out of range");
    if (positions < 0 || positions > (int64_t)MAX_SEQ)
        throw std::runtime_error("debug_dump_target_kv positions out of range");
    if (positions == 0) return;
    cmd.flush();
    int nlayers = (int)kv_k.size();
    for (int l = 0; l < nlayers; ++l) {
        if (kv_k[l].bytes == 0) continue;
        uint64_t D = (uint64_t)cfg.n_kv * (cfg.layer_types[l] == 1 ? cfg.head_dim_full : cfg.head_dim_sliding);
        if (D > UINT64_MAX / 2ull || (uint64_t)MAX_SEQ > UINT64_MAX / (D * 2ull))
            throw std::runtime_error("debug_dump_target_kv size overflow");
        uint64_t row_bytes = D * 2ull;
        uint64_t slot_off = (uint64_t)kv_slot * (uint64_t)MAX_SEQ * row_bytes;
        uint64_t bytes = (uint64_t)positions * row_bytes;
        if (bytes == 0 || slot_off > kv_k[l].bytes || bytes > kv_k[l].bytes - slot_off) continue;
        if (slot_off > kv_v[l].bytes || bytes > kv_v[l].bytes - slot_off) continue;
        std::vector<uint16_t> tmp((size_t)(bytes / 2ull));
        ctx->download(kv_k[l], tmp.data(), bytes, slot_off);
        FILE* f = std::fopen((dir + "/tgt_kv_k" + std::to_string(l) + ".bin").c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 2, tmp.size(), f); std::fclose(f); }
        ctx->download(kv_v[l], tmp.data(), bytes, slot_off);
        f = std::fopen((dir + "/tgt_kv_v" + std::to_string(l) + ".bin").c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 2, tmp.size(), f); std::fclose(f); }
    }
}
void Model::debug_dump_draft_kv(Cmd& cmd, const std::string& dir, int64_t positions, int kv_slot) {
    if (!draft) return;
    const int n_dslots = std::max(1, draft_kv_slots);
    if (kv_slot < 0 || kv_slot >= n_dslots)
        throw std::runtime_error("debug_dump_draft_kv kv_slot out of range");
    if (positions < 0 || positions > (int64_t)MAX_SEQ)
        throw std::runtime_error("debug_dump_draft_kv positions out of range");
    if (positions == 0) return;
    uint64_t dt = (uint64_t)draft->n_kv * (uint64_t)draft->head_dim;
    if (dt > UINT64_MAX / 2ull || (uint64_t)positions > UINT64_MAX / (dt * 2ull))
        throw std::runtime_error("debug_dump_draft_kv size overflow");
    uint64_t bytes = (uint64_t)positions * dt * 2ull;
    if (bytes == 0) return;
    cmd.flush();
    const size_t dbase = (size_t)kv_slot * (size_t)draft->n_layers;
    std::vector<uint16_t> tmp;
    for (int l = 0; l < draft->n_layers; ++l) {
        size_t idx = dbase + (size_t)l;
        if (idx >= draft_kv_k.size() || idx >= draft_kv_v.size()) continue;
        if (bytes > draft_kv_k[idx].bytes || bytes > draft_kv_v[idx].bytes) continue;
        if (tmp.empty()) tmp.resize((size_t)(bytes / 2ull));
        ctx->download(draft_kv_k[idx], tmp.data(), bytes, 0);
        FILE* f = std::fopen((dir + "/draft_kv_k" + std::to_string(l) + ".bin").c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 2, tmp.size(), f); std::fclose(f); }
        ctx->download(draft_kv_v[idx], tmp.data(), bytes, 0);
        f = std::fopen((dir + "/draft_kv_v" + std::to_string(l) + ".bin").c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 2, tmp.size(), f); std::fclose(f); }
    }
}

std::vector<float> Model::run_logits(const std::vector<int>& tokens, int pos0, Cmd& cmd) {
    forward(tokens.data(), (int)tokens.size(), pos0, cmd);
    return lm_head_rows(cmd, 0, (int)tokens.size());
}

} // namespace iris
