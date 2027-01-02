#include "draft.hpp"
#include "json.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

namespace iris {

namespace {
uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::runtime_error(std::string("draft integer overflow: ") + what);
    return a * b;
}
void pread_all2(int fd, void* buf, size_t n, uint64_t off) {
    char* p = (char*)buf;
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, (off_t)off);
        if (r <= 0) throw std::runtime_error("draft pread failed");
        p += r; off += (uint64_t)r; n -= (size_t)r;
    }
}
struct DraftEntry { std::string name; std::vector<uint64_t> dims; uint32_t dtype; uint64_t offset, nbytes; };
struct DraftTensorSpec { uint32_t dtype; std::vector<uint64_t> dims; bool q4_eligible = false; };
uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* what) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        throw std::runtime_error(std::string("draft integer overflow: ") + what);
    return a + b;
}
inline uint64_t draft_q4_tiled_group_off(uint64_t row, uint64_t g, uint64_t ng) {
    return ((((row >> 6) * ng + g) * 64ull + (row & 63ull)) * 64ull);
}
}

DraftModel::~DraftModel() { destroy(); }

void DraftModel::destroy() {
    if (!ctx) return;
    for (auto& kv : weights) ctx->destroy_buffer(kv.second);
    weights.clear();
    layers.clear();
    fc = enc_output_norm = output_norm = nullptr;
    has_q4_weights = false;
    ctx = nullptr;
}

VkBuf* DraftModel::W(const std::string& name) {
    auto it = weights.find(name);
    if (it == weights.end()) throw std::runtime_error("draft missing tensor: " + name);
    return &it->second;
}

void DraftModel::load(VkCtx& c, const std::string& iris_path, bool allow_q4, bool tile_q4) {
    destroy();
    ctx = &c;
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    };
    try {
        int raw_fd = ::open(iris_path.c_str(), O_RDONLY);
        if (raw_fd < 0) throw std::runtime_error("cannot open draft IRIS: " + iris_path);
        FdGuard fg{raw_fd};
        int fd = fg.fd;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 20)
            throw std::runtime_error("draft invalid IRIS file size: " + iris_path);
        const uint64_t file_size = (uint64_t)st.st_size;
        auto pread = [&](void* buf, size_t n, uint64_t off) { pread_all2(fd, buf, n, off); };
        char magic[4]; pread(magic, 4, 0);
        if (std::memcmp(magic, IRIS_MAGIC, 4) != 0) throw std::runtime_error("draft bad magic");
        uint32_t ver = 0, ntensors = 0; uint64_t cfg_len = 0;
        pread(&ver, 4, 4); pread(&ntensors, 4, 8); pread(&cfg_len, 8, 12);
        // Accept both header versions: v1 (legacy) and v2 (Q3_AFFINE_G128). Q3 dtype
        // is never valid for the draft model and is rejected below as unsupported.
        if (ver != 1 && ver != 2) throw std::runtime_error("draft unsupported version");
        if (cfg_len > (64ull << 20) || 20ull + cfg_len > file_size)
            throw std::runtime_error("draft cfg_len out of bounds");
        if (ntensors > (1u << 20))
            throw std::runtime_error("draft ntensors exceeds cap");
        std::string cfg_json; cfg_json.resize((size_t)cfg_len);
        uint64_t pos = 20;
        pread(cfg_json.data(), (size_t)cfg_len, pos); pos += cfg_len;
        auto need_bytes = [&](uint64_t n) {
            if (n > file_size - pos) throw std::runtime_error("draft header truncated");
        };
        std::vector<DraftEntry> entries; entries.reserve(ntensors);
        for (uint32_t i = 0; i < ntensors; ++i) {
            need_bytes(4);
            uint32_t nl = 0; pread(&nl, 4, pos); pos += 4;
            if (nl > 4096u) throw std::runtime_error("draft tensor name too long");
            need_bytes(nl);
            std::string name; name.resize(nl); pread(name.data(), nl, pos); pos += nl;
            need_bytes(4);
            uint32_t nd = 0; pread(&nd, 4, pos); pos += 4;
            if (nd > 8u) throw std::runtime_error("draft tensor ndim exceeds cap");
            need_bytes((uint64_t)nd * 8ull);
            std::vector<uint64_t> dims(nd);
            for (uint32_t d = 0; d < nd; ++d) { pread(&dims[d], 8, pos); pos += 8; }
            need_bytes(20);
            uint32_t dt = 0; uint64_t off = 0, nb = 0;
            pread(&dt, 4, pos); pread(&off, 8, pos + 4); pread(&nb, 8, pos + 12); pos += 20;
            if (off > file_size || nb > file_size - off)
                throw std::runtime_error("draft tensor offset/nbytes out of bounds: " + name);
            entries.push_back({name, dims, dt, off, nb});
        }
        Json jc = parse_json(cfg_json);
        if (!jc.is_object()) throw std::runtime_error("draft config root must be JSON object");
        const Json* d = &jc;
        if (const Json* df = jc.find("dflash")) {
            if (!df->is_object()) throw std::runtime_error("draft \"dflash\" config must be object");
            d = df;
        }
        auto get_bounded_i = [&](const char* key, int64_t defv, int64_t lo, int64_t hi) -> int {
            int64_t v = defv;
            if (const Json* jv = d->find(key)) {
                if (!jv->is_number()) throw std::runtime_error(std::string("draft config non-numeric: ") + key);
                v = jv->as_int();
            }
            if (v < lo || v > hi)
                throw std::runtime_error(std::string("draft config out of range: ") + key);
            return (int)v;
        };
        n_layers = get_bounded_i("block_count", 5, 1, 256);
        hidden = get_bounded_i("embedding_length", 2560, Q8_BLOCK, 65536);
        ff = get_bounded_i("feed_forward_length", 5120, Q8_BLOCK, 262144);
        n_heads = get_bounded_i("attention_head_count", 32, 1, 1024);
        n_kv = get_bounded_i("attention_head_count_kv", 8, 1, 1024);
        head_dim = get_bounded_i("attention_key_length", 128, 128, 128);
        block_size = get_bounded_i("block_size", 8, 1, 256);
        sliding_window = get_bounded_i("sliding_window", 1024, 1, 1 << 20);
        if ((hidden % Q8_BLOCK) != 0 || (ff % Q8_BLOCK) != 0)
            throw std::runtime_error("draft hidden/ff must be multiples of 32");
        if (n_heads < n_kv || (n_heads % n_kv) != 0)
            throw std::runtime_error("draft n_heads must be divisible by and >= n_kv");
        if (((n_heads * head_dim) % Q8_BLOCK) != 0 || ((n_kv * head_dim) % Q8_BLOCK) != 0)
            throw std::runtime_error("draft attention widths must be multiples of 32");
        rms_eps = (float)d->get_double("attention_layer_norm_rms_epsilon", 1e-6);
        rope_theta = (float)d->get_double("rope_freq_base", 1000000.0);
        embedding_scale = (float)d->get_double("embedding_scale", 50.59644317626953);
        mask_token_id = get_bounded_i("mask_token_id", 4, 0, std::numeric_limits<int>::max());
        if (const Json* ac = d->find("attention_causal")) {
            if (!ac->is_bool()) throw std::runtime_error("draft attention_causal must be bool");
            causal = ac->as_bool();
        }
        target_layers.clear();
        if (const Json* tl = d->find("target_layers")) {
            if (!tl->is_array()) throw std::runtime_error("draft target_layers must be array");
            if (tl->arr.size() > 64u) throw std::runtime_error("draft target_layers exceeds cap");
            for (const Json& v : tl->arr) {
                if (!v.is_number()) throw std::runtime_error("draft target_layers entry must be integer");
                int64_t lv = v.as_int();
                if (lv < 0 || lv > std::numeric_limits<int>::max())
                    throw std::runtime_error("draft target_layers entry out of range");
                target_layers.push_back((int)lv);
            }
        }
        if (target_layers.empty()) target_layers = {6, 12, 18, 24, 36};
        const uint64_t fcin_u64 = checked_mul_u64((uint64_t)target_layers.size(), (uint64_t)hidden, "fc input width");
        if (fcin_u64 == 0 || fcin_u64 > std::numeric_limits<uint32_t>::max() || (fcin_u64 % Q8_BLOCK) != 0)
            throw std::runtime_error("draft fc input width invalid");
        {
            uint32_t esbits = 0; float es = 50.59644317626953f; std::memcpy(&esbits, &es, 4);
            uint32_t gotbits = 0; float got = embedding_scale; std::memcpy(&gotbits, &got, 4);
            if (gotbits != esbits) throw std::runtime_error("draft embedding_scale mismatch");
            if (causal) throw std::runtime_error("draft causal=true unsupported");
            if (sliding_window != 1024) throw std::runtime_error("draft sliding_window !=1024");
            if (mask_token_id != 4) throw std::runtime_error("draft mask_token_id !=4");
            if (rope_theta != 1000000.0f) throw std::runtime_error("draft rope base !=1e6");
            if (rms_eps != 1e-6f) throw std::runtime_error("draft rms eps !=1e-6");
            for (const char* sk : {"attention.scale", "attention.value_scale"}) {
                const Json* sv = d->find(sk);
                if (sv && sv->is_number() && sv->as_double() != 0.0) throw std::runtime_error(std::string("draft scale key nonzero: ")+sk);
            }
            const Json* sc = d->find("final_logit_softcapping");
            if (sc && sc->is_number() && sc->as_double() != 0.0) throw std::runtime_error("draft softcap nonzero");
        }
        swa_pattern.assign(n_layers, true);
        if (const Json* sp = d->find("sliding_window_pattern")) {
            if (!sp->is_array()) throw std::runtime_error("draft sliding_window_pattern must be array");
            for (int i = 0; i < n_layers; ++i) {
                if ((size_t)i < sp->arr.size()) {
                    if (!sp->arr[i].is_bool())
                        throw std::runtime_error("draft sliding_window_pattern entry must be bool");
                    swa_pattern[i] = sp->arr[i].as_bool();
                    if (!swa_pattern[i])
                        throw std::runtime_error("draft sliding_window_pattern with false entry unsupported");
                }
            }
        }
        const uint64_t Hu = (uint64_t)hidden;
        const uint64_t FFu = (uint64_t)ff;
        const uint64_t QWu = (uint64_t)n_heads * (uint64_t)head_dim;
        const uint64_t KVWu = (uint64_t)n_kv * (uint64_t)head_dim;
        const uint64_t HDu = (uint64_t)head_dim;
        const uint32_t dt_q8 = (uint32_t)DType::Q8_0;
        const uint32_t dt_f32 = (uint32_t)DType::F32;
        std::unordered_map<std::string, DraftTensorSpec> expected;
        expected.emplace("fc.weight", DraftTensorSpec{dt_q8, {Hu, fcin_u64}, true});
        expected.emplace("enc.output_norm.weight", DraftTensorSpec{dt_f32, {Hu}, false});
        expected.emplace("output_norm.weight", DraftTensorSpec{dt_f32, {Hu}, false});
        for (int i = 0; i < n_layers; ++i) {
            std::string L = "blk." + std::to_string(i) + ".";
            expected.emplace(L + "attn_norm.weight", DraftTensorSpec{dt_f32, {Hu}, false});
            expected.emplace(L + "attn_q.weight", DraftTensorSpec{dt_q8, {QWu, Hu}, true});
            expected.emplace(L + "attn_k.weight", DraftTensorSpec{dt_q8, {KVWu, Hu}, true});
            expected.emplace(L + "attn_v.weight", DraftTensorSpec{dt_q8, {KVWu, Hu}, true});
            expected.emplace(L + "attn_output.weight", DraftTensorSpec{dt_q8, {Hu, QWu}, true});
            expected.emplace(L + "attn_q_norm.weight", DraftTensorSpec{dt_f32, {HDu}, false});
            expected.emplace(L + "attn_k_norm.weight", DraftTensorSpec{dt_f32, {HDu}, false});
            expected.emplace(L + "ffn_norm.weight", DraftTensorSpec{dt_f32, {Hu}, false});
            expected.emplace(L + "ffn_gate.weight", DraftTensorSpec{dt_q8, {FFu, Hu}, true});
            expected.emplace(L + "ffn_up.weight", DraftTensorSpec{dt_q8, {FFu, Hu}, true});
            expected.emplace(L + "ffn_down.weight", DraftTensorSpec{dt_q8, {Hu, FFu}, true});
        }
        struct BufGuard {
            VkCtx* c = nullptr;
            VkBuf b{};
            bool active = false;
            ~BufGuard() { if (active && c) c->destroy_buffer(b); }
        };
        uint32_t q4_count = 0;
        for (auto& e : entries) {
            if (weights.count(e.name))
                throw std::runtime_error("draft duplicate tensor name: " + e.name);
            if (auto sit = expected.find(e.name); sit != expected.end()) {
                const bool is_q4_allowed = sit->second.q4_eligible && e.dtype == (uint32_t)DType::Q4_AFFINE_G128;
                if (is_q4_allowed && !allow_q4)
                    throw std::runtime_error("draft Q4_AFFINE_G128 tensor requires IRIS_DRAFT_Q4=1 (fail-closed): " + e.name);
                if (e.dtype != sit->second.dtype && !is_q4_allowed)
                    throw std::runtime_error("draft unexpected dtype for " + e.name);
                if (e.dims != sit->second.dims)
                    throw std::runtime_error("draft unexpected shape for " + e.name);
            } else if (e.dtype == (uint32_t)DType::Q4_AFFINE_G128 && !allow_q4) {
                throw std::runtime_error("draft Q4_AFFINE_G128 tensor requires IRIS_DRAFT_Q4=1 (fail-closed): " + e.name);
            }
            uint64_t numel = 1;
            for (auto dd : e.dims) numel = checked_mul_u64(numel, dd, "tensor numel");
            if (numel == 0)
                throw std::runtime_error("draft zero-numel tensor: " + e.name);
            BufGuard bg;
            bg.c = ctx;
            if (e.dtype == (uint32_t)DType::Q8_0) {
                if (numel % Q8_BLOCK != 0) throw std::runtime_error("draft q8 numel");
                uint64_t nblocks = numel / Q8_BLOCK;
                if (e.nbytes != checked_mul_u64(nblocks, 34ull, "q8 file bytes"))
                    throw std::runtime_error("draft q8 nbytes mismatch for " + e.name);
                uint64_t dbytes = checked_mul_u64(nblocks, 36ull, "q8 device bytes");
                bg.b = ctx->create_buffer(dbytes, true);
                bg.active = true;
                const uint64_t blocks_per_chunk = 1u << 20;
                std::vector<uint8_t> raw; std::vector<uint32_t> out;
                uint64_t b0 = 0;
                while (b0 < nblocks) {
                    uint64_t nb = std::min<uint64_t>(blocks_per_chunk, nblocks - b0);
                    raw.resize((size_t)(nb * 34ull));
                    pread(raw.data(), raw.size(), e.offset + b0 * 34ull);
                    out.resize((size_t)(nb * 9ull));
                    for (uint64_t i = 0; i < nb; ++i) {
                        const uint8_t* s = raw.data() + i * 34ull;
                        uint32_t* o = out.data() + i * 9ull;
                        uint32_t sb = (uint32_t)(s[0] | (s[1] << 8));
                        if ((sb & 0x7C00u) == 0x7C00u)
                            throw std::runtime_error("draft non-finite Q8 fp16 scale in " + e.name);
                        o[0] = sb;
                        for (int w = 0; w < 8; ++w) {
                            uint32_t word = 0;
                            for (int k = 0; k < 4; ++k) word |= (uint32_t)s[2 + w * 4 + k] << (8 * k);
                            o[1 + w] = word;
                        }
                    }
                    uint64_t dst_off = b0 * 36ull;
                    uint64_t cbytes = (uint64_t)out.size() * 4ull;
                    if (dst_off > dbytes || cbytes > dbytes - dst_off || dst_off + cbytes > bg.b.bytes)
                        throw std::runtime_error("draft q8 chunk write out of bounds: " + e.name);
                    std::memcpy((char*)bg.b.mapped + dst_off, out.data(), (size_t)cbytes);
                    b0 += nb;
                }
                bg.b.ir_dtype = (uint32_t)DType::Q8_0;
            } else if (e.dtype == (uint32_t)DType::Q4_AFFINE_G128) {
                if (!allow_q4)
                    throw std::runtime_error("draft Q4_AFFINE_G128 tensor requires IRIS_DRAFT_Q4=1: " + e.name);
                if (e.dims.size() != 2 || e.dims[0] == 0 || e.dims[1] == 0)
                    throw std::runtime_error("draft Q4 tensor must be non-empty 2D: " + e.name);
                const uint64_t rows = e.dims[0];
                const uint64_t row_elems = e.dims[1];
                if ((row_elems % Q4_GROUP) != 0ull)
                    throw std::runtime_error("draft Q4 row width not multiple of 128: " + e.name);
                const uint64_t ng = row_elems / Q4_GROUP;
                const uint64_t expect_disk = checked_mul_u64(
                    checked_mul_u64(rows, ng, "draft q4 groups"), sizeof(BlockQ4AffineG128), "draft q4 disk bytes");
                if (e.nbytes != expect_disk)
                    throw std::runtime_error("draft q4 nbytes mismatch for " + e.name);
                const uint64_t nib_row = row_elems / 2ull;
                if ((nib_row % 16ull) != 0ull)
                    throw std::runtime_error("draft q4 nibble row not 16B aligned: " + e.name);
                const uint64_t meta_stride = ((ng * 4ull) + 15ull) & ~15ull;
                const uint64_t nib_bytes = checked_mul_u64(rows, nib_row, "draft q4 nib bytes");
                const uint64_t meta_bytes = checked_mul_u64(rows, meta_stride, "draft q4 meta bytes");
                if ((nib_bytes / 4ull) > std::numeric_limits<uint32_t>::max() ||
                    (meta_stride / 4ull) > std::numeric_limits<uint32_t>::max())
                    throw std::runtime_error("draft q4 meta offset/stride exceeds u32: " + e.name);
                const uint64_t dbytes = checked_add_u64(nib_bytes, meta_bytes, "draft q4 gpu bytes");
                bg.b = ctx->create_buffer(dbytes, true);
                bg.active = true;
                const bool can_tile = tile_q4 && ((rows % 64ull) == 0ull);
                const uint64_t src_row_bytes = ng * sizeof(BlockQ4AffineG128);
                const uint64_t rows_per_chunk = std::max<uint64_t>(1ull, (64ull << 20) / src_row_bytes);
                std::vector<uint8_t> raw;
                uint64_t r0 = 0;
                while (r0 < rows) {
                    const uint64_t nr = std::min<uint64_t>(rows_per_chunk, rows - r0);
                    raw.resize((size_t)(nr * src_row_bytes));
                    pread(raw.data(), raw.size(), e.offset + r0 * src_row_bytes);
                    for (uint64_t rr = 0; rr < nr; ++rr) {
                        const uint64_t row = r0 + rr;
                        const uint8_t* src = raw.data() + rr * src_row_bytes;
                        uint8_t* dmeta = (uint8_t*)bg.b.mapped + nib_bytes + row * meta_stride;
                        if (meta_stride > ng * 4ull) std::memset(dmeta, 0, (size_t)meta_stride);
                        for (uint64_t g = 0; g < ng; ++g) {
                            const uint8_t* grp = src + g * sizeof(BlockQ4AffineG128);
                            const uint32_t sb = (uint32_t)(grp[0] | (grp[1] << 8));
                            const uint32_t mb = (uint32_t)(grp[2] | (grp[3] << 8));
                            if ((sb & 0x7C00u) == 0x7C00u || (mb & 0x7C00u) == 0x7C00u)
                                throw std::runtime_error("draft non-finite Q4 fp16 scale/min in " + e.name);
                            const uint64_t noff = can_tile ? draft_q4_tiled_group_off(row, g, ng)
                                                           : (row * nib_row + g * 64ull);
                            if (noff + 64ull > nib_bytes)
                                throw std::runtime_error("draft q4 nibble write out of bounds: " + e.name);
                            std::memcpy((uint8_t*)bg.b.mapped + noff, grp + 4, 64);
                            const uint32_t mw = sb | (mb << 16);
                            std::memcpy(dmeta + g * 4ull, &mw, 4);
                        }
                    }
                    r0 += nr;
                }
                bg.b.ir_dtype = (uint32_t)DType::Q4_AFFINE_G128;
                bg.b.q4_nib_off = 0;
                bg.b.q4_meta_off = nib_bytes;
                bg.b.q4_meta_stride = meta_stride;
                bg.b.q4_tiled = can_tile;
                bg.b.q4_tile_rows = can_tile ? (uint32_t)rows : 0u;
                ++q4_count;
            } else if (e.dtype == (uint32_t)DType::F32) {
                uint64_t dbytes = checked_mul_u64(numel, 4ull, "f32 bytes");
                if (dbytes != e.nbytes) throw std::runtime_error("draft f32 size");
                bg.b = ctx->create_buffer(dbytes, true);
                bg.active = true;
                pread(bg.b.mapped, (size_t)dbytes, e.offset);
                const float* fp = (const float*)bg.b.mapped;
                for (uint64_t i = 0; i < numel; ++i) {
                    if (!std::isfinite(fp[i]))
                        throw std::runtime_error("draft non-finite F32 weight in " + e.name);
                }
                bg.b.ir_dtype = (uint32_t)DType::F32;
            } else {
                throw std::runtime_error("draft unsupported dtype " + std::to_string(e.dtype) + " for " + e.name);
            }
            weights.emplace(e.name, bg.b);
            bg.active = false;
        }
        fc = W("fc.weight");
        enc_output_norm = W("enc.output_norm.weight");
        output_norm = W("output_norm.weight");
        layers.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            std::string L = "blk." + std::to_string(i) + ".";
            auto& w = layers[i];
            w.attn_norm = W(L + "attn_norm.weight");
            w.attn_q = W(L + "attn_q.weight");
            w.attn_k = W(L + "attn_k.weight");
            w.attn_v = W(L + "attn_v.weight");
            w.attn_output = W(L + "attn_output.weight");
            w.attn_q_norm = W(L + "attn_q_norm.weight");
            w.attn_k_norm = W(L + "attn_k_norm.weight");
            w.ffn_norm = W(L + "ffn_norm.weight");
            w.ffn_gate = W(L + "ffn_gate.weight");
            w.ffn_up = W(L + "ffn_up.weight");
            w.ffn_down = W(L + "ffn_down.weight");
        }
        has_q4_weights = (q4_count > 0);
        std::fprintf(stderr, "draft loaded: %zu tensors (q4=%u), layers=%d H=%d FF=%d heads=%d/%d hd=%d block=%d swa=%d causal=%d taps=[",
                     weights.size(), q4_count, n_layers, hidden, ff, n_heads, n_kv, head_dim, block_size, sliding_window, (int)causal);
        for (size_t i = 0; i < target_layers.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", target_layers[i]);
        std::fprintf(stderr, "]\n");
    } catch (...) {
        destroy();
        throw;
    }
}

} // namespace iris
