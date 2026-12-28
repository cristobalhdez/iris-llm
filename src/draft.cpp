#include "draft.hpp"
#include "json.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unistd.h>
#include <fcntl.h>

namespace iris {

namespace {
void pread_all2(int fd, void* buf, size_t n, uint64_t off) {
    char* p = (char*)buf;
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, (off_t)off);
        if (r <= 0) throw std::runtime_error("draft pread failed");
        p += r; off += (uint64_t)r; n -= (size_t)r;
    }
}
struct DraftEntry { std::string name; std::vector<uint64_t> dims; uint32_t dtype; uint64_t offset, nbytes; };
}

DraftModel::~DraftModel() { destroy(); }

void DraftModel::destroy() {
    if (!ctx) return;
    for (auto& kv : weights) ctx->destroy_buffer(kv.second);
    weights.clear();
    layers.clear();
    fc = enc_output_norm = output_norm = nullptr;
    ctx = nullptr;
}

VkBuf* DraftModel::W(const std::string& name) {
    auto it = weights.find(name);
    if (it == weights.end()) throw std::runtime_error("draft missing tensor: " + name);
    return &it->second;
}

void DraftModel::load(VkCtx& c, const std::string& iris_path) {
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
        auto pread = [&](void* buf, size_t n, uint64_t off) { pread_all2(fd, buf, n, off); };
        char magic[4]; pread(magic, 4, 0);
        if (std::memcmp(magic, IRIS_MAGIC, 4) != 0) throw std::runtime_error("draft bad magic");
        uint32_t ver = 0, ntensors = 0; uint64_t cfg_len = 0;
        pread(&ver, 4, 4); pread(&ntensors, 4, 8); pread(&cfg_len, 8, 12);
        // Accept both header versions: v1 (legacy) and v2 (Q3_AFFINE_G128). Q3 dtype
        // is never valid for the draft model and is rejected below as unsupported.
        if (ver != 1 && ver != 2) throw std::runtime_error("draft unsupported version");
        std::string cfg_json; cfg_json.resize(cfg_len);
        uint64_t pos = 20;
        pread(cfg_json.data(), cfg_len, pos); pos += cfg_len;
        std::vector<DraftEntry> entries; entries.reserve(ntensors);
        for (uint32_t i = 0; i < ntensors; ++i) {
            uint32_t nl = 0; pread(&nl, 4, pos); pos += 4;
            std::string name; name.resize(nl); pread(name.data(), nl, pos); pos += nl;
            uint32_t nd = 0; pread(&nd, 4, pos); pos += 4;
            std::vector<uint64_t> dims(nd);
            for (uint32_t d = 0; d < nd; ++d) { pread(&dims[d], 8, pos); pos += 8; }
            uint32_t dt = 0; uint64_t off = 0, nb = 0;
            pread(&dt, 4, pos); pread(&off, 8, pos + 4); pread(&nb, 8, pos + 12); pos += 20;
            entries.push_back({name, dims, dt, off, nb});
        }
        Json jc = parse_json(cfg_json);
        const Json* d = jc.find("dflash");
        if (!d || !d->is_object()) d = &jc;
        n_layers = (int)d->get_int("block_count", 5);
        hidden = (int)d->get_int("embedding_length", 2560);
        ff = (int)d->get_int("feed_forward_length", 5120);
        n_heads = (int)d->get_int("attention_head_count", 32);
        n_kv = (int)d->get_int("attention_head_count_kv", 8);
        head_dim = (int)d->get_int("attention_key_length", 128);
        block_size = (int)d->get_int("block_size", 8);
        sliding_window = (int)d->get_int("sliding_window", 1024);
        rms_eps = (float)d->get_double("attention_layer_norm_rms_epsilon", 1e-6);
        rope_theta = (float)d->get_double("rope_freq_base", 1000000.0);
        embedding_scale = (float)d->get_double("embedding_scale", 50.59644317626953);
        mask_token_id = (int)d->get_int("mask_token_id", 4);
        if (const Json* ac = d->find("attention_causal")) causal = ac->as_bool();
        target_layers.clear();
        if (const Json* tl = d->find("target_layers"); tl && tl->is_array()) {
            for (const Json& v : tl->arr) target_layers.push_back((int)v.as_int());
        }
        if (target_layers.empty()) target_layers = {6, 12, 18, 24, 36};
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
        if (const Json* sp = d->find("sliding_window_pattern"); sp && sp->is_array()) {
            for (int i = 0; i < n_layers; ++i) {
                if ((size_t)i < sp->arr.size()) {
                    swa_pattern[i] = sp->arr[i].as_bool();
                    if (!swa_pattern[i])
                        throw std::runtime_error("draft sliding_window_pattern with false entry unsupported");
                }
            }
        }
        for (auto& e : entries) {
            if (weights.count(e.name))
                throw std::runtime_error("draft duplicate tensor name: " + e.name);
            uint64_t numel = 1;
            for (auto dd : e.dims) numel *= dd;
            VkBuf b;
            if (e.dtype == (uint32_t)DType::Q8_0) {
                if (numel % Q8_BLOCK != 0) throw std::runtime_error("draft q8 numel");
                uint64_t nblocks = numel / Q8_BLOCK;
                if (e.nbytes != nblocks * 34ull)
                    throw std::runtime_error("draft q8 nbytes mismatch for " + e.name);
                uint64_t dbytes = nblocks * 36ull;
                b = ctx->create_buffer(dbytes, true);
                const uint64_t blocks_per_chunk = 1u << 20;
                std::vector<uint8_t> raw; std::vector<uint32_t> out;
                uint64_t b0 = 0;
                while (b0 < nblocks) {
                    uint64_t nb = std::min<uint64_t>(blocks_per_chunk, nblocks - b0);
                    raw.resize((size_t)(nb * 34));
                    pread(raw.data(), raw.size(), e.offset + b0 * 34);
                    out.resize((size_t)(nb * 9));
                    for (uint64_t i = 0; i < nb; ++i) {
                        const uint8_t* s = raw.data() + i * 34;
                        uint32_t* o = out.data() + i * 9;
                        o[0] = (uint32_t)(s[0] | (s[1] << 8));
                        for (int w = 0; w < 8; ++w) {
                            uint32_t word = 0;
                            for (int k = 0; k < 4; ++k) word |= (uint32_t)s[2 + w * 4 + k] << (8 * k);
                            o[1 + w] = word;
                        }
                    }
                    std::memcpy((char*)b.mapped + b0 * 36, out.data(), out.size() * 4);
                    b0 += nb;
                }
                b.ir_dtype = (uint32_t)DType::Q8_0;
            } else if (e.dtype == (uint32_t)DType::F32) {
                uint64_t dbytes = numel * 4;
                if (dbytes != e.nbytes) throw std::runtime_error("draft f32 size");
                b = ctx->create_buffer(dbytes, true);
                pread(b.mapped, dbytes, e.offset);
                b.ir_dtype = (uint32_t)DType::F32;
            } else {
                throw std::runtime_error("draft unsupported dtype " + std::to_string(e.dtype) + " for " + e.name);
            }
            weights.emplace(e.name, b);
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
        std::fprintf(stderr, "draft loaded: %zu tensors, layers=%d H=%d FF=%d heads=%d/%d hd=%d block=%d swa=%d causal=%d taps=[",
                     weights.size(), n_layers, hidden, ff, n_heads, n_kv, head_dim, block_size, sliding_window, (int)causal);
        for (size_t i = 0; i < target_layers.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", target_layers[i]);
        std::fprintf(stderr, "]\n");
    } catch (...) {
        destroy();
        throw;
    }
}

} // namespace iris
