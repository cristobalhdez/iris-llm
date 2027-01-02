// iris-quantize: streaming converter from original HF safetensors (BF16) to IRIS v1 8-bit file.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/stat.h>
#include "json.hpp"
#include "iris_format.hpp"

using namespace iris;

namespace {

// Opt-in: quantize per_layer_model_projection.weight ([10752,2560] BF16 -> F32 in IRIS)
// as Q4_AFFINE_G128 (110.1 MB -> 14.6 MB). Default OFF: exact legacy ledger.
bool g_quant_ple_proj = false;
// Opt-in (IRIS v2): FWHT-rotate mlp.gate_proj / mlp.up_proj per 128-block along the
// input dim (exact block-128 Walsh-Hadamard at FWHT_SCALE_W = H/8; the runtime
// fwht_quantize_q4_act rotates activations by H/16, and W*(H/8)*(H/16) = W exactly) and quantize them as Q3_AFFINE_G128 (3.25 bpw).
// All other tensors keep the q4mix-s2 recipe byte-for-byte. Default OFF.
bool g_fwht_q3_mlp = false;

std::string dirname_of(const std::string& p) {
    auto pos = p.find_last_of('/');
    return pos == std::string::npos ? std::string(".") : p.substr(0, pos);
}
bool starts_with(const std::string& s, const std::string& pre) {
    return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}
bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
bool is_fwht_q3_tensor(const std::string& name) {
    return g_fwht_q3_mlp &&
           (ends_with(name, ".mlp.gate_proj.weight") || ends_with(name, ".mlp.up_proj.weight"));
}

struct StEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0, end = 0; // relative to data base
};

struct StFile {
    int fd = -1;
    uint64_t data_base = 0;
    std::unordered_map<std::string, StEntry> entries;
    StFile() = default;
    StFile(const StFile&) = delete;
    StFile& operator=(const StFile&) = delete;
    StFile(StFile&& o) noexcept : fd(o.fd), data_base(o.data_base), entries(std::move(o.entries)) { o.fd = -1; }
    StFile& operator=(StFile&& o) noexcept {
        if (this != &o) {
            if (fd >= 0) ::close(fd);
            fd = o.fd; o.fd = -1;
            data_base = o.data_base;
            entries = std::move(o.entries);
        }
        return *this;
    }
    ~StFile() { if (fd >= 0) ::close(fd); }
};

void pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    char* p = (char*)buf;
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "pread failed: off=%llu n=%zu r=%zd errno=%d",
                          (unsigned long long)off, n, r, errno);
            throw std::runtime_error(msg);
        }
        p += r; off += (uint64_t)r; n -= (size_t)r;
    }
}

StFile open_safetensors(const std::string& path) {
    StFile sf;
    sf.fd = ::open(path.c_str(), O_RDONLY);
    if (sf.fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st{};
    if (::fstat(sf.fd, &st) != 0 || st.st_size < 8) throw std::runtime_error("bad safetensors file size: " + path);
    const uint64_t file_size = (uint64_t)st.st_size;
    uint64_t hlen = 0;
    pread_exact(sf.fd, &hlen, 8, 0);
    if (hlen > (256ull << 20) || 8ull + hlen > file_size)
        throw std::runtime_error("bad safetensors header length: " + path);
    std::string hdr;
    hdr.resize((size_t)hlen);
    pread_exact(sf.fd, hdr.data(), (size_t)hlen, 8);
    sf.data_base = 8 + hlen;
    Json j = parse_json(hdr);
    if (!j.is_object()) throw std::runtime_error("bad safetensors header");
    for (auto& kv : j.obj) {
        if (kv.first == "__metadata__") continue;
        StEntry e;
        e.dtype = kv.second.at("dtype").as_string();
        uint64_t numel = 1;
        for (auto& d : kv.second.at("shape").arr) {
            int64_t dv = d.as_int();
            if (dv < 0) throw std::runtime_error("negative tensor dim: " + kv.first);
            uint64_t ud = (uint64_t)dv;
            if (ud != 0 && numel > std::numeric_limits<uint64_t>::max() / ud)
                throw std::runtime_error("tensor numel overflow: " + kv.first);
            numel *= ud;
            e.shape.push_back(ud);
        }
        auto& offs = kv.second.at("data_offsets").arr;
        if (offs.size() != 2) throw std::runtime_error("bad data_offsets for " + kv.first);
        int64_t b = offs[0].as_int();
        int64_t en = offs[1].as_int();
        if (b < 0 || en < b || (uint64_t)en > file_size - sf.data_base)
            throw std::runtime_error("data_offsets out of bounds for " + kv.first);
        uint64_t itemsize = 0;
        if (e.dtype == "F32" || e.dtype == "I32" || e.dtype == "U32") itemsize = 4;
        else if (e.dtype == "F16" || e.dtype == "BF16" || e.dtype == "I16" || e.dtype == "U16") itemsize = 2;
        else if (e.dtype == "F64" || e.dtype == "I64") itemsize = 8;
        else if (e.dtype == "I8" || e.dtype == "U8" || e.dtype == "BOOL") itemsize = 1;
        if (itemsize > 0) {
            if (numel > std::numeric_limits<uint64_t>::max() / itemsize ||
                (uint64_t)(en - b) != numel * itemsize)
                throw std::runtime_error("data_offsets size mismatch for " + kv.first);
        }
        e.begin = (uint64_t)b;
        e.end = (uint64_t)en;
        sf.entries.emplace(kv.first, std::move(e));
    }
    return sf;
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

bool is_kv_shared_ignored(const std::string& name, int first_shared) {
    // model.language_model.layers.N.self_attn.{k_proj,v_proj,k_norm}.weight for N >= first_shared are unused
    const std::string pfx = "model.language_model.layers.";
    if (name.rfind(pfx, 0) != 0) return false;
    size_t q = pfx.size();
    size_t dot = name.find('.', q);
    if (dot == std::string::npos) return false;
    std::string lstr = name.substr(q, dot - q);
    if (lstr.empty()) return false;
    for (unsigned char c : lstr) if (c < '0' || c > '9') return false;
    char* lend = nullptr;
    errno = 0;
    long long layer = std::strtoll(lstr.c_str(), &lend, 10);
    if (errno != 0 || lend != lstr.c_str() + lstr.size() || layer < 0 || layer > INT32_MAX) return false;
    if ((int)layer < first_shared) return false;
    return ends_with(name, ".self_attn.k_proj.weight") ||
           ends_with(name, ".self_attn.v_proj.weight") ||
           ends_with(name, ".self_attn.k_norm.weight");
}

inline bool tensor_is_quantized(const std::string& name, const std::vector<uint64_t>& shape, uint64_t numel) {
    if (shape.size() < 2 || numel % Q8_BLOCK != 0 || numel < 4096) return false;
    uint64_t row = numel / shape[0];
    if (row % Q8_BLOCK != 0) return false;
    // Match the Q8_0 gate reference: per_layer_model_proj is BF16 (exact F32 here).
    if (name == "model.language_model.per_layer_model_projection.weight")
        return g_quant_ple_proj; // opt-in only (--quant-ple-proj / IRIS_QUANT_PLE_PROJ=1)
    return true;
}

int repack_draft_q4(const std::string& in_path, const std::string& out_path, const std::string& mode) {
    if (mode != "mlp" && mode != "all") {
        std::fprintf(stderr, "error: --draft-q4-mode must be 'mlp' or 'all' (got '%s')\n", mode.c_str());
        return 2;
    }
    if (!q4_format_selftest_quiet()) {
        std::fprintf(stderr, "q4_format_selftest FAILED\n");
        return 5;
    }
    auto t0 = std::chrono::steady_clock::now();
    struct FdWrap { int fd = -1; ~FdWrap() { if (fd >= 0) ::close(fd); } } in_g;
    in_g.fd = ::open(in_path.c_str(), O_RDONLY);
    if (in_g.fd < 0) throw std::runtime_error("cannot open draft input: " + in_path);
    struct stat st{};
    if (::fstat(in_g.fd, &st) != 0 || st.st_size < 20)
        throw std::runtime_error("invalid draft IRIS file size: " + in_path);
    const uint64_t fsz = (uint64_t)st.st_size;
    char magic[4];
    pread_exact(in_g.fd, magic, 4, 0);
    if (std::memcmp(magic, IRIS_MAGIC, 4) != 0) throw std::runtime_error("bad IRIS magic in " + in_path);
    uint32_t ver = 0, ntensors = 0;
    uint64_t cfg_len = 0;
    pread_exact(in_g.fd, &ver, 4, 4);
    pread_exact(in_g.fd, &ntensors, 4, 8);
    pread_exact(in_g.fd, &cfg_len, 8, 12);
    if ((ver != 1 && ver != 2) || cfg_len > (64ull << 20) || 20ull + cfg_len > fsz || ntensors > (1u << 20))
        throw std::runtime_error("invalid IRIS header in " + in_path);
    std::string cfg_json((size_t)cfg_len, '\0');
    uint64_t pos = 20;
    pread_exact(in_g.fd, cfg_json.data(), (size_t)cfg_len, pos);
    pos += cfg_len;
    struct InEntry {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t in_dtype = 0;
        uint64_t in_off = 0, in_nbytes = 0;
        uint32_t out_dtype = 0;
        uint64_t out_off = 0, out_nbytes = 0;
        bool convert_q4 = false;
    };
    auto need = [&](uint64_t n) { if (n > fsz - pos) throw std::runtime_error("truncated draft header"); };
    std::vector<InEntry> ents;
    ents.reserve(ntensors);
    uint32_t q4_cnt = 0;
    for (uint32_t i = 0; i < ntensors; ++i) {
        InEntry e;
        need(4);
        uint32_t nl = 0; pread_exact(in_g.fd, &nl, 4, pos); pos += 4;
        if (nl > 4096u) throw std::runtime_error("draft tensor name too long");
        need(nl);
        e.name.resize(nl); pread_exact(in_g.fd, e.name.data(), nl, pos); pos += nl;
        need(4);
        uint32_t nd = 0; pread_exact(in_g.fd, &nd, 4, pos); pos += 4;
        if (nd > 8u) throw std::runtime_error("draft tensor ndim > 8");
        need((uint64_t)nd * 8ull);
        e.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) { pread_exact(in_g.fd, &e.dims[d], 8, pos); pos += 8; }
        need(20);
        pread_exact(in_g.fd, &e.in_dtype, 4, pos);
        pread_exact(in_g.fd, &e.in_off, 8, pos + 4);
        pread_exact(in_g.fd, &e.in_nbytes, 8, pos + 12);
        pos += 20;
        if (e.in_off > fsz || e.in_nbytes > fsz - e.in_off)
            throw std::runtime_error("draft tensor bounds out of range: " + e.name);
        bool want_q4 = false;
        if (e.in_dtype == (uint32_t)DType::Q8_0 && e.dims.size() == 2) {
            if (mode == "mlp") {
                want_q4 = ends_with(e.name, ".ffn_gate.weight") ||
                          ends_with(e.name, ".ffn_up.weight") ||
                          ends_with(e.name, ".ffn_down.weight");
            } else {
                want_q4 = true;
            }
        }
        if (want_q4) {
            if (e.dims[0] == 0 || e.dims[1] == 0 || (e.dims[1] % Q4_GROUP) != 0)
                throw std::runtime_error("draft Q4 tensor dim not multiple of 128: " + e.name);
            if (e.dims[1] > 10240) {
                std::fprintf(stderr, "WARN: draft Q4 tensor '%s' has IN=%llu > 10240 (requires WMMA Q4 at runtime)\n",
                             e.name.c_str(), (unsigned long long)e.dims[1]);
            }
            uint64_t rows = e.dims[0], cols = e.dims[1];
            auto mul_ok = [](uint64_t a, uint64_t b, const char* what) -> uint64_t {
                if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
                    throw std::runtime_error(std::string("draft integer overflow: ") + what);
                return a * b;
            };
            uint64_t expect_q8 = mul_ok(mul_ok(rows, cols / Q8_BLOCK, "q8 blocks"), sizeof(BlockQ8_0), "q8 bytes");
            if (e.in_nbytes != expect_q8)
                throw std::runtime_error("draft Q8 nbytes mismatch: " + e.name);
            e.convert_q4 = true;
            e.out_dtype = (uint32_t)DType::Q4_AFFINE_G128;
            e.out_nbytes = mul_ok(mul_ok(rows, cols / Q4_GROUP, "q4 groups"), sizeof(BlockQ4AffineG128), "q4 bytes");
            ++q4_cnt;
        } else {
            e.out_dtype = e.in_dtype;
            e.out_nbytes = e.in_nbytes;
        }
        ents.push_back(std::move(e));
    }
    auto build_hdr = [&](uint64_t dstart) {
        std::vector<uint8_t> h;
        auto put = [&](const void* p, size_t n) {
            size_t o = h.size(); h.resize(o + n); std::memcpy(h.data() + o, p, n);
        };
        put(IRIS_MAGIC, 4);
        uint32_t v = ver, nt = (uint32_t)ents.size();
        uint64_t cl = cfg_json.size();
        put(&v, 4); put(&nt, 4); put(&cl, 8);
        put(cfg_json.data(), cfg_json.size());
        uint64_t cur = dstart;
        for (auto& e : ents) {
            uint32_t nl = (uint32_t)e.name.size();
            uint32_t nd = (uint32_t)e.dims.size();
            put(&nl, 4); put(e.name.data(), nl);
            put(&nd, 4);
            for (uint64_t d : e.dims) put(&d, 8);
            e.out_off = cur;
            put(&e.out_dtype, 4); put(&e.out_off, 8); put(&e.out_nbytes, 8);
            cur += e.out_nbytes;
        }
        while ((h.size() & 63u) != 0u) h.push_back(0);
        return h;
    };
    auto probe = build_hdr(0);
    auto hdr = build_hdr(probe.size());
    if (hdr.size() != probe.size()) throw std::runtime_error("draft header size instability");

    std::string tmp_out = out_path + ".tmp." + std::to_string((long)::getpid());
    struct OutGuard {
        int fd = -1; std::string path; bool committed = false;
        ~OutGuard() { if (fd >= 0) ::close(fd); if (!committed && !path.empty()) ::unlink(path.c_str()); }
    } out_g;
    out_g.path = tmp_out;
    out_g.fd = ::open(tmp_out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_g.fd < 0) throw std::runtime_error("cannot create " + tmp_out);
    auto write_exact = [&](const void* p, size_t n, uint64_t off) {
        const char* c = (const char*)p;
        while (n > 0) {
            ssize_t w = ::pwrite(out_g.fd, c, n, (off_t)off);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) throw std::runtime_error("pwrite failed on draft output");
            c += w; off += (uint64_t)w; n -= (size_t)w;
        }
    };
    write_exact(hdr.data(), hdr.size(), 0);
    uint64_t total_out = hdr.size();
    for (const auto& e : ents) {
        if (e.convert_q4) {
            uint64_t rows = e.dims[0], cols = e.dims[1];
            uint64_t q8_row_bytes = (cols / Q8_BLOCK) * sizeof(BlockQ8_0);
            uint64_t q4_row_bytes = (cols / Q4_GROUP) * sizeof(BlockQ4AffineG128);
            std::vector<BlockQ8_0> q8_row((size_t)(cols / Q8_BLOCK));
            std::vector<float> frow((size_t)cols);
            std::vector<BlockQ4AffineG128> q4_row;
            q4_row.reserve((size_t)(cols / Q4_GROUP));
            for (uint64_t r = 0; r < rows; ++r) {
                pread_exact(in_g.fd, q8_row.data(), (size_t)q8_row_bytes, e.in_off + r * q8_row_bytes);
                dequantize_q8_0_row(q8_row.data(), (size_t)(cols / Q8_BLOCK), frow.data());
                q4_row.clear();
                quantize_q4_affine_g128_row(frow.data(), (size_t)cols, q4_row);
                write_exact(q4_row.data(), (size_t)q4_row_bytes, e.out_off + r * q4_row_bytes);
            }
        } else {
            std::vector<uint8_t> buf((size_t)e.in_nbytes);
            pread_exact(in_g.fd, buf.data(), buf.size(), e.in_off);
            write_exact(buf.data(), buf.size(), e.out_off);
        }
        total_out += e.out_nbytes;
    }
    if (::fsync(out_g.fd) != 0) throw std::runtime_error("fsync draft output failed");
    int cfd = out_g.fd; out_g.fd = -1;
    if (::close(cfd) != 0) throw std::runtime_error("close draft output failed");
    if (::rename(tmp_out.c_str(), out_path.c_str()) != 0)
        throw std::runtime_error("rename draft output failed");
    out_g.committed = true;
    {
        std::string pdir = dirname_of(out_path);
        if (pdir.empty()) pdir = ".";
        int dfd = ::open(pdir.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "iris-quantize: repacked draft (%s, q4_tensors=%u/%zu) %.2f MB -> %.2f MB in %.2fs -> %s\n",
                 mode.c_str(), q4_cnt, ents.size(), (double)fsz / 1e6, (double)total_out / 1e6, secs, out_path.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) try {
    std::string index_path, config_path, out_path, keep_q8_spec, preset, repack_draft_in;
    std::string draft_q4_mode = "mlp";
    bool keep_q8_seen = false, preset_seen = false;
    int bits = 8;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--index" && i + 1 < argc) index_path = argv[++i];
        else if (a == "--config" && i + 1 < argc) config_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--repack-draft-q4" && i + 1 < argc) repack_draft_in = argv[++i];
        else if (a == "--draft-q4-mode" && i + 1 < argc) draft_q4_mode = argv[++i];
        else if (a == "--bits" && i + 1 < argc) {
            std::string bs = argv[++i];
            char* bend = nullptr;
            errno = 0;
            long bv = std::strtol(bs.c_str(), &bend, 10);
            if (errno != 0 || bend == bs.c_str() || *bend != '\0' || (bv != 4 && bv != 8)) {
                std::fprintf(stderr, "unsupported --bits '%s' (use 4 or 8)\n", bs.c_str());
                return 2;
            }
            bits = (int)bv;
        }
        else if (a == "--keep-q8" && i + 1 < argc) { keep_q8_spec = argv[++i]; keep_q8_seen = true; }
        else if (a == "--preset" && i + 1 < argc) { preset = argv[++i]; preset_seen = true; }
        else if (a == "--quant-ple-proj") g_quant_ple_proj = true;
        else if (a == "--fwht-q3-mlp") g_fwht_q3_mlp = true;
        else { std::fprintf(stderr, "usage: iris-quantize --index model.safetensors.index.json --config config.json --out model.iris [--bits 4|8] [--keep-q8 substr1,substr2 | --bits 4 --preset q4mix|q4mix-s1|q4mix-s2|q4mix-s3] [--quant-ple-proj] [--fwht-q3-mlp]\n       iris-quantize --repack-draft-q4 dflash-q8.iris --out dflash-q4mlp.iris [--draft-q4-mode mlp|all]\n"); return 2; }
    }
    if (!repack_draft_in.empty()) {
        if (out_path.empty()) { std::fprintf(stderr, "error: --repack-draft-q4 requires --out\n"); return 2; }
        return repack_draft_q4(repack_draft_in, out_path, draft_q4_mode);
    }
    if (bits != 4 && bits != 8) { std::fprintf(stderr, "unsupported --bits %d (use 4 or 8)\n", bits); return 2; }
    if (const char* ev = std::getenv("IRIS_QUANT_FWHT_Q3")) {
        if (std::string(ev) == "1") g_fwht_q3_mlp = true;
    }
    if (g_fwht_q3_mlp && bits != 4) {
        std::fprintf(stderr, "error: --fwht-q3-mlp / IRIS_QUANT_FWHT_Q3=1 requires --bits 4\n");
        return 2;
    }
    if (const char* ev = std::getenv("IRIS_QUANT_PLE_PROJ")) {
        if (std::string(ev) == "1") g_quant_ple_proj = true;
    }
    if (g_quant_ple_proj && bits != 4) {
        std::fprintf(stderr, "error: --quant-ple-proj / IRIS_QUANT_PLE_PROJ=1 requires --bits 4 (runtime accepts F32 or Q4_AFFINE_G128)\n");
        return 2;
    }
    if (preset_seen) {
        if (keep_q8_seen) {
            std::fprintf(stderr, "error: --preset and --keep-q8 are mutually exclusive\n");
            return 2;
        }
        if (preset == "q4mix" || preset == "q4mix-s1") {
            keep_q8_spec = "embed_tokens_per_layer.weight,.per_layer_projection.weight,.self_attn.q_proj.weight,.self_attn.k_proj.weight,.self_attn.v_proj.weight";
        } else if (preset == "q4mix-s2") {
            keep_q8_spec = "embed_tokens_per_layer.weight,.per_layer_projection.weight,.self_attn.q_proj.weight,.self_attn.k_proj.weight,.self_attn.v_proj.weight,.self_attn.o_proj.weight";
        } else if (preset == "q4mix-s3") {
            keep_q8_spec = "embed_tokens_per_layer.weight,.per_layer_projection.weight,.self_attn.q_proj.weight,.self_attn.k_proj.weight,.self_attn.v_proj.weight,.self_attn.o_proj.weight,.mlp.down_proj.weight";
        } else {
            std::fprintf(stderr, "error: unknown --preset '%s' (expected q4mix, q4mix-s1, q4mix-s2, q4mix-s3)\n", preset.c_str());
            return 2;
        }
        if (bits != 4) {
            std::fprintf(stderr, "error: --preset %s requires --bits 4\n", preset.c_str());
            return 2;
        }
        if (g_quant_ple_proj) {
            std::fprintf(stderr, "error: --preset %s conflicts with --quant-ple-proj / IRIS_QUANT_PLE_PROJ=1 (per_layer_model_projection must stay F32)\n", preset.c_str());
            return 2;
        }
        std::fprintf(stderr, "iris-quantize: preset '%s' -> keep_q8=%s\n", preset.c_str(), keep_q8_spec.c_str());
    }
    if (index_path.empty() || config_path.empty() || out_path.empty()) { std::fprintf(stderr, "missing args (--index, --config, --out are required)\n"); return 2; }
    if (bits == 4) {
        if (!q4_format_selftest_quiet()) { std::fprintf(stderr, "q4_format_selftest FAILED\n"); return 5; }
        std::fprintf(stderr, "q4_format_selftest: PASS\n");
    }
    if (g_fwht_q3_mlp) {
        if (!q3_format_selftest_quiet()) { std::fprintf(stderr, "q3_format_selftest FAILED\n"); return 5; }
        std::fprintf(stderr, "q3_format_selftest: PASS (Q3_AFFINE_G128 52 B/128-block pack/unpack + affine quantize)\n");
        if (!fwht_selftest_quiet()) { std::fprintf(stderr, "fwht_selftest FAILED\n"); return 5; }
        std::fprintf(stderr, "fwht_selftest: PASS (block-128 FWHT: butterfly^2 = 128*I exact on dyadic; R_w(H/8) o R_a(H/16) cancels exactly)\n");
    }
    if (g_fwht_q3_mlp)
        std::fprintf(stderr, "iris-quantize: opt-in FWHT-Q3 MLP active (--fwht-q3-mlp/IRIS_QUANT_FWHT_Q3=1): mlp.gate_proj + mlp.up_proj -> FWHT-128 rotated Q3_AFFINE_G128 (3.25 bpw)\n");
    if (g_quant_ple_proj)
        std::fprintf(stderr, "iris-quantize: opt-in PLE proj quantize active (--quant-ple-proj/IRIS_QUANT_PLE_PROJ=1): per_layer_model_projection -> Q4_AFFINE_G128\n");
    else
        std::fprintf(stderr, "iris-quantize: per_layer_model_projection stays F32 (default OFF; enable with --quant-ple-proj or IRIS_QUANT_PLE_PROJ=1)\n");

    const std::string base_dir = dirname_of(index_path);
    Json index = parse_json_file(index_path);
    const Json* weight_map = index.find("weight_map");
    if (!weight_map || !weight_map->is_object()) { std::fprintf(stderr, "bad index\n"); return 2; }

    std::string config_json = read_text_file(config_path);
    int first_shared_layer = 24;
    {
        Json cj = parse_json(config_json);
        if (!cj.is_object()) throw std::runtime_error("config JSON root must be an object");
        const Json* tc = cj.find("text_config");
        const Json& c = (tc && tc->is_object()) ? *tc : cj;
        int64_t nl = c.get_int("num_hidden_layers", 0);
        int64_t nsh = c.get_int("num_kv_shared_layers", 0);
        if (nl < 0 || nsh < 0 || (nl > 0 && nsh >= nl) || nl > INT32_MAX)
            throw std::runtime_error("invalid num_hidden_layers / num_kv_shared_layers in config");
        if (nl > 0) first_shared_layer = (int)(nl - nsh);
    }

    // Open each referenced safetensors file once.
    std::unordered_map<std::string, StFile> files;
    struct Sel { std::string name; std::string file; const StEntry* e; };
    std::vector<Sel> selected;
    for (auto& kv : weight_map->obj) {
        const std::string& name = kv.first;
        if (!starts_with(name, "model.language_model.")) continue;
        if (is_kv_shared_ignored(name, first_shared_layer)) continue;
        std::string fname = kv.second.as_string();
        auto it = files.find(fname);
        if (it == files.end()) {
            it = files.emplace(fname, open_safetensors(base_dir + "/" + fname)).first;
        }
        auto eit = it->second.entries.find(name);
        if (eit == it->second.entries.end()) { std::fprintf(stderr, "missing tensor %s in %s\n", name.c_str(), fname.c_str()); return 3; }
        if (eit->second.dtype != "BF16" && eit->second.dtype != "F32" && eit->second.dtype != "F16") {
            throw std::runtime_error("unsupported source dtype " + eit->second.dtype + " for tensor " + name);
        }
        selected.push_back({name, fname, &eit->second});
    }
    std::sort(selected.begin(), selected.end(), [](const Sel& a, const Sel& b) { return a.name < b.name; });

    // Assign offsets & build header. data_start is computed from serialized header; we must know
    // header size before assigning offsets. Header size depends only on names/dims/dtype/count, so
    // two-pass: compute sizes with offsets=0, get data_start, then set offsets.
    IrisHeader hdr;
    hdr.config_json = config_json;
    hdr.tensors.resize(selected.size());
    hdr.n_tensors = (uint32_t)selected.size();
    for (size_t i = 0; i < selected.size(); ++i) {
        auto& s = selected[i];
        const StEntry& e = *s.e;
        auto& t = hdr.tensors[i];
        t.name = s.name;
        t.dims = e.shape;
        if (e.shape.empty() || e.shape[0] == 0)
            throw std::runtime_error("tensor has empty/zero leading dim: " + s.name);
        uint64_t numel = t.numel();
        bool quant = tensor_is_quantized(s.name, e.shape, numel);
        DType dt = DType::F32;
        if (quant) {
            dt = DType::Q8_0;
            if (bits == 4) {
                uint64_t row = numel / e.shape[0];
                bool keep8 = false;
                if (keep_q8_spec.empty()) {
                    // Default ledger: L22/L23 k_proj/v_proj Q8; PLE embed Q8 (tied embed_tokens/lm_head Q4 G128).
                    int l0 = first_shared_layer - 2;
                    int l1 = first_shared_layer - 1;
                    std::string p0 = "layers." + std::to_string(l0) + ".self_attn.k_proj.weight";
                    std::string p1 = "layers." + std::to_string(l0) + ".self_attn.v_proj.weight";
                    std::string p2 = "layers." + std::to_string(l1) + ".self_attn.k_proj.weight";
                    std::string p3 = "layers." + std::to_string(l1) + ".self_attn.v_proj.weight";
                    if (s.name.find(p0) != std::string::npos ||
                        s.name.find(p1) != std::string::npos ||
                        s.name.find(p2) != std::string::npos ||
                        s.name.find(p3) != std::string::npos ||
                        s.name.find("embed_tokens_per_layer.weight") != std::string::npos) keep8 = true;
                } else {
                    std::string spec = keep_q8_spec;
                    size_t p0 = 0;
                    while (p0 <= spec.size()) {
                        size_t p1 = spec.find(',', p0);
                        std::string tok = spec.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0);
                        if (!tok.empty() && s.name.find(tok) != std::string::npos) keep8 = true;
                        if (p1 == std::string::npos) break;
                        p0 = p1 + 1;
                    }
                }
                // Runtime PLE embed gather always requires Q8_0; PLE model_proj opt-in always requires Q4_AFFINE_G128.
                if (s.name.find("embed_tokens_per_layer.weight") != std::string::npos) keep8 = true;
                if (g_quant_ple_proj && s.name == "model.language_model.per_layer_model_projection.weight") keep8 = false;
                if (!keep8) {
                    if (row % Q4_GROUP == 0 && numel % Q4_GROUP == 0) dt = DType::Q4_AFFINE_G128;
                    else keep8 = true;
                }
            }
        }
        if (is_fwht_q3_tensor(s.name)) {
            if (dt != DType::Q4_AFFINE_G128) {
                std::fprintf(stderr, "warning: FWHT-Q3 skipped for %s (selected dtype=%d; keep-q8 or non-128 row conflict)\n",
                             s.name.c_str(), (int)dt);
            } else {
                uint64_t rowlen = numel / e.shape[0];
                if (rowlen % Q3_GROUP != 0)
                    throw std::runtime_error("FWHT-Q3 tensor row not multiple of 128: " + s.name);
                dt = DType::Q3_AFFINE_G128;
            }
        }
        t.dtype = dt;
        t.nbytes = dt == DType::Q4_AFFINE_G128 ? (numel / Q4_GROUP) * sizeof(BlockQ4AffineG128)
                 : dt == DType::Q3_AFFINE_G128 ? (numel / Q3_GROUP) * sizeof(BlockQ3AffineG128)
                 : dt == DType::Q8_0 ? (numel / Q8_BLOCK) * sizeof(BlockQ8_0)
                 : numel * sizeof(float);
        t.offset = 0;
    }
    if (g_fwht_q3_mlp) {
        // Enforce gate/up FWHT-Q3 pairing so custom --keep-q8 cannot emit mismatched pairs.
        std::unordered_map<std::string, DType> gate_dt, up_dt;
        for (const auto& t : hdr.tensors) {
            if (ends_with(t.name, ".mlp.gate_proj.weight"))
                gate_dt[t.name.substr(0, t.name.size() - 21)] = t.dtype;
            else if (ends_with(t.name, ".mlp.up_proj.weight"))
                up_dt[t.name.substr(0, t.name.size() - 19)] = t.dtype;
        }
        for (const auto& kv : gate_dt) {
            auto uit = up_dt.find(kv.first);
            if (uit != up_dt.end()) {
                bool g3 = (kv.second == DType::Q3_AFFINE_G128);
                bool u3 = (uit->second == DType::Q3_AFFINE_G128);
                if (g3 != u3)
                    throw std::runtime_error("FWHT-Q3 gate/up dtype mismatch for " + kv.first);
            }
        }
    }
    hdr.version = 1;
    for (const auto& t : hdr.tensors) {
        if (t.dtype == DType::Q3_AFFINE_G128) { hdr.version = 2; break; }
    }
    uint64_t data_start = 0;
    serialize_iris_header(hdr, data_start);
    uint64_t off = data_start;
    for (auto& t : hdr.tensors) {
        if (t.nbytes > (uint64_t)std::numeric_limits<int64_t>::max() - off)
            throw std::runtime_error("output file offset exceeds INT64_MAX");
        t.offset = off;
        off += t.nbytes;
    }
    uint64_t total_size = off;
    auto header_bytes = serialize_iris_header(hdr, data_start);

    {
        size_t nq4 = 0, nq8 = 0, nf = 0, nq3 = 0;
        uint64_t p4 = 0, p8 = 0, pf = 0, p3 = 0, qb = 0, qparams = 0;
        for (const auto& t : hdr.tensors) {
            uint64_t nel = t.numel();
            if (t.dtype == DType::Q4_AFFINE_G128) { ++nq4; p4 += nel; qb += t.nbytes; qparams += nel; }
            else if (t.dtype == DType::Q3_AFFINE_G128) { ++nq3; p3 += nel; qb += t.nbytes; qparams += nel; }
            else if (t.dtype == DType::Q8_0) { ++nq8; p8 += nel; qb += t.nbytes; qparams += nel; }
            else { ++nf; pf += nel; }
        }
        double bpw = qparams ? (double)qb * 8.0 / (double)qparams : 0.0;
        std::fprintf(stderr, "ledger: Q4=%zu (%llu params, 4.25 b/w) Q3=%zu (%llu params, 3.25 b/w) Q8=%zu (%llu params) F32=%zu (%llu params); quantized avg %.4f bits/weight (incl PLE/proj as applicable)\n",
                     nq4, (unsigned long long)p4, nq3, (unsigned long long)p3, nq8, (unsigned long long)p8, nf, (unsigned long long)pf, bpw);
    }
    std::fprintf(stderr, "iris-quantize: %zu tensors, header %llu bytes, file %llu bytes (%.2f GiB)\n",
                 hdr.tensors.size(), (unsigned long long)data_start,
                 (unsigned long long)total_size, (double)total_size / (1024.0*1024.0*1024.0));

    std::string tmp_tmpl = out_path + ".tmp.XXXXXX";
    struct OutGuard {
        int fd = -1;
        std::string path;
        bool created = false;
        bool committed = false;
        ~OutGuard() {
            if (fd >= 0) ::close(fd);
            if (created && !committed && !path.empty()) ::unlink(path.c_str());
        }
    } out_g{-1, "", false, false};
    out_g.fd = ::mkstemp(tmp_tmpl.data());
    if (out_g.fd < 0) { std::perror("mkstemp out"); return 4; }
    ::fchmod(out_g.fd, 0644);
    const std::string tmp_out = tmp_tmpl;
    out_g.path = tmp_out;
    out_g.created = true;
    int out_fd = out_g.fd;
    auto write_exact = [&](const void* data, size_t n, uint64_t pos) {
        const char* p = (const char*)data;
        while (n > 0) {
            ssize_t w = ::pwrite(out_fd, p, n, (off_t)pos);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                char msg[256];
                std::snprintf(msg, sizeof(msg), "pwrite failed: pos=%llu n=%zu errno=%d",
                              (unsigned long long)pos, n, errno);
                throw std::runtime_error(msg);
            }
            p += w; pos += (uint64_t)w; n -= (size_t)w;
        }
    };
    write_exact(header_bytes.data(), header_bytes.size(), 0);

    auto t_start = std::chrono::steady_clock::now();
    for (size_t idx = 0; idx < selected.size(); ++idx) {
        auto& s = selected[idx];
        const auto& t = hdr.tensors[idx];
        const StEntry& e = *s.e;
        StFile& sf = files[s.file];
        uint64_t numel = t.numel();
        uint64_t src_elem = (e.dtype == "BF16" || e.dtype == "F16") ? 2 : 4;
        uint64_t row_elems = numel / e.shape[0];
        uint64_t row_bytes = row_elems * src_elem;
        uint64_t total_src_bytes = numel * src_elem;
        (void)total_src_bytes;
        if (t.offset + t.nbytes > total_size) throw std::runtime_error("offset overflow");
        std::fprintf(stderr, "  [%zu/%zu] %s dims=%zu numel=%llu dtype=%s begin=%llu end=%llu -> %s\n",
                     idx + 1, selected.size(), s.name.c_str(), e.shape.size(),
                     (unsigned long long)numel, e.dtype.c_str(),
                     (unsigned long long)e.begin, (unsigned long long)e.end,
                     t.dtype == DType::Q4_AFFINE_G128 ? "Q4_AFFINE_G128"
                     : (t.dtype == DType::Q3_AFFINE_G128 ? "Q3_AFFINE_G128"
                     : (t.dtype == DType::Q8_0 ? "Q8_0" : "F32")));
        std::fflush(stderr);

        auto read_to_f32 = [&](uint64_t file_off, uint64_t count_elems, float* dst) {
            size_t rb = (size_t)(count_elems * src_elem);
            std::vector<uint8_t> raw(rb);
            pread_exact(sf.fd, raw.data(), rb, sf.data_base + e.begin + file_off);
            if (e.dtype == "BF16") {
                const uint16_t* p = (const uint16_t*)raw.data();
                for (uint64_t i = 0; i < count_elems; ++i) dst[i] = bf16_to_f32(p[i]);
            } else if (e.dtype == "F16") {
                const uint16_t* p = (const uint16_t*)raw.data();
                for (uint64_t i = 0; i < count_elems; ++i) dst[i] = fp16_to_f32(p[i]);
            } else {
                std::memcpy(dst, raw.data(), rb);
            }
        };

        if (t.dtype == DType::Q3_AFFINE_G128) {
            // IRIS_FWHT_Q3: FWHT-rotate each 128-block along the input dim, then
            // quantize the rotated block as Q3_AFFINE_G128. Rotation uses FWHT_SCALE_W
            // (H/8); the runtime fwht_quantize_q4_act rotates activations by FWHT_SCALE_A
            // (H/16), and W*(H/8)*(H/16) = W*(H^2/128) = W exactly, so y = W x to quantization error.
            const uint64_t chunk_bytes_target = 64ull << 20;
            uint64_t rows_per_chunk = std::max<uint64_t>(1, chunk_bytes_target / std::max<uint64_t>(1, row_bytes));
            std::vector<float> fbuf;
            std::vector<BlockQ3AffineG128> qbuf;
            uint64_t row = 0;
            while (row < e.shape[0]) {
                uint64_t nrows = std::min(rows_per_chunk, e.shape[0] - row);
                uint64_t nelem = nrows * row_elems;
                fbuf.resize(nelem);
                read_to_f32(row * row_bytes, nelem, fbuf.data());
                for (uint64_t i = 0; i + Q3_GROUP <= nelem; i += Q3_GROUP)
                    fwht_rotate128_f32(fbuf.data() + i, FWHT_SCALE_W); // weight-side scale (pairs with runtime FWHT_SCALE_A)
                qbuf.clear();
                qbuf.reserve(nelem / Q3_GROUP);
                quantize_q3_affine_g128_row(fbuf.data(), nelem, qbuf);
                write_exact(qbuf.data(), qbuf.size() * sizeof(BlockQ3AffineG128),
                            t.offset + row * (t.nbytes / e.shape[0]));
                row += nrows;
            }
        } else if (t.dtype == DType::Q4_AFFINE_G128) {
            const uint64_t chunk_bytes_target = 64ull << 20;
            uint64_t rows_per_chunk = std::max<uint64_t>(1, chunk_bytes_target / std::max<uint64_t>(1, row_bytes));
            std::vector<float> fbuf;
            std::vector<BlockQ4AffineG128> qbuf;
            uint64_t row = 0;
            while (row < e.shape[0]) {
                uint64_t nrows = std::min(rows_per_chunk, e.shape[0] - row);
                uint64_t nelem = nrows * row_elems;
                fbuf.resize(nelem);
                read_to_f32(row * row_bytes, nelem, fbuf.data());
                qbuf.clear();
                qbuf.reserve(nelem / Q4_GROUP);
                quantize_q4_affine_g128_row(fbuf.data(), nelem, qbuf);
                write_exact(qbuf.data(), qbuf.size() * sizeof(BlockQ4AffineG128),
                            t.offset + row * (t.nbytes / e.shape[0]));
                row += nrows;
            }
        } else if (t.dtype == DType::Q8_0) {
            const uint64_t chunk_bytes_target = 64ull << 20;
            uint64_t rows_per_chunk = std::max<uint64_t>(1, chunk_bytes_target / std::max<uint64_t>(1, row_bytes));
            std::vector<float> fbuf;
            std::vector<BlockQ8_0> qbuf;
            uint64_t row = 0;
            while (row < e.shape[0]) {
                uint64_t nrows = std::min(rows_per_chunk, e.shape[0] - row);
                uint64_t nelem = nrows * row_elems;
                fbuf.resize(nelem);
                read_to_f32(row * row_bytes, nelem, fbuf.data());
                qbuf.clear();
                qbuf.reserve(nelem / Q8_BLOCK);
                quantize_q8_0_row(fbuf.data(), nelem, qbuf);
                write_exact(qbuf.data(), qbuf.size() * sizeof(BlockQ8_0), t.offset + row * (t.nbytes / e.shape[0]));
                row += nrows;
            }
        } else {
            std::vector<float> fbuf(numel);
            read_to_f32(0, numel, fbuf.data());
            write_exact(fbuf.data(), numel * sizeof(float), t.offset);
        }
    }
    if (::fsync(out_g.fd) != 0) throw std::runtime_error("fsync output failed");
    int cfd = out_g.fd;
    out_g.fd = -1;
    if (::close(cfd) != 0) throw std::runtime_error("close output failed");
    if (::rename(tmp_out.c_str(), out_path.c_str()) != 0) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "rename failed: errno=%d", errno);
        throw std::runtime_error(msg);
    }
    out_g.committed = true;
    {
        std::string pdir = dirname_of(out_path);
        if (pdir.empty()) pdir = ".";
        int dfd = ::open(pdir.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) {
            ::fsync(dfd);
            ::close(dfd);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t_end - t_start).count();
    std::fprintf(stderr, "iris-quantize: done in %.1fs -> %s\n", secs, out_path.c_str());
    return 0;
}
catch (const std::exception& e) {
    std::fprintf(stderr, "iris-quantize error: %s\n", e.what());
    return 1;
}
