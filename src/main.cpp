#include "vk.hpp"
#include "model.hpp"
#include <sys/stat.h>
#include "itok.hpp"
#include "sampler.hpp"
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>
#include <fstream>

using namespace iris;

static bool env_on(const char* name) { const char* e = std::getenv(name); return e && e[0] != '\0' && e[0] != '0'; }
static long long parse_ll_strict(const std::string& s, const char* what, long long lo, long long hi) {
    if (s.empty() || std::isspace((unsigned char)s[0]))
        throw std::runtime_error(std::string("invalid integer for ") + what + ": '" + s + "'");
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size() || v < lo || v > hi)
        throw std::runtime_error(std::string("integer out of range for ") + what + ": '" + s + "'");
    return v;
}
static uint64_t parse_ull_strict(const std::string& s, const char* what) {
    if (s.empty() || std::isspace((unsigned char)s[0]) || s[0] == '-')
        throw std::runtime_error(std::string("invalid unsigned integer for ") + what + ": '" + s + "'");
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size())
        throw std::runtime_error(std::string("unsigned integer out of range for ") + what + ": '" + s + "'");
    return (uint64_t)v;
}
static double parse_double_strict(const std::string& s, const char* what) {
    if (s.empty() || std::isspace((unsigned char)s[0]))
        throw std::runtime_error(std::string("invalid number for ") + what + ": '" + s + "'");
    errno = 0;
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(v))
        throw std::runtime_error(std::string("number out of range or non-finite for ") + what + ": '" + s + "'");
    return v;
}
static int parse_env_int(const char* name, int defval, int lo = INT_MIN, int hi = INT_MAX) {
    const char* e = std::getenv(name);
    if (!e || e[0] == '\0') return defval;
    return (int)parse_ll_strict(e, name, lo, hi);
}
static double parse_env_double(const char* name, double defval) {
    const char* e = std::getenv(name);
    if (!e || e[0] == '\0') return defval;
    return parse_double_strict(e, name);
}
static void write_f32_strict(const std::string& p, const std::vector<float>& v) {
    struct FileGuard {
        FILE* f = nullptr;
        ~FileGuard() { if (f) std::fclose(f); }
    } g{std::fopen(p.c_str(), "wb")};
    if (!g.f) throw std::runtime_error("cannot open output file '" + p + "'");
    if (!v.empty() && std::fwrite(v.data(), sizeof(float), v.size(), g.f) != v.size())
        throw std::runtime_error("short write to output file '" + p + "'");
    if (std::ferror(g.f))
        throw std::runtime_error("write error on output file '" + p + "'");
    FILE* f = g.f;
    g.f = nullptr;
    if (std::fclose(f) != 0)
        throw std::runtime_error("close error on output file '" + p + "'");
}
static std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ')) ++i;
        if (i >= s.size()) break;
        size_t j = i;
        while (j < s.size() && s[j] != ',' && s[j] != ' ') ++j;
        out.push_back((int)parse_ll_strict(s.substr(i, j - i), "--tokens", INT_MIN, INT_MAX));
        i = j;
    }
    return out;
}

// IRIS_DFLASH_CLAMP_BLOCK: shrink the 5-layer draft block token count T from
// block_size down to the rows actually consumed: anchor row 0 (id_last) + nmax mask
// rows (rows 1..nmax drive the draft lm_head). Optional IRIS_DFLASH_BLOCK_T=N
// overrides the requested T, clamped to [1, block_size]. The caller must also clamp
// the draft lm_head row count to T-1 so no stale rows from a previous cycle are read.
static int dflash_block_T(int block_size, int nmax_rows) {
    int want = nmax_rows + 1;
    if (const char* e = std::getenv("IRIS_DFLASH_BLOCK_T")) {
        if (e[0] != '\0') {
            int bt = parse_env_int("IRIS_DFLASH_BLOCK_T", 0, 0, INT_MAX);
            if (bt > 0) want = bt;
        }
    }
    if (want < 1) want = 1;
    if (want > block_size) want = block_size;
    return want;
}

// IRIS_DFLASH_ADAPTIVE_WIDTH=1 (default OFF): causal adaptive DFlash draft width.
// Starts each generation at fixed nmax; after 3 consecutive low-acceptance cycles
// (acc <= 1) it shrinks the drafted token count to IRIS_DFLASH_ADAPT_MIN (default
// 2, clamped to [1, nmax]); on a cycle accepting >= 2 drafts it resets the low
// streak and grows back greedily (max(cur, acc+1), or nmax when acc >= nmax_use).
// Greedy target verification keeps generated token IDs identical to fixed nmax.
// Shrinking the 5-layer draft block T with the width was measured token-identical
// (0/640 diffs) but not faster, so block_T shrinkage stays gated behind
// IRIS_DFLASH_CLAMP_BLOCK=1 (in which case it tracks the adaptive nmax_use).
struct DflashAdaptState {
    bool on = false;
    int nmax_low = 2;
    int low_streak = 0;
    int cur_nmax = 0;
};
static DflashAdaptState dflash_adapt_init(int nmax) {
    DflashAdaptState s;
    s.on = env_on("IRIS_DFLASH_ADAPTIVE_WIDTH");
    s.cur_nmax = nmax;
    s.nmax_low = parse_env_int("IRIS_DFLASH_ADAPT_MIN", 2, INT_MIN, INT_MAX);
    if (s.nmax_low < 1) s.nmax_low = 1;
    if (s.nmax_low > nmax) s.nmax_low = nmax;
    if (s.on)
        std::fprintf(stderr, "DFLASH_ADAPTIVE_WIDTH=1 nmax=%d nmax_low=%d\n", nmax, s.nmax_low);
    return s;
}
static void dflash_adapt_step(DflashAdaptState& s, int acc, int nmax, int nmax_use) {
    if (!s.on) return;
    if (acc <= 1) {
        ++s.low_streak;
        if (s.low_streak >= 3) s.cur_nmax = std::min(nmax, s.nmax_low);
    } else {
        s.low_streak = 0;
        if (acc >= nmax_use) s.cur_nmax = nmax;
        else s.cur_nmax = std::min(nmax, std::max(s.cur_nmax, acc + 1));
    }
}
// Per-cycle draft width + 5-layer draft block token count. With adaptive width
// OFF this reproduces the static nmax / IRIS_DFLASH_CLAMP_BLOCK behavior exactly.
static void dflash_cycle_dims(const DflashAdaptState& s, int block_size, int nmax, bool clamp_block,
                              int& nmax_use, int& block_T) {
    nmax_use = s.on ? s.cur_nmax : nmax;
    block_T = clamp_block ? dflash_block_T(block_size, nmax_use) : block_size;
    if (nmax_use > block_T - 1) nmax_use = block_T - 1;
}

int main(int argc, char** argv) {
    std::string model_path, shader_dir = IRIS_SHADER_DIR;
    std::vector<int> tokens;
    int pos0 = 0;
    int gen_n = 0;
    std::string logits_out, dump_dir;
    int dump_layer = 0;
    bool have_tokens = false;
    bool prefix_reuse = false; // --prefix-reuse (default off: existing behavior)

    // text / chat mode
    std::string tokenizer_path, chat_user, prompt_file, warm_prompt_file, raw_prompt;
    bool think = true;
    bool raw_mode = false;
    int n_predict = 0;
    SampleParams sp;
    bool ignore_eos = false;
    uint32_t max_seq = 8192;
    bool print_prompt = false;
    bool quiet = false;

    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&](const char* what) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
                return argv[++i];
            };
            if (a == "--model") model_path = next("--model");
            else if (a == "--shaders") shader_dir = next("--shaders");
            else if (a == "--tokens") { tokens = parse_int_list(next("--tokens")); have_tokens = true; }
            else if (a == "--pos0") pos0 = (int)parse_ll_strict(next("--pos0"), "--pos0", 0, INT_MAX);
            else if (a == "--gen") gen_n = (int)parse_ll_strict(next("--gen"), "--gen", 0, INT_MAX);
            else if (a == "--logits-out") logits_out = next("--logits-out");
            else if (a == "--dump-dir") dump_dir = next("--dump-dir");
            else if (a == "--dump-layer") dump_layer = (int)parse_ll_strict(next("--dump-layer"), "--dump-layer", INT_MIN, INT_MAX);
            else if (a == "--tokenizer") tokenizer_path = next("--tokenizer");
            else if (a == "--chat-user") chat_user = next("--chat-user");
            else if (a == "--prompt-file") prompt_file = next("--prompt-file");
            else if (a == "--warm-prompt-file") warm_prompt_file = next("--warm-prompt-file");
            else if (a == "--raw-prompt") raw_prompt = next("--raw-prompt");
            else if (a == "--think") think = parse_ll_strict(next("--think"), "--think", INT_MIN, INT_MAX) != 0;
            else if (a == "--raw") raw_mode = parse_ll_strict(next("--raw"), "--raw", INT_MIN, INT_MAX) != 0;
            else if (a == "--n-predict") n_predict = (int)parse_ll_strict(next("--n-predict"), "--n-predict", 0, INT_MAX);
            else if (a == "--temp") sp.temp = (float)parse_double_strict(next("--temp"), "--temp");
            else if (a == "--top-k") sp.top_k = (int)parse_ll_strict(next("--top-k"), "--top-k", 0, INT_MAX);
            else if (a == "--top-p") sp.top_p = (float)parse_double_strict(next("--top-p"), "--top-p");
            else if (a == "--min-p") sp.min_p = (float)parse_double_strict(next("--min-p"), "--min-p");
            else if (a == "--repeat-penalty") sp.repeat_penalty = (float)parse_double_strict(next("--repeat-penalty"), "--repeat-penalty");
            else if (a == "--seed") sp.seed = parse_ull_strict(next("--seed"), "--seed");
            else if (a == "--ignore-eos") ignore_eos = parse_ll_strict(next("--ignore-eos"), "--ignore-eos", INT_MIN, INT_MAX) != 0;
            else if (a == "--max-seq") max_seq = (uint32_t)parse_ll_strict(next("--max-seq"), "--max-seq", 1, INT_MAX);
            else if (a == "--print-prompt") print_prompt = parse_ll_strict(next("--print-prompt"), "--print-prompt", INT_MIN, INT_MAX) != 0;
            else if (a == "--quiet") quiet = true;
            else if (a == "--prefix-reuse") prefix_reuse = true;
            else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
    if (model_path.empty()) { std::fprintf(stderr, "usage: iris-run --model <iris> ...\n"); return 2; }
    const bool batch_inject = env_on("IRIS_DFLASH_BATCH_INJECT");
    if (batch_inject) std::fprintf(stderr, "IRIS_DFLASH_BATCH_INJECT=1 (batched draft feature inject)\n");

    try {
        auto t_prog0 = std::chrono::steady_clock::now();
        VkCtx ctx;
        ctx.init(!quiet);
        Model model;
        model.ctx = &ctx;
        model.MAX_SEQ = max_seq;
        model.load(model_path, shader_dir);
        model.dump_dir = dump_dir;
        model.dump_layer = dump_layer;
        model.prefix_reuse_enabled = prefix_reuse;
        if (prefix_reuse) std::fprintf(stderr, "PREFIX_REUSE=1 requested (single-request exact-token KV reuse)\n");
        auto t_mod1 = std::chrono::steady_clock::now();
        double model_load_ms = std::chrono::duration<double, std::milli>(t_mod1 - t_prog0).count();

        // ---- text / chat generation mode ----
        bool text_mode = !tokenizer_path.empty() && (!chat_user.empty() || !prompt_file.empty() || !raw_prompt.empty());
        if (text_mode) {
            auto t_tok0 = std::chrono::steady_clock::now();
            Tokenizer tok;
            tok.load(tokenizer_path);
            std::string text;
            if (!chat_user.empty()) {
                ChatMessage cm;
                cm.role = "user";
                cm.content = chat_user;
                std::vector<ChatMessage> msgs;
                msgs.push_back(std::move(cm));
                text = tok.render_chat(msgs, think, true);
            } else if (!prompt_file.empty()) {
                std::string file_text = read_text_file(prompt_file);
                if (raw_mode) text = file_text;
                else {
                    ChatMessage cm;
                    cm.role = "user";
                    cm.content = file_text;
                    std::vector<ChatMessage> msgs;
                    msgs.push_back(std::move(cm));
                    text = tok.render_chat(msgs, think, true);
                }
            } else {
                text = raw_prompt;
            }
            if (print_prompt) std::printf("PROMPT: %s\n", text.c_str());
            std::vector<int32_t> ids = tok.encode(text);
            int P = (int)ids.size();
            auto t_tok1 = std::chrono::steady_clock::now();
            double tok_s = std::chrono::duration<double>(t_tok1 - t_tok0).count();
            std::printf("LOAD model_ms=%.1f tok_ms=%.1f\n", model_load_ms, tok_s * 1000.0);
            std::fflush(stdout);
            if (P <= 0) { std::fprintf(stderr, "empty prompt\n"); return 2; }
            if ((uint32_t)P + (uint32_t)std::max(0, n_predict) + 2 > model.MAX_SEQ) {
                std::fprintf(stderr, "prompt+gen exceeds max_seq=%u\n", model.MAX_SEQ);
                return 2;
            }
            if (P > 100000) { std::fprintf(stderr, "prompt too long\n"); return 2; }

            if (!warm_prompt_file.empty()) {
                if (!prefix_reuse) {
                    std::fprintf(stderr, "--warm-prompt-file requires --prefix-reuse\n");
                    return 2;
                }
                std::string warm_file_text = read_text_file(warm_prompt_file);
                std::string warm_text;
                if (raw_mode) warm_text = warm_file_text;
                else {
                    ChatMessage wcm;
                    wcm.role = "user";
                    wcm.content = warm_file_text;
                    std::vector<ChatMessage> wmsgs;
                    wmsgs.push_back(std::move(wcm));
                    warm_text = tok.render_chat(wmsgs, think, true);
                }
                std::vector<int32_t> warm_ids = tok.encode(warm_text);
                const int WP = (int)warm_ids.size();
                if (WP <= 0 || (uint32_t)WP > model.MAX_SEQ) {
                    std::fprintf(stderr, "warm prompt token count (%d) invalid for max_seq=%u\n", WP, model.MAX_SEQ);
                    return 2;
                }
                Cmd wcmd(ctx);
                for (int wpos = 0; wpos < WP; wpos += (int)model.MAX_T) {
                    int wT = std::min<int>((int)model.MAX_T, WP - wpos);
                    int wtail = (wpos + wT < WP) ? 0 : 1;
                    model.forward(warm_ids.data() + wpos, wT, wpos, wcmd, true, false, true, 0, nullptr, nullptr, wtail, WP);
                }
                wcmd.submit_wait();
                std::fprintf(stderr, "WARM_PREFILL_DONE warm_tokens=%d\n", WP);
            }

            auto t0 = std::chrono::steady_clock::now();
            Cmd cmd(ctx);
            int lastT = 0;
            if (prefix_reuse && !warm_prompt_file.empty()) {
                auto plan = model.prefix_reuse_plan(ids);
                std::fprintf(stderr,
                             "TEXT_PREFIX_PLAN prev_valid=%d reuse_pos=%d divergence=%d draft_kv_reset=%d exact_hit=%d "
                             "fuzzy_hit=%d fuzzy_r_end=%d fuzzy_s_end=%d fuzzy_delta=%d fuzzy_saved_tok=%d\n",
                             plan.prev_valid, plan.reuse_pos, (int)plan.divergence, (int)plan.draft_kv_reset,
                             (int)plan.exact_hit, (int)plan.fuzzy_hit, plan.fuzzy_r_end, plan.fuzzy_s_end,
                             plan.fuzzy_delta, plan.fuzzy_saved_tok);
                lastT = model.prefill_with_plan(ids, plan, cmd, 0);
            } else {
                for (int pos = 0; pos < P; pos += (int)model.MAX_T) {
                    int T = std::min<int>((int)model.MAX_T, P - pos);
                    int tail_rows = (pos + T < P) ? 0 : 1;
                    model.forward(ids.data() + pos, T, pos, cmd, true, false, true, 0, nullptr, nullptr, tail_rows, P);
                    lastT = T;
                }
            }
            // IRIS_GREEDY_GPU_ARGMAX=1 (default OFF): zero-logit-readback greedy
            // decode. argmax_rows_from keeps logits on the GPU and runs
            // argmax_rows.comp (first-index strict-< ties, matching the host
            // scan). Disabled when a host logits consumer is active
            // (IRIS_DUMP_DECODE_LOGITS / --logits-out) or the text-spec harness needs host rows.
            const bool text_spec_req = env_on("IRIS_DFLASH_SPEC") && !env_on("IRIS_NO_DFLASH_SPEC");
            const bool greedy_gpu = env_on("IRIS_GREEDY_GPU_ARGMAX")
                && sp.temp <= 0.0f && sp.repeat_penalty == 1.0f
                && model.p_argmax.pipe != VK_NULL_HANDLE
                && logits_out.empty()
                && !env_on("IRIS_DUMP_DECODE_LOGITS") && !text_spec_req;
            int32_t gpu_first_id = 0;
            std::vector<float> logits;
            if (greedy_gpu) {
                gpu_first_id = model.argmax_rows_from(cmd, model.b_y, lastT - 1, 1, true)[0].id;
                std::fprintf(stderr, "GREEDY_GPU_ARGMAX=1 active\n");
            } else {
                logits = model.lm_head_rows(cmd, lastT - 1, 1);
                if (!logits_out.empty()) write_f32_strict(logits_out, logits);
            }
            auto t1 = std::chrono::steady_clock::now();

            auto is_eos_tok = [&](int tok) {
                if (model.cfg.eos_ids.empty()) return tok == 1 || tok == 106;
                for (int e : model.cfg.eos_ids) if (e == tok) return true;
                return false;
            };
            auto argmax_row_t = [&](const float* row) {
                int best = 0; float bv = row[0];
                for (int v = 1; v < model.cfg.vocab; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
                return best;
            };
            const bool text_spec = env_on("IRIS_DFLASH_SPEC") && !env_on("IRIS_NO_DFLASH_SPEC");
            const bool spec_trace = env_on("IRIS_DFLASH_SPEC_TRACE");
            bool staged_verify = false;
            if (env_on("IRIS_DFLASH_STAGED_VERIFY")) {
                if (!text_spec) std::fprintf(stderr, "IRIS_DFLASH_STAGED_VERIFY ignored without IRIS_DFLASH_SPEC\n");
                else if (env_on("IRIS_REF_ATTN") || env_on("IRIS_REF_DECODE_ATTN") || env_on("IRIS_NO_VERIFY_DECODE_ATTN")) {
                    std::fprintf(stderr, "IRIS_DFLASH_STAGED_VERIFY requires decode-exact verify config\n");
                    return 2;
                } else staged_verify = true;
            }
            bool staged_auto = false;
            if (env_on("IRIS_DFLASH_STAGED_AUTO")) {
                if (staged_verify) std::fprintf(stderr, "IRIS_DFLASH_STAGED_AUTO ignored with explicit IRIS_DFLASH_STAGED_VERIFY=1\n");
                else if (!text_spec) std::fprintf(stderr, "IRIS_DFLASH_STAGED_AUTO ignored without IRIS_DFLASH_SPEC\n");
                else if (env_on("IRIS_REF_ATTN") || env_on("IRIS_REF_DECODE_ATTN") || env_on("IRIS_NO_VERIFY_DECODE_ATTN")) {
                    std::fprintf(stderr, "IRIS_DFLASH_STAGED_AUTO requires decode-exact verify config\n");
                    return 2;
                } else staged_auto = true;
            }
            if (staged_verify) std::fprintf(stderr, "STAGED_VERIFY=1\n");
            if (staged_auto) std::fprintf(stderr, "STAGED_AUTO=1\n");
            if (text_spec) {
                if (!env_on("IRIS_DFLASH") || !model.draft) { std::fprintf(stderr, "IRIS_DFLASH_SPEC requires IRIS_DFLASH=1 and draft container\n"); return 2; }
                if (env_on("IRIS_NO_DFLASH_BLOCK")) { std::fprintf(stderr, "IRIS_DFLASH_SPEC conflicts with IRIS_NO_DFLASH_BLOCK\n"); return 2; }
                if (!std::isfinite(sp.temp) || sp.temp > 0.0f || !std::isfinite(sp.repeat_penalty) || sp.repeat_penalty != 1.0f) { std::fprintf(stderr, "text-mode speculative decoding requires --temp 0 --repeat-penalty 1\n"); return 2; }
                int nmax = parse_env_int("IRIS_DFLASH_SPEC_NMAX", 4, INT_MIN, INT_MAX);
                int nmax_cap = std::min(model.draft->block_size - 1, std::max(0, (int)model.MAX_T - 1));
                if (nmax < 0) nmax = 0;
                if (nmax > nmax_cap) nmax = nmax_cap;
                const bool clamp_block = env_on("IRIS_DFLASH_CLAMP_BLOCK");
                int block_T = model.draft->block_size;
                int nmax_use = nmax;
                if (clamp_block) {
                    block_T = dflash_block_T(block_T, nmax);
                    if (nmax_use > block_T - 1) nmax_use = block_T - 1;
                    std::fprintf(stderr, "DFLASH_CLAMP_BLOCK=1 draft_block_T=%d nmax=%d\n", block_T, nmax_use);
                }
                DflashAdaptState adapt = dflash_adapt_init(nmax);
                double pmin = parse_env_double("IRIS_DFLASH_PMIN", 0.0);
                int max_head = clamp_block ? block_T : model.draft->block_size;
                if ((uint64_t)P + (uint64_t)std::max(0, n_predict) + (uint64_t)max_head + 1ull > model.MAX_SEQ) {
                    std::fprintf(stderr, "spec generation exceeds max_seq=%u (need headroom %d)\n", model.MAX_SEQ, max_head + 1); return 2;
                }
                // opt-in fast cycle: GPU argmax + nmax-clamped draft lm_head (default OFF).
                // Falls back to the host logits path when pmin needs full rows or a
                // debug logits dump env is active.
                bool fast_cycle = false;
                if (env_on("IRIS_DFLASH_FAST_CYCLE")) {
                    if (pmin > 0.0) std::fprintf(stderr, "IRIS_DFLASH_FAST_CYCLE ignored with IRIS_DFLASH_PMIN>0 (needs host logits)\n");
                    else if (!model.dump_dir.empty() || env_on("IRIS_DUMP_DECODE_LOGITS"))
                        std::fprintf(stderr, "IRIS_DFLASH_FAST_CYCLE ignored with debug logits dump active\n");
                    else if (model.p_argmax.pipe == VK_NULL_HANDLE)
                        std::fprintf(stderr, "IRIS_DFLASH_FAST_CYCLE ignored: argmax_rows pipeline unavailable\n");
                    else { fast_cycle = true; std::fprintf(stderr, "FAST_CYCLE=1\n"); }
                }
                int id_last = argmax_row_t(logits.data());
                std::vector<int32_t> out_ids;
                if (n_predict > 0) out_ids.push_back(id_last);
                int cur_pos = P;
                int cycles = 0, drafted_total = 0, accepted_total = 0;
                std::vector<int> hist(model.draft->block_size + 2, 0);
                std::vector<int> sel_hist; // accepted counts of the last completed spec cycles (per generation)
                int staged_cycles = 0;
                double draft_ms = 0, verify_ms = 0;
                bool stopped = (n_predict <= 0) || (!ignore_eos && is_eos_tok(id_last)) || (int)out_ids.size() >= n_predict;
                while (!stopped && (int)out_ids.size() < n_predict) {
                    // per-cycle draft width: adaptive (causal, from last cycle's
                    // acceptance) or static nmax; block_T tracks nmax_use when clamped
                    dflash_cycle_dims(adapt, model.draft->block_size, nmax, clamp_block, nmax_use, block_T);
                    // causal staged/batch verify selection: staged iff last 3 completed cycles all accepted<=1
                    const bool use_staged = staged_verify || (staged_auto &&
                        (int)sel_hist.size() >= 3 && sel_hist[sel_hist.size() - 3] <= 1 &&
                        sel_hist[sel_hist.size() - 2] <= 1 && sel_hist[sel_hist.size() - 1] <= 1);
                    auto c0 = std::chrono::steady_clock::now();
                    std::vector<int> drafts;
                    if (fast_cycle) {
                        // draft transformer (mask/KV) identical to the full block;
                        // lm_head only for the nmax needed rows, argmax on GPU.
                        model.draft_block_forward_nolh(cmd, id_last, block_T, cur_pos);
                        if (nmax_use > 0) {
                            auto dam = model.argmax_rows_from(cmd, model.b_draft_out, 1, nmax_use, false);
                            for (const auto& a : dam) drafts.push_back(a.id);
                        }
                    } else {
                        auto dlog = model.draft_block_forward(cmd, id_last, block_T, cur_pos);
                        for (int r = 1; r <= nmax_use; ++r) {
                            const float* row = &dlog[(size_t)r * model.cfg.vocab];
                            int id = argmax_row_t(row);
                            if (pmin > 0.0) {
                                float mx = row[0];
                                for (int v = 1; v < model.cfg.vocab; ++v) if (row[v] > mx) mx = row[v];
                                double sum = 0.0;
                                for (int v = 0; v < model.cfg.vocab; ++v) sum += std::exp((double)row[v] - (double)mx);
                                double p = 1.0 / sum;
                                if (p < pmin) break;
                            }
                            drafts.push_back(id);
                        }
                    }
                    auto c1 = std::chrono::steady_clock::now();
                    int m = (int)drafts.size();
                    std::vector<int> accepted_drafts;
                    int bonus = -1;
                    if (!use_staged) {
                        std::vector<int> vtoks;
                        vtoks.push_back(id_last);
                        for (int d : drafts) vtoks.push_back(d);
                        model.forward(vtoks.data(), m + 1, cur_pos, cmd, false, true);
                        if (fast_cycle) {
                            auto vid = model.argmax_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                            int i = 0;
                            for (; i < m; ++i) {
                                int pred = vid[(size_t)i].id;
                                if (pred == drafts[i]) accepted_drafts.push_back(drafts[i]);
                                else { bonus = pred; break; }
                            }
                            if (bonus < 0) bonus = vid[(size_t)m].id;
                        } else {
                            auto vlog = model.lm_head_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                            int i = 0;
                            for (; i < m; ++i) {
                                int pred = argmax_row_t(&vlog[(size_t)i * model.cfg.vocab]);
                                if (pred == drafts[i]) accepted_drafts.push_back(drafts[i]);
                                else { bonus = pred; break; }
                            }
                            if (bonus < 0) bonus = argmax_row_t(&vlog[(size_t)m * model.cfg.vocab]);
                        }
                    } else {
                        bool all_acc = true;
                        for (int i = 0; i < m; ++i) {
                            int tok = (i == 0 ? id_last : drafts[i - 1]);
                            model.forward(&tok, 1, cur_pos + i, cmd, false, true);
                            model.draft_inject_features(cmd, 1, cur_pos + i, 0);
                            int pred;
                            if (fast_cycle) pred = model.argmax_rows_from(cmd, model.b_y, 0, 1, true, true)[0].id;
                            else pred = argmax_row_t(model.lm_head_rows_from(cmd, model.b_y, 0, 1, true, true).data());
                            if (pred == drafts[i]) accepted_drafts.push_back(drafts[i]);
                            else { bonus = pred; all_acc = false; break; }
                        }
                        if (m == 0 || all_acc) {
                            int tok = (m == 0 ? id_last : drafts[m - 1]);
                            int pos = cur_pos + (m == 0 ? 0 : m);
                            model.forward(&tok, 1, pos, cmd, false, true);
                            model.draft_inject_features(cmd, 1, pos, 0);
                            if (fast_cycle) bonus = model.argmax_rows_from(cmd, model.b_y, 0, 1, true, true)[0].id;
                            else bonus = argmax_row_t(model.lm_head_rows_from(cmd, model.b_y, 0, 1, true, true).data());
                        }
                    }
                    auto c2 = std::chrono::steady_clock::now();
                    draft_ms += std::chrono::duration<double, std::milli>(c1 - c0).count();
                    verify_ms += std::chrono::duration<double, std::milli>(c2 - c1).count();
                    cycles++;
                    drafted_total += m;
                    accepted_total += (int)accepted_drafts.size();
                    hist[(int)accepted_drafts.size()]++;
                    sel_hist.push_back((int)accepted_drafts.size());
                    if ((int)sel_hist.size() > 3) sel_hist.erase(sel_hist.begin());
                    if (use_staged) staged_cycles++;
                    dflash_adapt_step(adapt, (int)accepted_drafts.size(), nmax, nmax_use);
                    if (spec_trace) {
                        double cd = std::chrono::duration<double, std::milli>(c1 - c0).count();
                        double cv = std::chrono::duration<double, std::milli>(c2 - c1).count();
                        double ct = std::chrono::duration<double, std::milli>(c2 - c0).count();
                        std::fprintf(stderr, "SEL_TRACE cycle=%d accepted=%d drafted=%d nmax=%d forced=%d staged=%d c_draft_ms=%.3f c_verify_ms=%.3f c_total_ms=%.3f\n",
                                     cycles - 1, (int)accepted_drafts.size(), m, nmax, 0, use_staged ? 1 : 0, cd, cv, ct);
                        std::fflush(stderr);
                    }
                    bool stop_cycle = false;
                    for (int tok : accepted_drafts) {
                        if ((int)out_ids.size() >= n_predict) { stop_cycle = true; break; }
                        out_ids.push_back(tok);
                        if (!ignore_eos && is_eos_tok(tok)) { stop_cycle = true; break; }
                    }
                    if (!stop_cycle && (int)out_ids.size() < n_predict) {
                        out_ids.push_back(bonus);
                        if (!ignore_eos && is_eos_tok(bonus)) stop_cycle = true;
                    }
                    int Tacc = (int)accepted_drafts.size() + 1;
                    if (!use_staged) {
                        if (batch_inject && Tacc > 0) model.draft_inject_features(cmd, Tacc, cur_pos, 0);
                        else for (int r = 0; r < Tacc; ++r) model.draft_inject_features(cmd, 1, cur_pos + r, r);
                    }
                    cur_pos += Tacc;
                    id_last = bonus;
                    if (stop_cycle || (int)out_ids.size() >= n_predict) break;
                }
                cmd.submit_wait();
                auto t2 = std::chrono::steady_clock::now();
                if (const char* kd = std::getenv("IRIS_D3_DUMP_KV")) {
                    if (kd[0]) { model.debug_dump_target_kv(cmd, kd, cur_pos); model.debug_dump_draft_kv(cmd, kd, cur_pos); }
                }
                double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double gen_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                int gen_n_actual = (int)out_ids.size();
                double prefill_tps = P / (prefill_ms / 1000.0);
                double gen_tps = gen_n_actual > 0 ? gen_n_actual / (gen_ms / 1000.0) : 0.0;
                std::printf("TIMINGS prompt_n=%d prefill_ms=%.2f prefill_tps=%.2f pred_n=%d gen_ms=%.2f gen_tps=%.2f tok_load_ms=%.1f\n",
                            P, prefill_ms, prefill_tps, gen_n_actual, gen_ms, gen_tps, tok_s * 1000.0);
                std::fflush(stdout);
                if (!quiet) {
                    std::string out_text = tok.decode(out_ids);
                    std::printf("OUTPUT: %s\n", out_text.c_str());
                }
                double tau = cycles ? (1.0 + (double)accepted_total / (double)cycles) : 0.0;
                std::fprintf(stderr, "SPEC_STATS cycles=%d drafted=%d accepted_drafts=%d tau=%.3f draft_ms=%.1f verify_ms=%.1f total_ms=%.1f hist=",
                             cycles, drafted_total, accepted_total, tau, draft_ms, verify_ms, gen_ms);
                for (size_t k = 0; k < hist.size(); ++k) std::fprintf(stderr, "%s%d", k ? "," : "", hist[k]);
                std::fprintf(stderr, "\n");
                if (staged_auto) {
                    std::fprintf(stderr, "STAGED_AUTO_SUMMARY cycles=%d staged=%d batch=%d\n", cycles, staged_cycles, cycles - staged_cycles);
                    std::fflush(stderr);
                }
                return 0;
            }

            Sampler smp(sp);
            std::vector<int32_t> out_ids;
            std::vector<int32_t> recent = ids;
            int cur_pos = P;
            FILE* dgl = nullptr;
            if (const char* dglp = std::getenv("IRIS_DUMP_DECODE_LOGITS")) {
                if (dglp[0] != '\0') dgl = std::fopen(dglp, "wb");
            }
            Model::ArgmaxRow gpu_row{};
            bool ring_done = false;
            if (greedy_gpu) {
                // IRIS_DECODE_RING=1 (default OFF): opt-in two-slot decode command-buffer
                // ring. Fails closed (returns false, emits nothing) when unavailable, in
                // which case the legacy per-token loop below runs unchanged.
                ring_done = model.decode_ring_greedy(gpu_first_id, cur_pos, 0, n_predict,
                                                     [&](int32_t ntok) -> bool {
                    out_ids.push_back(ntok);
                    recent.push_back(ntok);
                    bool is_eos = false;
                    if (model.cfg.eos_ids.empty()) is_eos = (ntok == 1 || ntok == 106);
                    else for (int e : model.cfg.eos_ids) if (e == ntok) is_eos = true;
                    if (!ignore_eos && is_eos) return false;
                    return true;
                });
            }
            if (!ring_done) {
            for (int step = 0; step < n_predict; ++step) {
                if (dgl) { std::fwrite(logits.data(), sizeof(float), (size_t)model.cfg.vocab, dgl); std::fflush(dgl); }
                int32_t ntok;
                if (greedy_gpu) ntok = (step == 0) ? gpu_first_id : gpu_row.id;
                else ntok = smp.sample(logits.data(), model.cfg.vocab, recent);
                out_ids.push_back(ntok);
                recent.push_back(ntok);
                bool is_eos = false;
                if (model.cfg.eos_ids.empty()) is_eos = (ntok == 1 || ntok == 106);
                else for (int e : model.cfg.eos_ids) if (e == ntok) is_eos = true;
                if (!ignore_eos && is_eos) break;
                if (step + 1 < n_predict) {
                    model.forward(&ntok, 1, cur_pos, cmd);
                    cur_pos++;
                    if (greedy_gpu) gpu_row = model.argmax_rows_from(cmd, model.b_y, 0, 1, true)[0];
                    else logits = model.lm_head_rows(cmd, 0, 1);
                }
            }
            }
            if (dgl) std::fclose(dgl);
            cmd.submit_wait();
            auto t2 = std::chrono::steady_clock::now();

            double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double gen_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            int gen_n_actual = (int)out_ids.size();
            double prefill_tps = P / (prefill_ms / 1000.0);
            double gen_tps = gen_n_actual > 0 ? gen_n_actual / (gen_ms / 1000.0) : 0.0;
            std::printf("TIMINGS prompt_n=%d prefill_ms=%.2f prefill_tps=%.2f pred_n=%d gen_ms=%.2f gen_tps=%.2f tok_load_ms=%.1f\n",
                        P, prefill_ms, prefill_tps, gen_n_actual, gen_ms, gen_tps, tok_s * 1000.0);
            std::fflush(stdout);
            if (!quiet) {
                std::string out_text = tok.decode(out_ids);
                std::printf("OUTPUT: %s\n", out_text.c_str());
            }
            return 0;
        }

        const char* mfile_env = std::getenv("IRIS_D3_MULTI_FILE");
        const bool multi_file_mode = mfile_env && mfile_env[0] != '\0';
        const char* prefix_gate_env = std::getenv("IRIS_PREFIX_GATE_DIR");
        const bool prefix_gate_mode = prefix_gate_env && prefix_gate_env[0] != '\0';
        if (!multi_file_mode) {
            if (!have_tokens) { std::fprintf(stderr, "no --tokens and no text prompt given\n"); return 2; }
            if (!prefix_gate_mode && (int)tokens.size() > (int)model.MAX_T) { std::fprintf(stderr, "T > MAX_T\n"); return 2; }
        }

        if (const char* mfile = mfile_env) {
            if (mfile[0]) {
                {
                    auto envon_m = [](const char* n){ const char* e=std::getenv(n); return e && e[0] && e[0]!='0'; };
                    if (envon_m("IRIS_NO_VERIFY_DECODE_ATTN") || envon_m("IRIS_REF_DECODE_ATTN") || envon_m("IRIS_REF_ATTN")) {
                        std::fprintf(stderr, "MULTI harness requires decode-exact verify config (no REF/NO_VERIFY switches)\n");
                        return 2;
                    }
                    if (!model.draft || !envon_m("IRIS_DFLASH")) {
                        std::fprintf(stderr, "IRIS_D3_MULTI_FILE requires IRIS_DFLASH=1 and draft container\n");
                        return 2;
                    }
                }
                int mgen = parse_env_int("IRIS_D3_MULTI_GEN", 128, 0, INT_MAX);
                int nmax_m = parse_env_int("IRIS_DFLASH_SPEC_NMAX", 4, INT_MIN, INT_MAX);
                int nmax_m_cap = std::min(model.draft->block_size - 1, std::max(0, (int)model.MAX_T - 1));
                if (nmax_m < 0) nmax_m = 0;
                if (nmax_m > nmax_m_cap) nmax_m = nmax_m_cap;
                const bool clamp_block_m = env_on("IRIS_DFLASH_CLAMP_BLOCK");
                int max_head_m = clamp_block_m ? dflash_block_T(model.draft->block_size, nmax_m) : model.draft->block_size;
                auto argmax_row = [&](const float* row, int V) {
                    int best = 0; float bv = row[0];
                    for (int v = 1; v < V; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
                    return best;
                };
                std::ifstream mf(mfile);
                if (!mf) { std::fprintf(stderr, "cannot open multi file %s\n", mfile); return 2; }
                std::string line;
                int lineno = 0;
                int total_match = 0, total_tok = 0, prompts = 0, all_ident = 1;
                while (std::getline(mf, line)) {
                    ++lineno;
                    std::vector<int> ptoks;
                    bool bad_line = false;
                    {
                        size_t i = 0;
                        while (i < line.size()) {
                            while (i < line.size() && (line[i] == ',' || line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
                            if (i >= line.size() || (ptoks.empty() && line[i] == '#')) break;
                            size_t j = i;
                            while (j < line.size() && line[j] != ',' && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') ++j;
                            try {
                                ptoks.push_back((int)parse_ll_strict(line.substr(i, j - i), "MULTI_FILE", 0, model.cfg.vocab - 1));
                            } catch (const std::exception& e) {
                                std::fprintf(stderr, "MULTI skip line=%d: %s\n", lineno, e.what());
                                bad_line = true;
                                break;
                            }
                            i = j;
                        }
                    }
                    if (bad_line || ptoks.empty()) continue;
                    if (ptoks.size() > (size_t)model.MAX_T) {
                        std::fprintf(stderr, "MULTI skip line=%d: prompt length %zu > MAX_T=%u\n", lineno, ptoks.size(), model.MAX_T);
                        continue;
                    }
                    if ((uint64_t)ptoks.size() + (uint64_t)mgen + (uint64_t)max_head_m + 1ull > model.MAX_SEQ) {
                        std::fprintf(stderr, "MULTI skip line=%d: prompt(%zu)+gen(%d)+head(%d) > MAX_SEQ=%u\n",
                                     lineno, ptoks.size(), mgen, max_head_m + 1, model.MAX_SEQ);
                        continue;
                    }
                    auto run_gen = [&](bool spec_on) -> std::vector<int> {
                        std::vector<int> out;
                        if (mgen <= 0) return out;
                        model.reset_kv_state();
                        Cmd cmd(ctx);
                        model.forward(ptoks.data(), (int)ptoks.size(), 0, cmd);
                        if (!spec_on) {
                            auto lg = model.lm_head_rows(cmd, (int)ptoks.size() - 1, 1);
                            int pos = (int)ptoks.size();
                            for (int step = 0; step < mgen; ++step) {
                                int tok = argmax_row(lg.data(), model.cfg.vocab);
                                out.push_back(tok);
                                if (step + 1 < mgen) {
                                    model.forward(&tok, 1, pos, cmd);
                                    pos++;
                                    lg = model.lm_head_rows(cmd, 0, 1);
                                }
                            }
                        } else {
                            auto pl = model.lm_head_rows(cmd, (int)ptoks.size() - 1, 1);
                            int id_last = argmax_row(pl.data(), model.cfg.vocab);
                            int cur_pos = (int)ptoks.size();
                            out.push_back(id_last);
                            int nmax = nmax_m;
                            // opt-in fast cycle: GPU argmax + nmax-clamped draft lm_head
                            auto envon_fc = [](const char* n){ const char* e=std::getenv(n); return e && e[0] && e[0]!='0'; };
                            const bool clamp_block = clamp_block_m;
                            int block_T = model.draft->block_size;
                            int nmax_use = nmax;
                            if (clamp_block) {
                                block_T = dflash_block_T(block_T, nmax);
                                if (nmax_use > block_T - 1) nmax_use = block_T - 1;
                                std::fprintf(stderr, "DFLASH_CLAMP_BLOCK=1 draft_block_T=%d nmax=%d\n", block_T, nmax_use);
                            }
                            DflashAdaptState adapt = dflash_adapt_init(nmax);
                            const bool fast = envon_fc("IRIS_DFLASH_FAST_CYCLE") && model.dump_dir.empty()
                                              && !envon_fc("IRIS_DUMP_DECODE_LOGITS")
                                              && model.p_argmax.pipe != VK_NULL_HANDLE;
                            while ((int)out.size() < mgen) {
                                dflash_cycle_dims(adapt, model.draft->block_size, nmax, clamp_block, nmax_use, block_T);
                                std::vector<int> drafts;
                                if (fast) {
                                    // draft transformer (mask/KV) identical to the full block;
                                    // lm_head only for the nmax needed rows, argmax on GPU.
                                    model.draft_block_forward_nolh(cmd, id_last, block_T, cur_pos);
                                    if (nmax_use > 0) {
                                        auto dam = model.argmax_rows_from(cmd, model.b_draft_out, 1, nmax_use, false);
                                        for (const auto& a : dam) drafts.push_back(a.id);
                                    }
                                } else {
                                    auto dlog = model.draft_block_forward(cmd, id_last, block_T, cur_pos);
                                    for (int r = 1; r <= nmax_use; ++r) drafts.push_back(argmax_row(&dlog[(size_t)r * model.cfg.vocab], model.cfg.vocab));
                                }
                                std::vector<int> vtoks; vtoks.push_back(id_last); for (int d : drafts) vtoks.push_back(d);
                                int m = (int)drafts.size();
                                model.forward(vtoks.data(), m + 1, cur_pos, cmd, false, true);
                                std::vector<int> accd; int bonus = -1;
                                if (fast) {
                                    auto vid = model.argmax_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                                    int i = 0;
                                    for (; i < m; ++i) {
                                        int pred = vid[(size_t)i].id;
                                        if (pred == drafts[i]) accd.push_back(drafts[i]);
                                        else { bonus = pred; break; }
                                    }
                                    if (bonus < 0) bonus = vid[(size_t)m].id;
                                } else {
                                    auto vlog = model.lm_head_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                                    int i = 0;
                                    for (; i < m; ++i) {
                                        int pred = argmax_row(&vlog[(size_t)i * model.cfg.vocab], model.cfg.vocab);
                                        if (pred == drafts[i]) accd.push_back(drafts[i]);
                                        else { bonus = pred; break; }
                                    }
                                    if (bonus < 0) bonus = argmax_row(&vlog[(size_t)m * model.cfg.vocab], model.cfg.vocab);
                                }
                                dflash_adapt_step(adapt, (int)accd.size(), nmax, nmax_use);
                                for (int t : accd) { if ((int)out.size() >= mgen) break; out.push_back(t); }
                                if ((int)out.size() < mgen) out.push_back(bonus);
                                if ((int)out.size() >= mgen) break;
                                int Tacc = (int)accd.size() + 1;
                                if (batch_inject && Tacc > 0) model.draft_inject_features(cmd, Tacc, cur_pos, 0);
                                else for (int r = 0; r < Tacc; ++r) model.draft_inject_features(cmd, 1, cur_pos + r, r);
                                cur_pos += Tacc;
                                id_last = bonus;
                            }
                        }
                        cmd.submit_wait();
                        return out;
                    };
                    auto b = run_gen(false);
                    if (const char* ev = std::getenv("IRIS_DFLASH_STAGED_VERIFY")) if (ev[0] != '\0' && ev[0] != '0' && std::getenv("IRIS_DFLASH_SPEC"))
                        std::fprintf(stderr, "IRIS_DFLASH_STAGED_VERIFY ignored in MULTI_FILE harness\n");
                    if (const char* ev = std::getenv("IRIS_DFLASH_STAGED_AUTO")) if (ev[0] != '\0' && ev[0] != '0' && std::getenv("IRIS_DFLASH_SPEC"))
                        std::fprintf(stderr, "IRIS_DFLASH_STAGED_AUTO ignored in MULTI_FILE harness\n");
                    auto s = run_gen(true);
                    int match = 0, firstdiff = -1;
                    for (size_t i = 0; i < std::min(b.size(), s.size()); ++i) {
                        if (b[i] == s[i]) ++match;
                        else if (firstdiff < 0) firstdiff = (int)i;
                    }
                    bool ident = (b == s);
                    total_match += match; total_tok += (int)b.size();
                    prompts += 1; all_ident = all_ident && ident;
                    std::printf("MULTI prompt=%d ident=%d match=%d/%d firstdiff=%d\n", prompts, (int)ident, match, (int)b.size(), firstdiff);
                }
                std::printf("MULTI_SUMMARY prompts=%d all_ident=%d token_identity=%.4f%%\n", prompts, all_ident,
                            100.0 * (double)total_match / std::max(1, total_tok));
                return 0;
            }
        }

        if (const char* pgd = std::getenv("IRIS_D3_PREGATE_DIR")) {
            if (pgd[0] && (int)tokens.size() >= 128) {
                auto envon_pg = [](const char* n){ const char* e=std::getenv(n); return e && e[0] && e[0]!='0'; };
                if (envon_pg("IRIS_NO_VERIFY_DECODE_ATTN") || envon_pg("IRIS_REF_DECODE_ATTN") || envon_pg("IRIS_REF_ATTN")) {
                    std::fprintf(stderr, "PREGATE requires decode-exact verify config (no REF/NO_VERIFY switches)\n");
                    return 2;
                }
                std::string base(pgd);
                ::mkdir(base.c_str(), 0755);
                auto mkdirp = [](const std::string& p) { ::mkdir(p.c_str(), 0755); };
                auto write_f32 = [&](const std::string& p, const std::vector<float>& v) {
                    write_f32_strict(p, v);
                };
                for (int T : {2, 5, 8, 17, 33, 64, 65, 128}) {
                    model.reset_kv_state();
                    {
                        Cmd cmd(ctx);
                        model.forward(tokens.data(), T, 0, cmd, true, true);
                        auto lb = model.lm_head_rows_from(cmd, model.b_y, 0, T, true, true);
                        cmd.submit_wait();
                        write_f32(base + "/batch_" + std::to_string(T) + ".logits", lb);
                        std::string bd = base + "/batch_" + std::to_string(T);
                        mkdirp(bd);
                        model.debug_dump_target_kv(cmd, bd, T);
                    }
                    model.reset_kv_state();
                    {
                        Cmd cmd(ctx);
                        std::vector<float> seq((size_t)T * model.cfg.vocab);
                        for (int pos = 0; pos < T; ++pos) {
                            model.forward(&tokens[pos], 1, pos, cmd);
                            auto l1 = model.lm_head_rows(cmd, 0, 1);
                            std::memcpy(seq.data() + (size_t)pos * model.cfg.vocab, l1.data(), (size_t)model.cfg.vocab * 4);
                        }
                        cmd.submit_wait();
                        write_f32(base + "/seq_" + std::to_string(T) + ".logits", seq);
                        std::string sd = base + "/seq_" + std::to_string(T);
                        mkdirp(sd);
                        model.debug_dump_target_kv(cmd, sd, T);
                    }
                }
                model.reset_kv_state();
                std::printf("PREGATE_DONE %s\n", pgd);
                return 0;
            }
        }

        // ---- Prefix-KV reuse gate harness (task t_2714e7ca) ----
        // Single-process scenarios for the Prefix-KV reuse contract. Writes cold
        // full-prefill references and reused-prefix logits/KV dumps under
        // IRIS_PREFIX_GATE_DIR; scripts/prefix_kv_gate.sh compares them bit-exact.
        if (prefix_gate_mode) {
            if ((int)tokens.size() < 768) {
                std::fprintf(stderr, "PREFIX_GATE requires --tokens with >= 768 tokens (got %zu)\n", tokens.size());
                return 2;
            }
            const std::string base(prefix_gate_env);
            ::mkdir(base.c_str(), 0755);
            auto mkdirp = [](const std::string& p) { ::mkdir(p.c_str(), 0755); };
            auto write_f32 = [&](const std::string& p, const std::vector<float>& v) {
                write_f32_strict(p, v);
            };
            auto dump_kv = [&](Cmd& cmd, const std::string& d, int positions) {
                mkdirp(d);
                model.debug_dump_target_kv(cmd, d, positions);
                model.debug_dump_draft_kv(cmd, d, positions);
            };
            auto slice = [&](int a, int b) {
                return std::vector<int>(tokens.begin() + a, tokens.begin() + b);
            };
            auto print_plan = [&](const char* tag, size_t warm_n, size_t full_n, const Model::PrefixReusePlan& plan) {
                std::fprintf(stderr,
                             "PREFIX_PLAN tag=%s warm=%zu full=%zu prev_valid=%d reuse_pos=%d divergence=%d draft_kv_reset=%d exact_hit=%d\n",
                             tag, warm_n, full_n, plan.prev_valid, plan.reuse_pos,
                             (int)plan.divergence, (int)plan.draft_kv_reset, (int)plan.exact_hit);
            };

            int own = 0, alias = 0;
            for (int i = 0; i < model.cfg.n_layers; ++i) {
                if (model.cfg.kv_src[i] < 0) ++own; else ++alias;
            }
            std::fprintf(stderr,
                         "PREFIX_KV_LAYOUT layers=%d own_layers=%d alias_layers=%d kv_vectors=%zu first_shared=%d draft_loaded=%d\n",
                         model.cfg.n_layers, own, alias, model.kv_k.size(), model.cfg.first_shared,
                         model.draft ? 1 : 0);

            model.prefix_reuse_enabled = true;

            // Prefill [from, to) in MAX_T chunks; returns the start position of the last chunk.
            auto prefill_chunks = [&](Cmd& cmd, const std::vector<int>& p, int from, int to) -> int {
                int pos = from, last_start = from;
                while (pos < to) {
                    int T = std::min<int>((int)model.MAX_T, to - pos);
                    model.forward(p.data() + pos, T, pos, cmd);
                    last_start = pos;
                    pos += T;
                }
                return last_start;
            };
            auto cold_ref = [&](const char* tag, const std::vector<int>& prompt, int row0, int rows) {
                model.reset_kv_state();
                Cmd cmd(ctx);
                int P = (int)prompt.size();
                int last_start = prefill_chunks(cmd, prompt, 0, P);
                auto log = model.lm_head_rows(cmd, row0 - last_start, rows);
                cmd.submit_wait();
                write_f32(base + "/" + tag + ".logits", log);
                dump_kv(cmd, base + "/" + tag + "_kv", P);
                std::fprintf(stderr, "PREFIX_GATE_COLD tag=%s P=%d rows=[%d,%d) history=%zu last_start=%d\n",
                             tag, P, row0, row0 + rows, model.kv_token_history.size(), last_start);
            };
            auto reuse_run = [&](const char* tag, const std::vector<int>& warm,
                                 const std::vector<int>& prompt, int row0, int rows) {
                model.reset_kv_state();
                Cmd cmd(ctx);
                prefill_chunks(cmd, warm, 0, (int)warm.size());
                cmd.submit_wait();
                cmd.flush(); // GPU idle before host-side plan/memset; restart fresh command buffer
                auto plan = model.prefix_reuse_plan(prompt);
                print_plan(tag, warm.size(), prompt.size(), plan);
                int P = (int)prompt.size();
                int last_start = plan.reuse_pos;
                if (plan.reuse_pos < P)
                    last_start = prefill_chunks(cmd, prompt, plan.reuse_pos, P);
                std::vector<float> log;
                if (plan.reuse_pos < P && last_start <= row0)
                    log = model.lm_head_rows(cmd, row0 - last_start, rows);
                cmd.submit_wait();
                if (!log.empty()) write_f32(base + "/" + tag + ".logits", log);
                dump_kv(cmd, base + "/" + tag + "_kv", P);
                std::fprintf(stderr, "PREFIX_GATE_REUSE tag=%s P=%d rows=[%d,%d) history=%zu last_start=%d\n",
                             tag, P, row0, row0 + rows, model.kv_token_history.size(), last_start);
            };

            // Scenario 1: exact-prefix hit (warm tokens[0:64], reuse for tokens[0:128]).
            std::vector<int> A1 = slice(0, 64), B1 = slice(0, 128);
            cold_ref("s1_cold", B1, 64, 64);
            reuse_run("s1_reuse", A1, B1, 64, 64);
            {
                auto p = model.prefix_reuse_plan(B1);
                print_plan("s1_exact_repeat", B1.size(), B1.size(), p);
            }

            // Scenario 2: partial-prefix divergence (warm 96, diverge at 48, full 128).
            std::vector<int> A2 = slice(0, 96);
            std::vector<int> C2 = slice(0, 48);
            {
                auto tail = slice(200, 280);
                if (tail[0] == A2[48]) tail[0] = (tail[0] + 1) % model.cfg.vocab;
                C2.insert(C2.end(), tail.begin(), tail.end());
            }
            cold_ref("s2_cold", C2, 48, 80);
            reuse_run("s2_reuse", A2, C2, 48, 80);

            // Scenario 3: complete divergence (lcp=0) and explicit reset_kv_state().
            std::vector<int> A3 = slice(0, 64), E3 = slice(300, 364);
            if (E3[0] == A3[0]) E3[0] = (E3[0] + 1) % model.cfg.vocab;
            cold_ref("s3_cold", E3, 0, 64);
            reuse_run("s3_reuse", A3, E3, 0, 64);
            {
                std::vector<int> A3r = slice(0, 96);
                model.reset_kv_state();
                Cmd cmd(ctx);
                prefill_chunks(cmd, A3r, 0, (int)A3r.size());
                cmd.submit_wait();
                model.reset_kv_state(); // GPU idle: clears target+draft KV and history
                std::fprintf(stderr, "PREFIX_RESET history_len=%zu kv_vectors=%zu draft_vectors=%zu\n",
                             model.kv_token_history.size(), model.kv_k.size(), model.draft_kv_k.size());
                {
                    Cmd zcmd(ctx);
                    dump_kv(zcmd, base + "/s3_reset_zero_kv", (int)A3r.size());
                }
                Cmd ec(ctx);
                prefill_chunks(ec, E3, 0, (int)E3.size());
                auto log = model.lm_head_rows(ec, 0, (int)E3.size());
                ec.submit_wait();
                write_f32(base + "/s3_reset.logits", log);
                dump_kv(ec, base + "/s3_reset_kv", (int)E3.size());
                std::fprintf(stderr, "PREFIX_GATE_REUSE tag=s3_reset P=%zu rows=[0,%zu) history=%zu\n",
                             E3.size(), E3.size(), model.kv_token_history.size());
            }

            // Scenario 4: sliding-window (>512 tokens) prefix hit.
            std::vector<int> A4 = slice(0, 640), B4 = slice(0, 768);
            cold_ref("s4_cold", B4, 640, 128);
            reuse_run("s4_reuse", A4, B4, 640, 128);
            {
                auto p = model.prefix_reuse_plan(B4);
                print_plan("s4_exact_repeat", B4.size(), B4.size(), p);
            }

            // Scenario 5: draft KV invalidation on divergence (warm 160, diverge at 112, full 192).
            std::vector<int> A5 = slice(0, 160), C5 = slice(0, 112);
            {
                auto tail = slice(200, 280);
                if (tail[0] == A5[112]) tail[0] = (tail[0] + 1) % model.cfg.vocab;
                C5.insert(C5.end(), tail.begin(), tail.end());
            }
            cold_ref("s5_cold", C5, 112, 80);
            reuse_run("s5_reuse", A5, C5, 112, 80);

            std::printf("PREFIX_GATE_DONE %s\n", base.c_str());
            return 0;
        }

        if (!logits_out.empty() || !dump_dir.empty()) {
            if (tokens.empty()) {
                std::fprintf(stderr, "empty --tokens is not valid with --logits-out/--dump-dir\n");
                return 2;
            }
            auto t0 = std::chrono::steady_clock::now();
            Cmd cmd(ctx);
            int fwd_pos = pos0;
            int fwd_T = (int)tokens.size();
            int logit_rows = (int)tokens.size();
            if (prefix_reuse) {
                auto plan = model.prefix_reuse_plan(tokens);
                std::fprintf(stderr,
                             "PREFIX_REUSE_PLAN pos0=%d tokens=%zu prev_valid=%d reuse_pos=%d divergence=%d draft_kv_reset=%d exact_hit=%d\n",
                             pos0, tokens.size(), plan.prev_valid, plan.reuse_pos,
                             (int)plan.divergence, (int)plan.draft_kv_reset, (int)plan.exact_hit);
                fwd_pos = pos0 + plan.reuse_pos;
                fwd_T = (int)tokens.size() - plan.reuse_pos;
                logit_rows = fwd_T;
                if (fwd_T > 0)
                    model.forward(tokens.data() + plan.reuse_pos, fwd_T, fwd_pos, cmd);
            } else {
                model.forward(tokens.data(), (int)tokens.size(), pos0, cmd);
            }
            auto t1 = std::chrono::steady_clock::now();
            double secs = std::chrono::duration<double>(t1 - t0).count();
            std::fprintf(stderr, "forward(%.2f tok) took %.2fs\n", (double)fwd_T, secs);
            if (!logits_out.empty()) {
                if (logit_rows <= 0) {
                    std::fprintf(stderr, "--logits-out with --prefix-reuse exact hit has no newly computed rows\n");
                    return 2;
                }
                auto logits = model.lm_head_rows(cmd, 0, logit_rows);
                std::ofstream fo(logits_out, std::ios::binary);
                if (!fo.is_open()) {
                    std::fprintf(stderr, "cannot open --logits-out %s\n", logits_out.c_str());
                    return 1;
                }
                fo.write((const char*)logits.data(), (std::streamsize)(logits.size() * sizeof(float)));
                fo.flush();
                fo.close();
                if (!fo) {
                    std::fprintf(stderr, "failed writing --logits-out %s\n", logits_out.c_str());
                    return 1;
                }
                const float* last = logits.data() + (size_t)(logit_rows - 1) * model.cfg.vocab;
                std::vector<std::pair<float, int>> top;
                top.reserve(model.cfg.vocab);
                for (int v = 0; v < model.cfg.vocab; ++v) top.push_back({last[v], v});
                std::partial_sort(top.begin(), top.begin() + 5, top.end(), [](auto& a, auto& b) { return a.first > b.first; });
                std::printf("logits written %s (%zu values); last-pos top5:", logits_out.c_str(), logits.size());
                for (int k = 0; k < 5; ++k) std::printf(" %d(%.4f)", top[k].second, top[k].first);
                std::printf("\n");
            }
            cmd.submit_wait();
        }

        if (gen_n > 0) {
            if (tokens.empty()) {
                std::fprintf(stderr, "empty --tokens is not valid with --gen\n");
                return 2;
            }
            if ((uint64_t)pos0 + (uint64_t)tokens.size() + (uint64_t)gen_n > model.MAX_SEQ) {
                std::fprintf(stderr, "generation exceeds max_seq=%u\n", model.MAX_SEQ);
                return 2;
            }
            auto env_on = [](const char* name) {
                const char* e = std::getenv(name);
                return e && e[0] != '\0' && e[0] != '0';
            };
            const bool spec_no = env_on("IRIS_NO_DFLASH_SPEC");
            const bool spec_on = env_on("IRIS_DFLASH_SPEC") && !spec_no;
            const bool spec_trace = env_on("IRIS_DFLASH_SPEC_TRACE");
            bool staged_verify = false;
            if (env_on("IRIS_DFLASH_STAGED_VERIFY")) {
                if (!spec_on) std::fprintf(stderr, "IRIS_DFLASH_STAGED_VERIFY ignored without IRIS_DFLASH_SPEC\n");
                else if (env_on("IRIS_REF_ATTN") || env_on("IRIS_REF_DECODE_ATTN") || env_on("IRIS_NO_VERIFY_DECODE_ATTN")) {
                    std::fprintf(stderr, "IRIS_DFLASH_STAGED_VERIFY requires decode-exact verify config\n");
                    return 2;
                } else staged_verify = true;
            }
            bool staged_auto = false;
            if (env_on("IRIS_DFLASH_STAGED_AUTO")) {
                if (staged_verify) std::fprintf(stderr, "IRIS_DFLASH_STAGED_AUTO ignored with explicit IRIS_DFLASH_STAGED_VERIFY=1\n");
                else if (!spec_on) std::fprintf(stderr, "IRIS_DFLASH_STAGED_AUTO ignored without IRIS_DFLASH_SPEC\n");
                else if (env_on("IRIS_REF_ATTN") || env_on("IRIS_REF_DECODE_ATTN") || env_on("IRIS_NO_VERIFY_DECODE_ATTN")) {
                    std::fprintf(stderr, "IRIS_DFLASH_STAGED_AUTO requires decode-exact verify config\n");
                    return 2;
                } else staged_auto = true;
            }
            if (staged_verify) std::fprintf(stderr, "STAGED_VERIFY=1\n");
            if (staged_auto) std::fprintf(stderr, "STAGED_AUTO=1\n");
            if (spec_on) {
                if (!model.draft) {
                    std::fprintf(stderr, "IRIS_DFLASH_SPEC requires IRIS_DFLASH=1 and draft container\n");
                    return 2;
                }
                if (env_on("IRIS_NO_DFLASH_BLOCK")) {
                    std::fprintf(stderr, "IRIS_DFLASH_SPEC conflicts with IRIS_NO_DFLASH_BLOCK\n");
                    return 2;
                }
                if (env_on("IRIS_D3_PERF_ASSERT") && (env_on("IRIS_REF_ATTN") || env_on("IRIS_REF_DECODE_ATTN") || env_on("IRIS_NO_VERIFY_DECODE_ATTN"))) {
                    std::fprintf(stderr, "IRIS_D3_PERF_ASSERT requires decode-exact verify config\n");
                    return 2;
                }
            }
            if (spec_on || env_on("IRIS_DFLASH")) {
                const char* vpath = (env_on("IRIS_REF_ATTN") || env_on("IRIS_REF_DECODE_ATTN")) ? "reference" :
                                    (env_on("IRIS_NO_VERIFY_DECODE_ATTN") ? "fa2_fallback" : "decode_exact");
                std::fprintf(stderr, "SPEC_VERIFY_PATH=%s\n", vpath);
            }
            auto is_eos = [&](int tok) {
                if (model.cfg.eos_ids.empty()) return tok == 1 || tok == 106;
                for (int e : model.cfg.eos_ids) if (e == tok) return true;
                return false;
            };
            auto argmax_row = [&](const float* row, int V) {
                int best = 0; float bv = row[0];
                for (int v = 1; v < V; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
                return best;
            };
            Cmd cmd(ctx);
            auto t0 = std::chrono::steady_clock::now();
            model.forward(tokens.data(), (int)tokens.size(), pos0, cmd);
            std::vector<int> all = tokens;
            int pos = pos0 + (int)tokens.size();
            int rowT = (int)tokens.size();
            if (!spec_on) {
                for (int step = 0; step < gen_n; ++step) {
                    auto logits = model.lm_head_rows(cmd, rowT - 1, 1);
                    int best = argmax_row(logits.data(), model.cfg.vocab);
                    all.push_back(best);
                    if (!ignore_eos && is_eos(best)) break;
                    if (step + 1 < gen_n) {
                        model.forward(&best, 1, pos, cmd);
                        pos += 1;
                        rowT = 1;
                    }
                }
            } else {
                // greedy DFlash speculative loop
                int P = (int)tokens.size();
                int nmax = parse_env_int("IRIS_DFLASH_SPEC_NMAX", 4, INT_MIN, INT_MAX);
                int nmax_cap = std::min(model.draft->block_size - 1, std::max(0, (int)model.MAX_T - 1));
                if (nmax < 0) nmax = 0;
                if (nmax > nmax_cap) nmax = nmax_cap;
                const bool clamp_block = env_on("IRIS_DFLASH_CLAMP_BLOCK");
                int block_T = model.draft->block_size;
                int nmax_use = nmax;
                if (clamp_block) {
                    block_T = dflash_block_T(block_T, nmax);
                    if (nmax_use > block_T - 1) nmax_use = block_T - 1;
                    std::fprintf(stderr, "DFLASH_CLAMP_BLOCK=1 draft_block_T=%d nmax=%d\n", block_T, nmax_use);
                }
                DflashAdaptState adapt = dflash_adapt_init(nmax);
                double pmin = parse_env_double("IRIS_DFLASH_PMIN", 0.0);
                int max_head = clamp_block ? block_T : model.draft->block_size;
                if ((uint64_t)pos0 + (uint64_t)P + (uint64_t)gen_n + (uint64_t)max_head + 1ull > model.MAX_SEQ) {
                    std::fprintf(stderr, "spec generation exceeds max_seq=%u (need headroom %d)\n", model.MAX_SEQ, max_head + 1);
                    return 2;
                }
                // opt-in fast cycle: GPU argmax + nmax-clamped draft lm_head (default OFF).
                // Falls back to the host logits path when pmin needs full rows or a
                // debug logits dump env is active.
                bool fast_cycle = false;
                if (env_on("IRIS_DFLASH_FAST_CYCLE")) {
                    if (pmin > 0.0) std::fprintf(stderr, "IRIS_DFLASH_FAST_CYCLE ignored with IRIS_DFLASH_PMIN>0 (needs host logits)\n");
                    else if (!model.dump_dir.empty() || env_on("IRIS_DUMP_DECODE_LOGITS"))
                        std::fprintf(stderr, "IRIS_DFLASH_FAST_CYCLE ignored with debug logits dump active\n");
                    else if (model.p_argmax.pipe == VK_NULL_HANDLE)
                        std::fprintf(stderr, "IRIS_DFLASH_FAST_CYCLE ignored: argmax_rows pipeline unavailable\n");
                    else { fast_cycle = true; std::fprintf(stderr, "FAST_CYCLE=1\n"); }
                }
                // optional forced draft rounds for rollback tests: IRIS_SPEC_FORCE_ROUNDS="a,b;c;..." (empty field normal)
                std::vector<std::vector<int>> forced;
                if (const char* fr = std::getenv("IRIS_SPEC_FORCE_ROUNDS")) {
                    std::string sfr(fr);
                    size_t p0 = 0;
                    while (p0 <= sfr.size()) {
                        size_t sep = sfr.find(';', p0);
                        std::string part = sfr.substr(p0, sep == std::string::npos ? std::string::npos : sep - p0);
                        std::vector<int> ids;
                        size_t idx = 0;
                        while (idx < part.size()) {
                            size_t q = part.find(',', idx);
                            std::string tok = part.substr(idx, q == std::string::npos ? std::string::npos : q - idx);
                            if (!tok.empty()) ids.push_back((int)parse_ll_strict(tok, "IRIS_SPEC_FORCE_ROUNDS", 0, model.cfg.vocab - 1));
                            if (q == std::string::npos) break;
                            idx = q + 1;
                        }
                        forced.push_back(ids);
                        if (sep == std::string::npos) break;
                        p0 = sep + 1;
                    }
                }
                auto prompt_logits = model.lm_head_rows(cmd, (int)tokens.size() - 1, 1);
                int id_last = argmax_row(prompt_logits.data(), model.cfg.vocab);
                std::vector<int> out;
                out.push_back(id_last);
                all.push_back(id_last);
                int cur_pos = pos0 + P;
                int cycles = 0, drafted_total = 0, accepted_total = 0;
                std::vector<int> hist(model.draft->block_size + 2, 0);
                std::vector<int> sel_hist; // accepted counts of the last completed spec cycles (per generation)
                int staged_cycles = 0;
                double draft_ms = 0, verify_ms = 0;
                bool stopped = (!ignore_eos && is_eos(id_last)) || (int)out.size() >= gen_n;
                int force_idx = 0;
                while (!stopped && (int)out.size() < gen_n) {
                    // per-cycle draft width: adaptive (causal, from last cycle's
                    // acceptance) or static nmax; block_T tracks nmax_use when clamped
                    dflash_cycle_dims(adapt, model.draft->block_size, nmax, clamp_block, nmax_use, block_T);
                    // causal staged/batch verify selection: staged iff last 3 completed cycles all accepted<=1
                    const bool use_staged = staged_verify || (staged_auto &&
                        (int)sel_hist.size() >= 3 && sel_hist[sel_hist.size() - 3] <= 1 &&
                        sel_hist[sel_hist.size() - 2] <= 1 && sel_hist[sel_hist.size() - 1] <= 1);
                    auto c0 = std::chrono::steady_clock::now();
                    std::vector<int> drafts;
                    bool use_forced = false;
                    if (force_idx < (int)forced.size() && !forced[force_idx].empty()) {
                        drafts = forced[force_idx];
                        if ((int)drafts.size() > nmax_use) drafts.resize(nmax_use);
                        use_forced = true;
                    }
                    force_idx++;
                    if (!use_forced) {
                        if (fast_cycle) {
                            // draft transformer (mask/KV) identical to the full block;
                            // lm_head only for the nmax needed rows, argmax on GPU.
                            model.draft_block_forward_nolh(cmd, id_last, block_T, cur_pos);
                            if (nmax_use > 0) {
                                auto dam = model.argmax_rows_from(cmd, model.b_draft_out, 1, nmax_use, false);
                                for (const auto& a : dam) drafts.push_back(a.id);
                            }
                        } else {
                            auto dlog = model.draft_block_forward(cmd, id_last, block_T, cur_pos);
                            for (int r = 1; r <= nmax_use; ++r) {
                                const float* row = &dlog[(size_t)r * model.cfg.vocab];
                                int id = argmax_row(row, model.cfg.vocab);
                                if (pmin > 0.0) {
                                    float mx = row[0];
                                    for (int v = 1; v < model.cfg.vocab; ++v) if (row[v] > mx) mx = row[v];
                                    double sum = 0.0;
                                    for (int v = 0; v < model.cfg.vocab; ++v) sum += std::exp((double)row[v] - (double)mx);
                                    double p = 1.0 / sum;
                                    if (p < pmin) break;
                                }
                                drafts.push_back(id);
                            }
                        }
                    }
                    auto c1 = std::chrono::steady_clock::now();
                    int m = (int)drafts.size();
                    std::vector<int> accepted_drafts;
                    int bonus = -1;
                    if (!use_staged) {
                        std::vector<int> vtoks;
                        vtoks.push_back(id_last);
                        for (int d : drafts) vtoks.push_back(d);
                        model.forward(vtoks.data(), m + 1, cur_pos, cmd, false, true);
                        if (fast_cycle) {
                            auto vid = model.argmax_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                            int i = 0;
                            for (; i < m; ++i) {
                                int pred = vid[(size_t)i].id;
                                if (pred == drafts[i]) accepted_drafts.push_back(drafts[i]);
                                else { bonus = pred; break; }
                            }
                            if (bonus < 0) bonus = vid[(size_t)m].id;
                        } else {
                            auto vlog = model.lm_head_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                            int i = 0;
                            for (; i < m; ++i) {
                                int pred = argmax_row(&vlog[(size_t)i * model.cfg.vocab], model.cfg.vocab);
                                if (pred == drafts[i]) accepted_drafts.push_back(drafts[i]);
                                else { bonus = pred; break; }
                            }
                            if (bonus < 0) bonus = argmax_row(&vlog[(size_t)m * model.cfg.vocab], model.cfg.vocab);
                        }
                    } else {
                        bool all_acc = true;
                        for (int i = 0; i < m; ++i) {
                            int tok = (i == 0 ? id_last : drafts[i - 1]);
                            model.forward(&tok, 1, cur_pos + i, cmd, false, true);
                            model.draft_inject_features(cmd, 1, cur_pos + i, 0);
                            int pred;
                            if (fast_cycle) pred = model.argmax_rows_from(cmd, model.b_y, 0, 1, true, true)[0].id;
                            else pred = argmax_row(model.lm_head_rows_from(cmd, model.b_y, 0, 1, true, true).data(), model.cfg.vocab);
                            if (pred == drafts[i]) accepted_drafts.push_back(drafts[i]);
                            else { bonus = pred; all_acc = false; break; }
                        }
                        if (m == 0 || all_acc) {
                            int tok = (m == 0 ? id_last : drafts[m - 1]);
                            int pos = cur_pos + (m == 0 ? 0 : m);
                            model.forward(&tok, 1, pos, cmd, false, true);
                            model.draft_inject_features(cmd, 1, pos, 0);
                            if (fast_cycle) bonus = model.argmax_rows_from(cmd, model.b_y, 0, 1, true, true)[0].id;
                            else bonus = argmax_row(model.lm_head_rows_from(cmd, model.b_y, 0, 1, true, true).data(), model.cfg.vocab);
                        }
                    }
                    auto c2 = std::chrono::steady_clock::now();
                    draft_ms += std::chrono::duration<double, std::milli>(c1 - c0).count();
                    verify_ms += std::chrono::duration<double, std::milli>(c2 - c1).count();
                    cycles++;
                    drafted_total += m;
                    accepted_total += (int)accepted_drafts.size();
                    hist[(int)accepted_drafts.size()]++;
                    sel_hist.push_back((int)accepted_drafts.size());
                    if ((int)sel_hist.size() > 3) sel_hist.erase(sel_hist.begin());
                    if (use_staged) staged_cycles++;
                    dflash_adapt_step(adapt, (int)accepted_drafts.size(), nmax, nmax_use);
                    if (spec_trace) {
                        double cd = std::chrono::duration<double, std::milli>(c1 - c0).count();
                        double cv = std::chrono::duration<double, std::milli>(c2 - c1).count();
                        double ct = std::chrono::duration<double, std::milli>(c2 - c0).count();
                        std::fprintf(stderr, "SEL_TRACE cycle=%d accepted=%d drafted=%d nmax=%d forced=%d staged=%d c_draft_ms=%.3f c_verify_ms=%.3f c_total_ms=%.3f\n",
                                     cycles - 1, (int)accepted_drafts.size(), m, nmax, use_forced ? 1 : 0, use_staged ? 1 : 0, cd, cv, ct);
                        std::fflush(stderr);
                    }
                    bool stop_cycle = false;
                    for (int tok : accepted_drafts) {
                        if ((int)out.size() >= gen_n) { stop_cycle = true; break; }
                        out.push_back(tok); all.push_back(tok);
                        if (!ignore_eos && is_eos(tok)) { stop_cycle = true; break; }
                    }
                    if (!stop_cycle && (int)out.size() < gen_n) {
                        out.push_back(bonus); all.push_back(bonus);
                        if (!ignore_eos && is_eos(bonus)) stop_cycle = true;
                    }
                    int Tacc = (int)accepted_drafts.size() + 1;
                    if (!use_staged) {
                        if (batch_inject && Tacc > 0) model.draft_inject_features(cmd, Tacc, cur_pos, 0);
                        else for (int r = 0; r < Tacc; ++r) model.draft_inject_features(cmd, 1, cur_pos + r, r);
                    }
                    cur_pos += Tacc;
                    id_last = bonus;
                    if (stop_cycle || (int)out.size() >= gen_n) break;
                }
                cmd.submit_wait();
                auto t1 = std::chrono::steady_clock::now();
                double secs = std::chrono::duration<double>(t1 - t0).count();
                int actual = (int)(all.size() - tokens.size());
                std::printf("generated %d tokens in %.2fs (%.1f tok/s):", actual, secs, actual / std::max(1e-9, secs));
                for (size_t i = tokens.size(); i < all.size(); ++i) std::printf(" %d", all[i]);
                std::printf("\n");
                double tau = cycles ? (1.0 + (double)accepted_total / (double)cycles) : 0.0;
                std::fprintf(stderr, "SPEC_STATS cycles=%d drafted=%d accepted_drafts=%d tau=%.3f draft_ms=%.1f verify_ms=%.1f total_ms=%.1f hist=",
                             cycles, drafted_total, accepted_total, tau, draft_ms, verify_ms, secs * 1000.0);
                for (size_t k = 0; k < hist.size(); ++k) std::fprintf(stderr, "%s%d", k ? "," : "", hist[k]);
                std::fprintf(stderr, "\n");
                if (staged_auto) {
                    std::fprintf(stderr, "STAGED_AUTO_SUMMARY cycles=%d staged=%d batch=%d\n", cycles, staged_cycles, cycles - staged_cycles);
                    std::fflush(stderr);
                }
                if (const char* kd = std::getenv("IRIS_D3_DUMP_KV")) {
                    if (kd[0]) {
                        std::string kdir(kd);
                        model.debug_dump_target_kv(cmd, kdir, cur_pos);
                        model.debug_dump_draft_kv(cmd, kdir, cur_pos);
                    }
                }
                return 0;
            }
            cmd.submit_wait();
            if (const char* kd = std::getenv("IRIS_D3_DUMP_KV")) {
                if (kd[0]) {
                    model.debug_dump_target_kv(cmd, kd, pos);
                    model.debug_dump_draft_kv(cmd, kd, pos);
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double secs = std::chrono::duration<double>(t1 - t0).count();
            int actual = (int)(all.size() - tokens.size());
            std::printf("generated %d tokens in %.2fs (%.1f tok/s):", actual, secs, actual / std::max(1e-9, secs));
            for (size_t i = tokens.size(); i < all.size(); ++i) std::printf(" %d", all[i]);
            std::printf("\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
