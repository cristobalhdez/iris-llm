#pragma once
#include "vk.hpp"
#include "iris_format.hpp"
#include "json.hpp"
#include "draft.hpp"
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <functional>

namespace iris {

struct Cfg {
    int hidden = 2560;
    int n_layers = 42;
    std::vector<int> eos_ids;
    int n_heads = 8;
    int n_kv = 2;
    int head_dim_sliding = 256;
    int head_dim_full = 512;
    int sliding_window = 512;
    int vocab = 262144;
    int ple_dim = 256;
    int intermediate = 10240;
    float rms_eps = 1e-6f;
    float softcap = 30.0f;
    int n_kv_shared = 18;
    int first_shared = 24;
    float rope_theta_sliding = 10000.0f;
    float rope_theta_full = 1000000.0f;
    float partial_rotary = 0.25f;
    std::vector<int> layer_types; // 0 = sliding, 1 = full
    std::vector<int> kv_src;      // -1 if own KV, else source layer index
};

struct LayerW {
    VkBuf *attn_norm = nullptr;
    VkBuf *post_attn_norm = nullptr;
    VkBuf *pre_ff_norm = nullptr;
    VkBuf *post_ff_norm = nullptr;
    VkBuf *layer_scalar_buf = nullptr;
    VkBuf *q_proj = nullptr;
    VkBuf *q_norm = nullptr;
    VkBuf *o_proj = nullptr;
    VkBuf *k_proj = nullptr;
    VkBuf *k_norm = nullptr;
    VkBuf *v_proj = nullptr;
    VkBuf *gate = nullptr;
    VkBuf *up = nullptr;
    VkBuf *down = nullptr;
    VkBuf *down_T = nullptr; // IRIS_SPARSE_DOWN_GATE: column-transposed exact Q4
    VkBuf *ple_gate = nullptr;
    VkBuf *ple_proj = nullptr;
    VkBuf *ple_post_norm = nullptr;
    float layer_scalar = 1.0f;
    int D = 256;
};

struct TopW {
    VkBuf *embed = nullptr;         // tied lm head
    VkBuf *ple_embed = nullptr;     // embed_tokens_per_layer [vocab, 42*256]
    VkBuf *ple_model_proj = nullptr; // f32
    VkBuf *ple_proj_norm = nullptr;  // [256]
    VkBuf *norm = nullptr;           // final norm
};

class Model {
public:
    VkCtx* ctx = nullptr;
    Cfg cfg;
    uint32_t MAX_T = 512;
    uint32_t MAX_SEQ = 1024;
    int kv_slots = 1;      // IRIS_SERVE_MICROBATCH: KV arena slots (B). 1 = legacy single-slot.
    static constexpr uint32_t LM_CHUNK = 16;

    std::unordered_map<std::string, VkBuf> weights;
    uint64_t q4_ct_scalar_t=0,q4_ct_base_t=0,q4_ct_pf_t=0,q4_ct_bm128_t=0,q4_ct_bm64_t=0,q4_ct_embed_t=0;
    uint64_t q4_ct_bm64_bn128_t=0;
    uint64_t q4_ct_bm128_bk32_t=0; // IRIS_USE_Q4_WMMA_BK32 tiled BM128 route
    uint64_t q4_ct_bm128_bk64_t=0; // IRIS_USE_Q4_WMMA_BK64 tiled BM128 route
    uint64_t q4_ct_scalar_r=0,q4_ct_base_r=0,q4_ct_pf_r=0,q4_ct_tbatch_r=0,q4_ct_bn128_r=0,q4_ct_bm128_r=0,q4_ct_bm64_r=0,q4_ct_embed_r=0;
    uint64_t q4_ct_bm128_bk32_r=0; // IRIS_USE_Q4_WMMA_BK32 rowmajor BM128 route
    uint64_t q4_ct_bm128_bk64_r=0; // IRIS_USE_Q4_WMMA_BK64 rowmajor BM128 route
    uint64_t q4_ct_sparse_up=0;    // IRIS_SPARSE_UP_GATE: matmul_q4_sparse_up T=1 w.up dispatches
    uint64_t q4_ct_gate_up_sparse=0; // IRIS_MLP_GATE_UP_FUSED: matmul_q4_gate_up_sparse T=1 dispatches
    uint64_t q4_ct_sparse_down=0;    // IRIS_SPARSE_DOWN_GATE: matmul_q4_sparse_down T=1 dispatches
    uint64_t q3_ct_decode=0;        // IRIS_FWHT_Q3: matmul_q3 T=1..T decode/prefill dispatches
    uint64_t sparse_up_skips=0, sparse_up_waves=0; // shader-side atomic skip stats
    std::string q4_run_label="run";
    std::string dump_dir; // if non-empty, dump intermediate tensors there
    int dump_layer = 0;
    bool ref_attn = false;
    bool ref_dec_attn = false;
    bool fa2_online = false;
    bool fa2_online_v2 = false; // IRIS_FA2_ONLINE_V2: register-O rescale + Q-register preload online FA2
    bool fa2_online_v3 = false; // IRIS_FA2_ONLINE_V3: Br=32 (2 query M16 tiles/WG, 2x KV DRAM reuse)
    bool fa2_online_v4 = false; // IRIS_FA2_ONLINE_V4: fused 4-barrier softmax + K/V register prefetch (bit-identical to V3)
    bool fa2_online_v5 = false; // IRIS_FA2_ONLINE_V5: Br=64 (16 tokens/WG, WG=512, 2x KV reuse) online FA2 (bit-identical to V3/V4)
    bool fuse_norm_add = false;
    bool fuse_preattn_quant = false; // IRIS_FUSE_PREATTN_QUANT: fused pre-attn rmsnorm+Q4 quantize + write_yn skip
    bool fuse_interlayer = false; // IRIS_FUSE_INTERLAYER: ple_post_norm+scale+next-layer pre-attn norm/Q4 quantize fused
    bool fuse_qkv_norm_rope = false; // IRIS_FUSE_QKV_NORM_ROPE: fused QKV rmsnorm+rope(+KV f16 store)
    bool qkv_norm_rope_ok = false;
    bool fuse_postff_ple = false; // IRIS_FUSE_POSTFF_PLE: fused post_ff rmsnorm_add+Q4 quantize for ple_gate
    bool fuse_gate_up_gelu = false; // IRIS_FUSE_GATE_UP_GELU: fused prefill gate+up Q4 WMMA + GELU multiply (opt-in, default OFF)
    bool sparse_up_gate = false;    // IRIS_SPARSE_UP_GATE: gate-predicated sparse-UP T=1 decode GEMV (opt-in, default OFF)
    bool gate_up_fused = false;     // IRIS_MLP_GATE_UP_FUSED: fused T=1 gate+sparse-up decode GEMV, no gate->up barrier (opt-in, default OFF)
    bool sparse_down_gate = false;  // IRIS_SPARSE_DOWN_GATE: column-transposed sparse w.down_T T=1 decode GEMV (opt-in, default OFF)
    bool fwht_q3 = false;           // IRIS_FWHT_Q3: opt-in FWHT-rotated Q3_AFFINE_G128 MLP gate/up decode (default OFF, fail-closed)
    bool sparse_down_stats_on = false;
    float sparse_down_eps = 0.0f;
    int q8_verify_mode = 1; // IRIS_Q8_VERIFY_MODE: 0=scalar, 1=wmma16 (default), 2=tbatch
    bool sparse_up_stats_on = false; // IRIS_SPARSE_UP_STATS=1: enable GPU atomicAdd skip stats (default OFF — avoids hot-path contention)
    float sparse_up_eps = 0.0f;     // IRIS_SPARSE_UP_EPS: approx |gelu(gate)| <= eps threshold (0 = exact bit-exact mode)
    bool rmsnorm_add_quant_q4_ok = false;
    uint32_t q4_bk32_swizzle = 0u; // IRIS_Q4_BK32_SWIZZLE / IRIS_Q4_SWIZZLE: L2 M-grouped group_n (0=off, 1=>6, >=2=n)
    bool q4_swizzle_auto = false;  // IRIS_Q4_SWIZZLE=auto: size group_n per IN to fit <=1.5 MiB in 2 MiB L2
    bool prefill_kv_share_elide = false; // IRIS_PREFILL_KV_SHARE_ELIDE=1: exact causal-cone elision in shared-KV layers
    bool prefill_l23_cut = false;        // IRIS_PREFILL_L23_CUT=1: E1 compact layer first_shared-1 right after KV write (default OFF)
    bool prefill_dflash_approx_tap36 = false; // IRIS_PREFILL_DFLASH_APPROX_TAP36=1: H6 target-lossless DFlash proxy tap>first_shared (default OFF)
    bool prefix_lazy_draft_kv = false;   // IRIS_PREFIX_LAZY_DRAFT_KV=1: E5 track valid [lo,hi) draft_kv range so SWA pruning stays sound with --prefix-reuse (default OFF)
    bool q4_lds_ring = false;            // IRIS_Q4_LDS_RING=1: E2 2-stage 30.7 KB LDS ring for bk64 & gate_up_gelu (default OFF)
    bool q8_wmma_fast_scale = false;     // IRIS_Q8_WMMA_FAST_SCALE=1: E3b scale-only fast path in matmul_q8_wmma (default OFF)
    bool q8_verify_fast = false;         // IRIS_Q8_VERIFY_FAST=1: prefetched Q8 WMMA16 (T=1..16) + sibling overlap + Q8 norm/interlayer fusion (default OFF)
    bool verify_fuse = false;            // IRIS_VERIFY_FUSE=1 (or implied by IRIS_Q8_VERIFY_FAST=1): keep bit-exact norm/quant/QKV fusions active on verify (T<=16)
    bool gpu_spec_sample = false;        // IRIS_GPU_SPEC_SAMPLE=1: opt-in fused GPU softcap + truncated-softmax rejection sampler (default OFF, fail-closed)
    bool gpu_spec_fast_stats = false;    // IRIS_GPU_SPEC_FAST_STATS=1: opt-in 2-pass multi-WG bucket top-K spec_row_stats_v2 (default OFF, requires IRIS_GPU_SPEC_SAMPLE=1)
    bool gpu_spec_fast_stats_ok = false; // spec_row_stats_v2 + finalize selftest status
    bool draft_q4 = false;               // IRIS_DRAFT_Q4=1: opt-in Q4_AFFINE_G128 draft weight loading & dispatch (default OFF)
    bool silu_mul_quant_q4_ok = false;   // silu_mul_quant_q4 selftest status
    bool fuse_gate_up_l2_quant = false;  // IRIS_FUSE_GATE_UP_L2_QUANT=1: E4 L2 last-arriver quantize inside gate_up_gelu_ring (default OFF)
    bool fuse_verify_gate_up = false;    // IRIS_FUSE_VERIFY_GATE_UP=1: opt-in BM=16 BN=32 fused gate+up+gelu_l2q verify + BN=32 w.down (default OFF)
    bool fuzzy_prefix_enabled = false; // IRIS_SERVE_FUZZY_PREFIX=1: H8 opt-in controlled-approx 2-segment differential KV reuse (reuses shifted KV in [r_end, s_end) incl. full-attn & draft_kv; default OFF)
    int fuzzy_prefix_halo = 512;       // IRIS_SERVE_FUZZY_HALO: post-edit recompute halo (default cfg.sliding_window; raise to 1024 for full DFlash window)
    int fuzzy_prefix_tail = 64;        // IRIS_SERVE_FUZZY_TAIL: minimum trailing tokens recomputed in Segment 2
    int fuzzy_prefix_min_saved = 256;  // IRIS_SERVE_FUZZY_MIN_SAVED: minimum net saved tokens to trigger fuzzy hit
    bool kv_rope_shift_ok = false;     // kv_rope_shift_f16 selftest status
    bool fast_draft_norm = false; // IRIS_DFLASH_FAST_DRAFT_NORM: in-place Q/K/V norm (also on under IRIS_FUSE_NORM_ADD)
    bool fast_barriers = false; // IRIS_FAST_BARRIERS: eliminate redundant sibling-dispatch barriers under dump_dir.empty()
    int prefill_flush_stride = 1; // IRIS_PREFILL_FLUSH_STRIDE (default 1 = flush every layer)
    bool verify_no_layer_flush = false; // skip per-layer flush for T<=16 (auto under IRIS_DFLASH_FAST_CYCLE=1)
    bool wmma_ok = false;
    bool ple_wmma_ok = false; // IRIS_PLE_WMMA=1: f16-input/fp32-acc WMMA selftest for top.ple_model_proj
    bool has_q4 = false;
    bool has_q3 = false;
    bool q4_ok = false;
    bool q4_wmma_ok = false;
    bool q4_wmma_bk32_ok = false;
    bool q4_wmma_bk64_ok = false;
    bool q4_wmma_bk64_ring_ok = false;
    bool q4_wmma64_ok = false;
    bool q4_gate_up_gelu_ok = false; // IRIS_FUSE_GATE_UP_GELU selftest
    bool q4_gate_up_gelu_ring_ok = false; // IRIS_Q4_LDS_RING=1 selftest
    bool q4_gate_up_gelu_l2q_ok = false; // IRIS_FUSE_GATE_UP_L2_QUANT=1 selftest
    bool q4_wmma16_pf_bn32_ok = false;   // IRIS_FUSE_VERIFY_GATE_UP=1 BN=32 w.down selftest
    bool q4_verify_gu_l2q_ok = false;    // IRIS_FUSE_VERIFY_GATE_UP=1 BM=16 BN=32 fused gate+up+gelu_l2q selftest
    bool q8_wmma_fast_scale_ok = false;  // IRIS_Q8_WMMA_FAST_SCALE=1 selftest
    bool f16_unpack_hw_ok = false;   // GPU 65,536-pattern unpackHalf2x16 == fp16_to_f32 selftest
    bool q4_wmma64_bn128_ok = false;
    bool q4_wmma16_ok = false;
    bool q4_wmma16_bn128_ok = false;
    bool q4_wmma16_pf_ok = false;
    bool q4_tbatch_ok = false;
    bool q4_scalar_tiled_ok = false;
    bool q4_wmma_tiled_ok = false;
    bool q4_wmma16_tiled_ok = false;
    bool q4_wmma16_pf_tiled_ok = false;
    bool q4_embed_tiled_ok = false;
    bool q4_tiled_pf_policy_auto = true;
    bool q8_tbatch_ok = false;
    bool q8_wmma16_ok = false;
    bool q8_wmma16_pf_ok = false;        // IRIS_Q8_VERIFY_FAST=1 matmul_q8_wmma16_pf selftest
    bool rmsnorm_quant_q8_ok = false;    // IRIS_Q8_VERIFY_FAST=1 rmsnorm_quant_q8 selftest
    bool add_scale_rmsnorm_quant_q8_ok = false; // IRIS_Q8_VERIFY_FAST=1 add_scale_rmsnorm_quant_q8 selftest
    bool argmax_margin_ok = false;       // argmax_rows top1-top2 margin selftest
    bool wmma16_lmhead = false; // route Q8 verify lm_head (cn 2..16) to p_matmul_q8_wmma16
    bool dec_attn_ok = false;
    bool batch_verify_attn = false;     // IRIS_BATCH_VERIFY_ATTN=1: single-KV-read batched split-K verify attn + draft_attn_d128_v2 (opt-in, default OFF)
    bool batch_verify_attn_ok = false;  // decode_attn_tbatch selftest status (bit-exact vs serial decode_attn + combine)
    bool batch_verify_attn_v2 = false;  // IRIS_BATCH_VERIFY_ATTN_V2=1: WG=512 single-KV-read D=512 verify attn + L2-resident max_splits=16 (opt-in, default OFF)
    bool batch_verify_attn_v2_ok = false; // decode_attn_tbatch_d512_v2 selftest status
    bool draft_attn_v2_ok = false;      // draft_attn_d128_v2 selftest status (bit-exact vs draft_attn_d128)
    bool dflash_enabled = false;
    std::unique_ptr<DraftModel> draft;
    TopW top;
    std::vector<LayerW> layers;

    Pipeline p_matmul_q8, p_matmul_q8t, p_matmul_q8_tiled, p_matmul_q8_wmma, p_matmul_q8_wmma_fast_scale, p_matmul_q8_wmma16, p_matmul_q8_wmma16_pf, p_matmul_f32, p_matmul_f32_tiled, p_matmul_f32_wmma_f16, p_matmul_f32_tbatch, p_rmsnorm, p_embed, p_embed_q4, p_rope;
    Pipeline p_attn_scores, p_softmax, p_attn_value, p_dec_attn_d256, p_dec_attn_d512, p_dec_attn_combine;
    Pipeline p_dec_attn_tbatch_d256, p_dec_attn_tbatch_d512, p_dec_attn_tbatch_d512_v2, p_dec_attn_combine_tbatch;
    Pipeline p_fa2_d256, p_fa2_d512;
    Pipeline p_fa2_d256_online, p_fa2_d512_online;
    Pipeline p_fa2_d256_online_v2, p_fa2_d512_online_v2;
    Pipeline p_fa2_d256_online_v3, p_fa2_d512_online_v3;
    Pipeline p_fa2_d256_online_v4, p_fa2_d512_online_v4;
    Pipeline p_fa2_d256_online_v5, p_fa2_d512_online_v5;
    Pipeline p_gelu_mul, p_gelu_mul_ple, p_gelu_mul_quant_q8, p_gelu_mul_quant_q4, p_add_rmsnorm_quant_q8, p_add_rmsnorm_quant_q4, p_add_scale_rmsnorm_quant_q4, p_add_scale_rmsnorm_quant_q8, p_add, p_scale, p_ple_combine, p_softcap;
    Pipeline p_rmsnorm_add;
    Pipeline p_rmsnorm_quant_q4;
    Pipeline p_rmsnorm_quant_q8;
    Pipeline p_qkv_norm_rope_kv16;
    Pipeline p_kv_rope_shift_f16;
    Pipeline p_rmsnorm_add_quant_q4;
    Pipeline p_dflash_capture, p_draft_attn, p_draft_attn_d128_v2, p_silu_mul_quant_q8, p_silu_mul_quant_q4;
    Pipeline p_gather_cols;
    Pipeline p_q4_side_apply;
    Pipeline p_argmax;
    Pipeline p_spec_row_stats, p_spec_row_stats_v2, p_spec_row_stats_v2_finalize, p_spec_reject; // IRIS_GPU_SPEC_SAMPLE=1 (opt-in, default OFF)
    Pipeline p_rope_rows, p_kv_store_rows; // micro-batch per-row pos RoPE + KV arena store
    Pipeline p_quant_q8, p_quant_q4_act, p_fwht_quant_q4_act, p_fwht_rt, p_matmul_q3, p_matmul_q4, p_matmul_q4_sparse_up, p_matmul_q4_gate_up_sparse, p_gelu_mul_compact, p_matmul_q4_sparse_down, p_matmul_q4_wmma, p_matmul_q4_wmma_bk32, p_matmul_q4_wmma_bk64, p_matmul_q4_wmma_bk64_ring, p_matmul_q4_wmma_gate_up_gelu, p_matmul_q4_wmma_gate_up_gelu_ring, p_matmul_q4_wmma_gate_up_gelu_l2q, p_matmul_q4_wmma64, p_matmul_q4_wmma64_bn128, p_matmul_q4_wmma16, p_matmul_q4_wmma16_bn128, p_matmul_q4_wmma16_pf, p_matmul_q4_wmma16_pf_bn32, p_matmul_q4_wmma16_gate_up_gelu_l2q, p_matmul_q4_tbatch, p_matmul_q8_tbatch, p_f32_to_f16;

    // activations
    VkBuf b_ids, b_x, b_tmp, b_tmp2, b_y;
    VkBuf b_q, b_k, b_v, b_attn, b_scores;
    VkBuf b_gate, b_up, b_mlp;
    VkBuf b_gu_l2q_cnt; // IRIS_FUSE_GATE_UP_L2_QUANT: per-(gm, c) 4-WG arrival counter (u32, self-reset)
    VkBuf b_sparse_up_stats; // IRIS_SPARSE_UP_GATE: [skipped_waves, owned_waves] u32 atomics
    VkBuf b_sd_mask, b_sparse_down_stats; // IRIS_SPARSE_DOWN_GATE (v2 ordered bitmask)
    VkBuf b_ple_token, b_ple_proj, b_ple_tmp, b_ple;
    VkBuf b_ple_gate, b_ple_gate2;
    VkBuf b_logits;
    VkBuf b_argmax; // argmax_rows output: LM_CHUNK * (u32 index, f32 max value) pairs
    // IRIS_GPU_SPEC_SAMPLE=1 scratch (allocated only when the flag is on)
    struct SpecLayout {
        uint32_t state_words = 0; // always at word 0
        uint32_t o_cand = 0;
        uint32_t o_qids = 0;
        uint32_t o_qp = 0;
        uint32_t o_qlen = 0;
        uint32_t o_tie = 0;
        uint32_t o_hist = 0;
        uint32_t o_bucket = 0;
        uint32_t o_keys = 0;
        uint32_t total_words = 0;
    };
    SpecLayout spec_layout{};
    uint32_t spec_rows = 0;
    VkBuf b_spec_stats;  // row state + candidate keys + q distributions + radix keys
    VkBuf b_spec_out;    // 256 B host-coherent tiny output (draft rows + verify header)
    VkBuf b_spec_rng;    // 64 x double uniform01 draws (mapped tiny input)
    VkBuf b_spec_in;     // 16 x u32 draft ids (mapped tiny input)
    VkBuf b_gram_mask;   // [spec_rows, ceil(vocab/32)] allowed-token bitmask (mapped)
    VkBuf b_xq; // Q8-quantized activation scratch for matmul_q8
    VkBuf b_side_x, b_side_xq, b_side_y, b_side_dbg;
    bool no_q4_side = false;
    uint32_t side_max_k = 0;
    uint32_t side_max_out = 0;
    VkBuf b_xq4_data, b_xq4_meta; // Q4 G=128 activation split planes (data int8, meta u32)
    VkBuf b_fa2_scores; // FA2 QK-once score cache [MAX_T, NH, MAX_SEQ] f32
    VkBuf b_dec_o, b_dec_ml; // split-KV decode attention partials
    VkBuf b_gelu_table; // 65536 x u16 fp16 gelu table (ggml GGML_GELU_FP16 semantics)
    VkBuf b_dflash_feats; // [MAX_T, ntaps, hidden] f32 target layer-input taps // 65536 x u16 fp16 gelu table (ggml GGML_GELU_FP16 semantics)
    std::vector<VkBuf> kv_k, kv_v; // indexed by layer 0..first_shared-1 (others empty)
    std::vector<VkBuf> draft_kv_k, draft_kv_v; // DFlash draft KV cache [slot * n_layers + layer] f16 [MAX_SEQ, n_kv, head_dim]
    int draft_kv_slots = 1;
    VkBuf b_draft_inp, b_draft_norm, b_draft_kproj, b_draft_vproj, b_draft_k, b_draft_v, b_draft_fcin;
    VkBuf b_draft_ids, b_draft_x, b_draft_q, b_draft_qn, b_draft_knoise, b_draft_vnoise, b_draft_attn, b_draft_o, b_draft_gate, b_draft_up, b_draft_out;

    ~Model();
    void load(const std::string& iris_path, const std::string& shader_dir);
    void allocate_activations();

    // Runs prefill for T tokens starting at pos0 (KV cache must already hold [0..pos0)).
    // Produces normed final hidden states in b_y [T, hidden]. When commit_prefix is
    // false the caller must commit only the accepted prefix via prefix_commit()
    // (speculative verify calls compute a rejected suffix that must not enter
    // kv_token_history).
    // When prefill_tail_rows >= 0 and IRIS_PREFILL_KV_SHARE_ELIDE=1, shared-KV
    // layers (first_shared..n_layers-1) only evaluate the trailing rows needed for
    // final logits (0 on non-final chunks, 1 on final chunk) and DFlash taps.
    void forward(const int* tokens, int T, int pos0, Cmd& cmd, bool auto_inject_draft = true, bool verify_decode_attn = false, bool commit_prefix = true, int kv_slot = 0, const int* row_pos = nullptr, const int* row_slot = nullptr, int prefill_tail_rows = -1, int total_prompt_len = -1);
    void q8_gemm(Cmd& cmd, VkBuf& W, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y, float yscale, bool sync = true);
    void draft_inject_features(Cmd& cmd, int T, int pos0, int feat_row0 = 0, int kv_slot = 0);
    void q8_gemm_draft(Cmd& cmd, VkBuf& W, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y, bool prequant, bool sync = true);
    void draft_gemm(Cmd& cmd, VkBuf& W, uint32_t tin, uint32_t in, uint32_t out, VkBuf& Y, bool prequant, bool sync = true);
    // Result row of a GPU-side argmax over logits: greedy token id, max value, and optional top1-top2 margin.
    struct ArgmaxRow { int32_t id = 0; float val = 0.0f; float margin = 0.0f; };

    // Runs the draft transformer block (embed -> layers -> output norm) writing the
    // final hidden rows into b_draft_out WITHOUT the lm_head projection. The draft
    // transformer mask/KV behavior is identical to draft_block_forward.
    void draft_block_forward_nolh(Cmd& cmd, int id_last, int T, int pos0, int kv_slot = 0);
    std::vector<float> draft_block_forward(Cmd& cmd, int id_last, int T, int pos0, int kv_slot = 0);
    std::vector<float> lm_head_rows_from(Cmd& cmd, VkBuf& src, int start, int count, bool softcap, bool verify_scalar = false);
    // Computes one lm_head chunk of `cn` rows from `src` starting at row `start`
    // into b_logits (softcap applied when requested unless defer_softcap is true,
    // in which case the caller applies softcap itself inside spec_row_stats.comp).
    // Used by lm_head_rows_from and argmax_rows_from so both share the exact same
    // matmul routing.
    void lm_head_chunk(Cmd& cmd, VkBuf& src, int start, int cn, bool softcap, bool verify_scalar,
                       bool defer_softcap = false);
    // Like lm_head_rows_from but keeps the logits on the GPU and runs
    // argmax_rows.comp: returns `count` (token_id, max_value) rows, reading back
    // only count*8 bytes instead of count*vocab*4.
    std::vector<ArgmaxRow> argmax_rows_from(Cmd& cmd, VkBuf& src, int start, int count, bool softcap, bool verify_scalar = false,
                                            int mask_row0 = -1, int mask_words = 0, bool want_margin = false);

    // ---- Opt-in IRIS_GPU_SPEC_SAMPLE=1 fused GPU speculative sampler (default OFF) ----
    // GPU path requires 1 <= top_k <= 512 (<= vocab) and repeat_penalty == 1; any
    // other parameter combination fails closed to the existing CPU logits path.
    bool gpu_spec_eligible(int top_k, float repeat_penalty) const {
        return gpu_spec_sample && p_spec_row_stats.pipe != VK_NULL_HANDLE &&
               p_spec_reject.pipe != VK_NULL_HANDLE && top_k >= 1 && top_k <= 512 &&
               top_k <= cfg.vocab && repeat_penalty == 1.0f;
    }
    struct SpecDraftRow { int32_t id = -1; float q_d = 0.0f; float q_max = 0.0f; };
    struct SpecVerifyOut { int32_t accepted_count = 0; int32_t bonus = 0; uint32_t boundary_flag = 0; };
    // Run the 7-pass row stats over `rows` logits rows starting at b_logits row
    // logits_row0, optional fused softcap and optional grammar bitmask rows
    // starting at mask_row0, writing candidates to stats rows [0..rows).
    void spec_row_stats(Cmd& cmd, int rows, int logits_row0, int mask_row0, int mask_words,
                        bool use_mask, bool softcap, int top_k);
    // Draft mode: build q_i dists (stored in stats q region rows out_row0..),
    // sample draft ids with uploaded rng[rng_start + r]. Reads stats candidates
    // rows [0..rows). Writes tiny rows to b_spec_out at out_row0.
    void spec_draft_sample(Cmd& cmd, int rows, int top_k, float temp, float top_p, float min_p,
                           int rng_start, int out_row0);
    // Verify mode: rejection + residual/bonus over m drafts using stats candidate
    // rows [0..m] (m+1 target rows) and stored q dists rows [0..m). Draft tokens
    // must have been uploaded via spec_upload_drafts(). Writes header to b_spec_out.
    void spec_verify_sample(Cmd& cmd, int m, int top_k, float temp, float top_p, float min_p,
                            int rng_start);
    void spec_upload_rng(const double* u, int count);
    void spec_upload_drafts(const int32_t* ids, int count);
    void spec_upload_mask(const uint32_t* bits, int rows, int mask_words);
    void spec_read_out(uint32_t* dst, int nwords);
    void spec_read_q(int row, int n, int32_t* ids, float* p, uint32_t* len);
    static SpecLayout spec_layout_for(uint32_t vocab, uint32_t rows, bool fast_stats = false);
    bool selftest_spec_sample(bool use_v2 = false);

    // ---- Opt-in IRIS_DECODE_RING=1 two-slot decode command-buffer ring (default OFF) ----
    // Runs the plain T=1 greedy decode loop (GPU argmax) with two command-buffer slots
    // so CPU recording of token N+1 overlaps GPU execution of token N: the next forward's
    // b_ids upload is deferred until its slot is submitted (after the in-flight slot's
    // fence signals and its argmax token is read from host-coherent b_argmax), and a
    // slot's cb/descriptor pools are recycled only after its own fence has been waited.
    // `emit(tok)` is called for every generated token in order and returns false to stop
    // (EOS / stop flag). Returns false WITHOUT emitting anything when the ring cannot be
    // used safely (flag off, IRIS_PROFILE profiling, DFlash, microbatch, dump_dir, non
    // host-coherent b_ids/b_argmax, missing argmax pipeline), so the caller keeps the
    // legacy decode loop. `first_tok` is the prefill argmax token at position pos0.
    bool decode_ring_greedy(int32_t first_tok, int pos0, int kv_slot, int max_tokens,
                            const std::function<bool(int32_t)>& emit);
    // Set only while forward() records a transitionally-deferred ring slot: skips the
    // 4-byte b_ids memcpy (the ring patches b_ids right before submit, after the previous
    // slot's fence, so the host never races the device read of b_ids).
    bool ring_defer_ids = false;
    bool decode_ring_logged = false;
    bool decode_ring_fallback_logged = false;
    // Clears/memsets all four KV vectors (target K/V + draft K/V) and the cached
    // exact-token history. Target vectors only exist for layers 0..first_shared-1
    // (kv_src aliasing layers 24..41 own no storage and are never double-reset).
    void reset_kv_state();
    // Full reset of the DFlash draft KV vectors only.
    void reset_draft_kv_state();
    // Tail-only reset of the DFlash draft KV vectors for one slot starting at start_pos.
    void reset_draft_kv_from(int start_pos, int kv_slot = 0);

    // ---- Prefix-KV reuse core (single-request, exact-token, position-stable) ----
    // kv_token_history = exact token ids whose target KV is valid at positions
    // [0, size). Slots are never compacted: the sliding window only bounds reads
    // (kvlo/kend) in forward(), so cached prefix slots stay at absolute positions.
    std::vector<int> kv_token_history;
    bool prefix_reuse_enabled = false; // opt-in only (--prefix-reuse / gate harness)
    // E5 (IRIS_PREFIX_LAZY_DRAFT_KV=1): per-draft-slot valid half-open interval [lo, hi).
    std::vector<int> draft_kv_valid_lo;
    std::vector<int> draft_kv_valid_hi;
    void draft_kv_mark_written(int dslot, int w_lo, int w_hi);
    void draft_kv_mark_pruned(int dslot, int p_lo, int p_hi);

    // ---- Multi-slot LRU prefix-KV pool (opt-in IRIS_SERVE_PREFIX_SLOTS=N, serve-only) ----
    // prefix_pool_slots == 1 keeps the legacy single linear kv_token_history
    // path byte-for-byte (iris-run is untouched). >1 partitions the existing
    // kv_k/kv_v arenas (MAX_SEQ * kv_slots) into one prefix slot per kv_slot.
    int prefix_pool_slots = 1;
    struct PrefixSlotState {
        std::vector<int> tokens;  // exact token ids valid in this slot at [0, size)
        uint64_t last_used = 0;   // LRU clock stamp (0 = never used)
    };
    std::vector<PrefixSlotState> prefix_slots_meta;
    uint64_t prefix_slot_clock = 0;
    int prefix_active_slot = -1; // slot of the previous request (draft-KV owner)
    struct PrefixSlotPlan {
        int slot = 0;             // selected KV slot (= kv_slot for forward())
        int reuse_pos = 0;        // LCP reused from that slot's target KV
        int prev_valid = 0;       // cached token count in that slot before plan
        bool divergence = false;  // cached tail discarded in selected slot
        bool exact_hit = false;   // whole request already cached in selected slot
        bool draft_kv_reset = false;
        bool switched_slot = false; // selected slot != previous request slot
        bool evicted = false;     // LRU victim (non-empty history) replaced on miss
        int evicted_valid = 0;
        bool fuzzy_hit = false;   // H8 2-segment differential KV reuse active
        int fuzzy_r_end = 0;      // Segment 1 end: recompute [reuse_pos, fuzzy_r_end)
        int fuzzy_s_end = 0;      // Reused block end: reuse [fuzzy_r_end, fuzzy_s_end), recompute [fuzzy_s_end, P)
        int fuzzy_delta = 0;      // Position shift dst_pos - src_pos for reused block
        int fuzzy_saved_tok = 0;  // fuzzy_s_end - fuzzy_r_end
        bool fuzzy_skip_draft_shift = false;
    };
    PrefixSlotPlan prefix_pool_plan(const std::vector<int>& tokens);
    void prefix_pool_commit(const int* tokens, int T, int pos0, int slot);
    struct PrefixReusePlan {
        int reuse_pos = 0;       // LCP length: [0, reuse_pos) reused from target KV
        int prev_valid = 0;      // cached token count before the plan
        bool divergence = false; // token mismatch or cached tail discarded
        bool exact_hit = false;  // whole request already cached (nothing to compute)
        bool draft_kv_reset = false;
        bool fuzzy_hit = false;  // H8 2-segment differential KV reuse active
        int fuzzy_r_end = 0;     // Segment 1 end: recompute [reuse_pos, fuzzy_r_end)
        int fuzzy_s_end = 0;     // Reused block end: reuse [fuzzy_r_end, fuzzy_s_end), recompute [fuzzy_s_end, P)
        int fuzzy_delta = 0;     // Position shift dst_pos - src_pos for reused block
        int fuzzy_saved_tok = 0; // fuzzy_s_end - fuzzy_r_end
        bool fuzzy_skip_draft_shift = false;
    };
    // Computes LCP(tokens, kv_token_history), truncates history to the LCP, and on
    // any divergence performs a draft KV tail reset (or plans a 2-segment fuzzy hit
    // when IRIS_SERVE_FUZZY_PREFIX=1). Caller must have GPU work idle.
    PrefixReusePlan prefix_reuse_plan(const std::vector<int>& tokens);
    // Records tokens [pos0, pos0+T) as the valid KV prefix (opt-in path only).
    void prefix_commit(const int* tokens, int T, int pos0);
    // Shifts and applies RoPE delta R(dst_pos0 - src_pos0) to cached KV rows
    // [src_pos0, src_pos0 + count) -> [dst_pos0, dst_pos0 + count) in kv_slot.
    void apply_fuzzy_kv_shift(Cmd& cmd, int src_pos0, int dst_pos0, int count, int kv_slot,
                              int total_prompt_len, int prev_valid, bool shift_draft);
    // Executes chunked prefill for `ids` according to `plan` (handles exact-hit,
    // standard LCP suffix prefill, and H8 2-segment fuzzy prefill + RoPE KV shift).
    // Leaves final hidden state of token P-1 at row (last_T - 1) of b_y; returns last_T.
    int prefill_with_plan(const std::vector<int>& ids, const PrefixReusePlan& plan,
                          Cmd& cmd, int kv_slot = 0);
    void debug_dump_target_kv(Cmd& cmd, const std::string& dir, int64_t positions, int kv_slot = 0);
    void debug_dump_draft_kv(Cmd& cmd, const std::string& dir, int64_t positions, int kv_slot = 0);

    // Computes logits for `count` rows of b_y starting at row `start` and downloads them.
    // Returns float32 [count * vocab] with softcap applied.
    std::vector<float> lm_head_rows(Cmd& cmd, int start, int count);

    // Convenience: prefill + logits for all rows + greedy generation.
    std::vector<float> run_logits(const std::vector<int>& tokens, int pos0, Cmd& cmd);
};

} // namespace iris
