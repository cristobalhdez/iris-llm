#pragma once
#include "vk.hpp"
#include "iris_format.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace iris {

struct DraftLayerW {
    VkBuf *attn_norm = nullptr;
    VkBuf *attn_q = nullptr;
    VkBuf *attn_k = nullptr;
    VkBuf *attn_v = nullptr;
    VkBuf *attn_output = nullptr;
    VkBuf *attn_q_norm = nullptr;
    VkBuf *attn_k_norm = nullptr;
    VkBuf *ffn_norm = nullptr;
    VkBuf *ffn_gate = nullptr;
    VkBuf *ffn_up = nullptr;
    VkBuf *ffn_down = nullptr;
};

struct DraftModel {
    VkCtx* ctx = nullptr;
    int n_layers = 5;
    int hidden = 2560;
    int ff = 5120;
    int n_heads = 32;
    int n_kv = 8;
    int head_dim = 128;
    int block_size = 8;
    int sliding_window = 1024;
    bool causal = false;
    float rms_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    float embedding_scale = 50.59644317626953f;
    int mask_token_id = 4;
    std::vector<int> target_layers;      // 0-based target layer-input taps
    std::vector<bool> swa_pattern;

    std::unordered_map<std::string, VkBuf> weights;
    VkBuf *fc = nullptr;
    VkBuf *enc_output_norm = nullptr;
    VkBuf *output_norm = nullptr;
    std::vector<DraftLayerW> layers;
    bool has_q4_weights = false;

    ~DraftModel();
    void load(VkCtx& ctx, const std::string& iris_path, bool allow_q4 = false, bool tile_q4 = false);
    void destroy();
    VkBuf* W(const std::string& name);
};

} // namespace iris
