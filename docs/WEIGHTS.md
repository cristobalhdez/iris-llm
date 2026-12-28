# WEIGHTS.md — Gemma4 text + DFlash conversion spec

References (all read; study only, not used at engine runtime):
- transformers `modeling_gemma4.py` / `configuration_gemma4.py` / `modeling_rope_utils.py` (Apache-2.0),
  copied to `docs/ref/`.
- llama.cpp `gemma4.cpp`, `dflash.cpp`, `gemma4-assistant.cpp` (MIT, commit e251ff1) and the production
  GGUF metadata (`UD-Q4_K_XL`) inspected with gguf-py.
- nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (OpenMDW-1.1),
  nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4 (OpenMDW-1.1).

Scope: text path only. `model.audio_tower.*` and `model.vision_tower.*` tensors in the main
safetensors are ignored (not loaded, not quantized).

## Checkpoint files
- `model-00001-of-00001.safetensors` (15,882,494,698 B, 2075 tensors total).
- `model-frozen-shared-kv.safetensors` (110,118,048 B, 53 tensors): `k_norm`, `k_proj`, `v_proj` for
  layers 24..41. These layers are **KV-share consumers** in the base forward: their own
  k_proj/v_proj/k_norm are ignored/not used (llama.cpp marks them `TENSOR_NOT_REQUIRED`, transformers
  ignores them on load). Do not use them in the base forward; include only for completeness.
- DFlash draft: `models/src/nvidia-nemotron-3.5-bolt-e4b-dflash-nvfp4/model.safetensors` (580 MB),
  `config.json`, `hf_quant_config.json`.

## Text tensor inventory (prefix `model.language_model.`)
- `embed_tokens.weight` [262144, 2560] BF16 — tied LM head (no separate lm_head tensor).
- `embed_tokens_per_layer.weight` [262144, 10752] BF16 — PLE token table (42 × 256).
- `per_layer_model_projection.weight` [10752, 2560] BF16.
- `per_layer_projection_norm.weight` [256] BF16.
- `norm.weight` [2560] BF16 — final RMSNorm.
- per layer i∈0..41 (no biases anywhere):
  - `input_layernorm.weight` [2560]
  - `post_attention_layernorm.weight` [2560]
  - `pre_feedforward_layernorm.weight` [2560]
  - `post_feedforward_layernorm.weight` [2560]
  - `layer_scalar` [1] (multiplies layer output; verify values after download)
  - `self_attn.q_proj.weight` [8*D, 2560], `self_attn.q_norm.weight` [D],
    `self_attn.o_proj.weight` [2560, 8*D]
  - non-shared layers only: `self_attn.k_proj.weight` [2*D, 2560], `self_attn.v_proj.weight` [2*D, 2560],
    `self_attn.k_norm.weight` [D]. `v_norm` has NO weight (pure RMS norm).
  - `mlp.gate_proj.weight` [10240, 2560], `mlp.up_proj.weight` [10240, 2560], `mlp.down_proj.weight` [2560, 10240]
  - `per_layer_input_gate.weight` [256, 2560], `per_layer_projection.weight` [2560, 256],
    `post_per_layer_input_norm.weight` [2560]
- Layer types (42): full_attention at indices 5,11,17,23,29,35,41 (7 total), sliding otherwise (35).
  - sliding: D=head_dim=256
  - full: D=global_head_dim=512
- n_heads=8, n_kv_heads=2 (both types; GQA group = 4). MLP intermediate 10240 both types.
- KV sharing (n_kv_shared_layers=18, first_shared=24):
  - layers 0..21 compute own K/V
  - layer 22 (sliding) stores KV for sliding consumers; layer 23 (full) stores KV for full consumers
  - layers 24..41 reuse: sliding layers (24-28,30-34,36-40) → K/V of layer 22;
    full layers (29,35,41) → K/V of layer 23.
  - Verify formula (llama.cpp): `kv_source(il) = first_shared - (is_swa(il) ? 2 : 1)` = 22 or 23.

## Forward semantics (exact)
Notation: x ∈ R^2560; RMSNorm(x; w) = x * rsqrt(mean(x^2)+1e-6) * w (f32 compute). GELU = `gelu_pytorch_tanh`.
Per layer i (0..41):
1. h = RMSNorm(x; input_layernorm.weight)
2. Q = q_proj(h) → reshape [8, D] → q_norm per head (RMSNorm w/ weight) → RoPE_i
   K,V (if non-shared): k_proj/v_proj(h) → [2, D] → k_norm per head (RMSNorm w/ weight) → RoPE_i on K;
   V → v_norm per head (RMSNorm, NO weight). Shared layers reuse K/V from source layer (same positions).
3. Attention (GQA, 8 q heads over 2 kv heads):
   scores = Q·Kᵀ × 1.0 (scaling = 1.0 — no 1/sqrt(D))
   mask: causal; sliding layers additionally kv_idx ≥ q_idx-511 (window 512 incl. self); full layers causal only.
   softmax fp32; out = attn·V → o_proj → attn_out.
4. x = x + RMSNorm(attn_out; post_attention_layernorm.weight)
5. t = RMSNorm(x; pre_feedforward_layernorm.weight)
   m = down_proj( gelu_tanh(gate_proj(t)) * up_proj(t) )
   x = x + RMSNorm(m; post_feedforward_layernorm.weight)
6. PLE: r=x; g = gelu_tanh(per_layer_input_gate(x)) [256]; g *= ple[i] [256];
   p = RMSNorm(per_layer_projection(g); post_per_layer_input_norm.weight); x = r + p
7. x *= layer_scalar[i]
Final: y = RMSNorm(x; norm.weight); logits = y @ embed_tokensᵀ; logits = 30*tanh(logits/30) (softcap 30).

## Embeddings & PLE
- inputs_embeds[token] = embed_tokens[token] * sqrt(2560).
  HF casts embed_scale to bf16 (50.5); llama.cpp uses f32 sqrtf(2560)=50.59644. Use f32 sqrt for the
  llama.cpp 8-bit gate; note any HF divergence.
- PLE:
  - T = embed_tokens_per_layer[token] reshaped [42,256] * 16 (sqrt(256), exact in bf16/f32)
  - C = reshape(per_layer_model_projection(inputs_embeds) * (1/sqrt(2560)), [42,256])
  - C = RMSNorm(C; per_layer_projection_norm.weight) per 256-vector
  - ple = (C + T) * (1/sqrt(2))   (shape [42,256]; ple[i] feeds layer i)
  Shipped llama.cpp folds the scalars differently but is algebraically identical.

## RoPE (HF layout; engine stores unpermuted HF weights)
- sliding: D=256, full rotation, theta=10000:
  for j∈[0,127]: angle = pos * 10000^(-2j/256); pair (x[j], x[j+128]):
  x'[j] = x[j]cos − x[j+128]sin; x'[j+128] = x[j]sin + x[j+128]cos.
- full: D=512, "proportional" partial_rotary_factor=0.25, theta=1e6:
  rope_angles = int(0.25*512/2) = 64; for j∈[0,63]: angle = pos * 1e6^(-2j/512); pair (x[j], x[j+256]);
  j∈[64,255] identity (no rotation).
- Q and K only; applied per head. Position ids = absolute sequence position (0-based).
- llama.cpp GGUF metadata confirms: rope.dimension_count=512, _swa=256, freq_base 1e6 / 10000;
  `rope_freqs.weight` [256] f32 = 64×1.0 then 192×1e30 (ggml divides theta by ff → identity).
  Its weights are q/k-permuted instead; mathematically identical. We use HF unpermuted layout.

## DFlash draft (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4)
Config:
- qwen3-style decoder, 5 layers, hidden 2560, 32 q heads, 8 kv heads, head_dim 128, intermediate 5120,
  silu, rope_theta 1e6, all layers sliding_attention, sliding_window 1024.
- block_size 8; mask_token_id 4; dflash_config.target_layer_ids [5,11,17,23,35];
  use_swa true, swa_window_size 1024, causal false; has_own_lm_head true; tie_word_embeddings false.
- quantization_config: W4A16_NVFP4, group_size 16, quant_method modelopt_fp4; excluded (higher precision,
  read from safetensors directly): all layernorms (`input_layernorm`, `post_attention_layernorm`,
  `self_attn.q_norm`, `self_attn.k_norm`, `hidden_norm`, `norm`).
- Shares target token embeddings (no token embedding in draft weights); own lm_head (671M =
  262144×2560, NVFP4) copied from target output head.
- Draft is NOT standalone autoregressive: target forward must expose hidden states at
  target_layer_ids [5,11,17,23,35]; the DFlash encoder fuses concat(5×2560=12800) through
  fc(12800→2560) (+optional fc_norm per target layer, +output_norm_enc) → inject K/V for each draft
  layer; token mode runs masked-block diffusion (block_size 8) attending over [committed, MASK...] with
  causal=false; up to 7 proposed tokens/step; target verifies.

### Open items (Phase 5)
- NVFP4 dequant math implementation + acceptance parity vs BF16 DFlash GGUF.
- Exact target hidden-state capture point (input vs output of target layer) and drafting loop
  (positions, mask block layout, sampling of draft logits, acceptance & KV rollback): read llama.cpp
  dflash integration (llama-context) / HF dflash reference in Phase 5.
- Whether DFlash1 draft logits get target logit-scale/softcap (llama.cpp applies only for DFlash2).

## Gate/G2 procedure notes
- 8-bit file: Q8_0-compatible blocks (32 values, fp16 scale, int8 quant) from original BF16 safetensors.
- Reference: llama.cpp 8-bit GGUF `ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` Q8_0 (8,003,720,576 B,
  apache-2.0). Also check tensor-level dequantized parity vs our Q8_0 blocks; validate engine-only
  correctness against a reference forward before KL comparison.
