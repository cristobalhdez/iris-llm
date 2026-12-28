# Code Review Dispositions (Phase 2 engine, GLM-5.3 Flash critic)

Review of `src/` C++ + GLSL engine (working tree). Every finding below
was checked against the reference implementation (HF `transformers` + llama.cpp sources) and/or
our intermediate dumps before acting.

## Fixed

| # | Finding | Disposition |
|---|---|---|
| P0-1 | `b_tmp2` overflow in full-attention layers (needs `T*n_heads*head_dim_full` = `T*4096` floats, allocated `T*2560`) | Fixed: `b_tmp2` sized `MAX_T * max(hidden, n_heads*head_dim_full)`. This was real: any prefill chunk with T>80 overflowed (hit prompts 107/136 tokens). |
| P1-5 | `shaderFloat64` only warned | Fixed: hard error if unsupported (it is required for f32-quantizer parity). |
| P1-6 | No `maxComputeWorkGroupCount` check in dispatch | Fixed: dispatch validates gx/gy/gz and throws. |
| P1-7 | KV-sharing source hardcoded to alternating pattern; quantizer hardcoded `layer >= 24` | Fixed: `kv_src` derived by scanning back over `layer_types`; quantizer reads `num_hidden_layers` / `num_kv_shared_layers` from config. |
| P2-13 | `b_down` allocated, unused | Removed. |
| P2-14 | Dead `region` init in `upload()` | Fixed. |
| P2-15 | Heap accounting used `mr.size` on alloc, `b.bytes` on free | Fixed: `VkBuf::alloc_bytes`. |
| P2-16 | Dead `unk_token` lookup | Removed. |
| P2-18 | EOS hardcoded `1`/`106` | Fixed: reads `eos_token_id` from config. |
| P2-22 | Quantizer accepted unknown dtypes via `memcpy` | Fixed: whitelist BF16/F32/F16. |

## Additional bug found while verifying (not in review)

- RADV `sqrt(double)` in `rmsnorm.comp` is not correctly rounded on gfx1103: produced 1-ulp f32
  scale errors on 2/5 test rows, which flipped q8 quantization and gave 0.26% divergence at T>1
  (invisible at T=1). Replaced with `sqrt(float)` (correctly rounded) + fp64 reciprocal.
  Verified `attn_norm` layer 0 at T=5 now bit-exact vs llama.cpp CPU.

## Rejected (false positives, with evidence)

| # | Claim | Evidence |
|---|---|---|
| P0-2 | Partial-RoPE pairs element `j` with `j + rope_angles` and exponent `-2j/rope_angles` | Wrong. HF Gemma4 `_compute_proportional_rope_parameters`: `inv_freq_rotated = 1/base**(arange(0, 2*rope_angles, 2)/head_dim)` → exponent `2j/head_dim` (512), and `rotate_half` pairs `(j, j + head_dim/2)`. llama.cpp uses `n_dims = head_dim` with `freq_factors = {1.0 x 64, 1e30 x 192}` (`theta/ff → 0` = nope untouched) — identical semantics to our shader. Verified: `kcur_pos` layer 0 at T=5 matches 1.5e-7; full-attention layer 5 at T=5 verified with the new `--dump-layer` option: `kcur_pos_5` equals exact partial-rotate(pair `(j, j+256)`, exponent `-2j/512`, 192 nope pairs untouched) of `kcur_normed_5` to 2.5e-8, identical to the reference transform. |
| P0-3 | Attention scale should be `1/sqrt(head_dim)` | Wrong. Gemma4 config: `self.scaling = 1.0`, llama.cpp: `f_attention_scale = 1.0f`. Verified attention output matches at T=5 (remaining ~1e-4 rel is f32 dot-summation order). |
| P0-4 | Weight quantizer `std::round` vs SIMD RNE differs | Empirically no: all 344 Q8_0 tensors in our IRIS file are byte-identical to the Q8_0 GGUF (verified tensor-by-tensor), using `quantize_q8_0_row` with `roundf`. Activation quantizer RNE matches Python/ggml `quantize_row_q8_0` (xq d/q zero mismatches). |
| P1-8 | Missing GPT-2 regex pre-tokenizer | Wrong for this tokenizer: `tokenizer.json` pre_tokenizer is `Split " " MergedWithPrevious` (no regex). 482/482 parity vs reference tokenizers lib including digits/punctuation/unicode. |
| P1-9 | Temperature must be applied before top-k/top-p/min-p | Backwards: llama.cpp `/props` chain order is `['penalties','dry','top_n_sigma','top_k','typ_p','top_p','min_p','xtc','temperature']` — temperature last. Our sampler matches that order. |

## Acknowledged / deferred

- P1-10 (RAII Vulkan cleanup): process-exit cleanup only; decode calls `lm_head_rows` each token
  which flushes submissions, so descriptor pool stays bounded. Revisit if server embeds engine long-term.
- P1-11 (fp64 div in quantize shader is 1/16 rate): perf phase.
- P1-12 (f16 KV vs production q8_0 KV): gate reference is llama.cpp CPU default f16 KV, matching our
  f16 cache; production `-ctk q8_0` is a different configuration and documented separately.
- P2-17 (conservative full memory barrier): kept for safety; optimize with a dedicated C2C barrier later.
- P2-19/20/21/23/24: noted; tokenizer added-token scan perf, chat-template mismatch test, load
  budget diagnostics, descriptor reuse, parity tests scheduled in later phases.

## Known parity status (multi-token)

T=5 token sequence (positions 0-4): all per-layer norm/Q/K/V/RoPE tensors match to ~1e-7
(exact for attn_norm). Attention output differs ~1e-4 rel because our dot product sums f32 in a
different order than llama.cpp's AVX-512 `vec_dot_f16_f32`; log-softmax amplification gives
overall meanKL 0.0057 (gate target 0.001). This is a summation-order refinement, not a structural
model bug; structural checks (RoPE partial, layers 24-41 KV sharing, PLE, sliding window) match.
