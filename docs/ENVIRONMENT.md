# Iris-llm Environment (Step 0, verified 2026-12-22)

## Host
- Host: `target-host` = `<HOST_IP>`
- OS: Ubuntu 26.04.1 LTS, kernel `7.0.0-44-generic` x86_64
- CPU: AMD Ryzen 9 7940HS (8C/16T, Zen 4; AVX-512 incl. avx512_bf16/vnni)
- RAM: 22 GiB total; ~13 GiB used / ~9.6 GiB available (fluctuates with `<PROD_LLM_SERVICE>` load; swap 8 GiB)
- Disk: `/` 914G, ~789 GiB free (10% used)

## GPU (explicit selection required; fail on llvmpipe)
- `GPU0`: AMD Radeon 780M Graphics (RADV PHOENIX), integrated
  - Vulkan `apiVersion` 1.4.335 (Vulkan instance 1.4.341)
  - Mesa/RADV 26.0.8-1ubuntu0.3; driverName `radv`
  - vendorID `0x1002`, deviceID `0x15bf`
  - Memory: UMA VRAM carveout 8,589,934,592 (8 GiB); GTT 12,216,934,400 (~11.4 GiB)
- `GPU1`: llvmpipe (LLVM 21.1.8, 256 bits), deviceType CPU — MUST be rejected
- Features confirmed on GPU0: `shaderFloat16`, `shaderInt8`, `shaderSubgroupExtendedTypes`,
  `subgroupSizeControl` (min 32 / max 64; default 64), `computeFullSubgroups`,
  `shaderSubgroupRotate`, `shaderSubgroupRotateClustered`
- Extensions confirmed: `VK_KHR_16bit_storage` (rev 1), `VK_KHR_8bit_storage` (rev 1),
  `VK_KHR_cooperative_matrix` (rev 2), `VK_KHR_shader_integer_dot_product` (rev 1),
  `VK_EXT_subgroup_size_control` (rev 2), `VK_KHR_shader_subgroup_rotate` (rev 2),
  `VK_KHR_shader_subgroup_extended_types`, `VK_KHR_shader_subgroup_uniform_control_flow`
- Still to probe in-engine: cooperative-matrix supported shapes, `dotPacked4x8` path.

## Toolchain
- g++ 15.2.0 (Ubuntu 15.2.0-16ubuntu1)
- cmake 4.2.3
- ninja
- glslc, glslangValidator, spirv-val, vulkaninfo
- python3 3.14.4
- git
- ROCm/HIP (`hipcc`, `rocminfo`): NOT installed

## Production services (shared host; do not disturb)
- `<PROD_LLM_SERVICE>` — active (since 2026-12-13), `llama-server` from `<LLAMA_CPP_DIR>/build/bin`
  (commit `9c003a9`), model `<MODELS_DIR>/nemotron-3.5-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf`,
  port `:8081`, flags `-ngl 99 -fa on -c 16384 -np 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --jinja --reasoning-budget -1 --reasoning-format deepseek --temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.0`
  - Owner approved stopping this unit only for benchmark windows (log, restore, verify active)
- `<PROD_APP_SERVICE>` — active, `:4100` — never touch
- `<PROD_STT_SERVICE>` — active, `:8005` — never touch
- Forbidden test ports: 8081, 4100, 8005. Use `127.0.0.1:18081` by default.

## Existing models (baseline-only; never modified)
- `<MODELS_DIR>/nemotron-3.5-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` (5,060,482,240 B)
- `<MODELS_DIR>/nemotron-3.5-bolt-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (398,892,256 B)
- Production llama.cpp at `<LLAMA_CPP_DIR>` (commit `9c003a9`) — not modified

## Source repos (HF, verified)
- `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` — license OpenMDW-1.1 (license_name), README lists Apache-2.0 for Gemma-4-E4B-it base
  - `model-00001-of-00001.safetensors` 15,882,494,698 B
  - `model-frozen-shared-kv.safetensors` 110,118,048 B
  - `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`,
    `processor_config.json`, `model.safetensors.index.json`, `README.md`
- `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4` — license OpenMDW-1.1
  - `model.safetensors` 580,320,464 B, `config.json`, `hf_quant_config.json`, `README.md`
  - 5 Qwen3-style decoder layers; 1.03B params (671M NVFP4 copy of target output head); shares target token embeddings;
    sliding-window 1024; up to 7 draft tokens/step; `dflash_config.target_layer_ids = [5,11,17,23,35]`,
    `causal = false`, `mask_token_id = 4`, hidden 2560, `has_own_lm_head = true`
- `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash` — OpenMDW-1.1
  - `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` 736,812,096 B (baseline-only reference)
- 8-bit GGUF for Step 2 gate: `ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`
  - license `apache-2.0`; `NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` 8,003,720,576 B
  - (alternate: unsloth `UD-Q8_K_XL` 8,192,955,584 B)

## Target model config summary (text path)
- Architecture: `Gemma4ForConditionalGeneration` / `gemma4_text`; 42 layers, hidden 2560
- Attention: 8 heads, 2 KV heads, `head_dim` 256, `global_head_dim` 512, `sliding_window` 512
- Full-attention layers (0-based): 5,11,17,23,29,35,41 (7 total); `num_kv_shared_layers` 18
- PLE: `hidden_size_per_layer_input` 256, `vocab_size_per_layer_input` 262144
- vocab 262144; tie_word_embeddings true; `final_logit_softcapping` 30.0; `hidden_activation` `gelu_pytorch_tanh`
- RoPE: sliding `default` theta 10000; full `proportional` `partial_rotary_factor` 0.25 theta 1e6
- bos 2, eos [1, 106], pad 0; multimodal audio/vision configs present (project scoped to text)
- DFlash draft details in `models/src/.../config.json` (see WEIGHTS.md later)

## Network
- HF reachable (HTTP 200), GitHub reachable (HTTP 200)

- `IRIS_NO_FUSE_ATTN_MLP=1` — debug opt-out of fused post-attn/pre-FF norm path (uses unfused rmsnorm path; side-plane gate comparison).

IRIS_DFLASH_SPEC_TRACE=1 emits one SEL_TRACE stderr line per speculative cycle (accepted/drafted/nmax/forced and per-cycle draft/verify ms); off by default. Uses env_on semantics: unset, empty, or first char 0 is off.

## Environment controls (current engine)

Boolean flags generally use first-char `env_on` semantics (unset, empty, first char `0` => off), except where noted as strict numeric/string values.

### Prefill dispatch/synchronization
- `IRIS_PREFILL_FLUSH_STRIDE=N` - strict numeric, default `1` (unset/empty/non-numeric/`<=0` => `1`). During prefill (`T > 1`, and no tensor-dump dir), Iris historically calls `cmd.flush()` (synchronous `vkQueueSubmit` + `vkQueueWaitFences` drain of the queued command buffer) at the end of every layer (42 flushes per 512-token chunk). With `N >= 2`, the per-layer loop only flushes when `((i + 1) % N == 0) || (i + 1 == n_layers)`, coalescing up to `N` layers into one submission (e.g. `N=42` = 1 submit per chunk, eliminating 369 of 378 drains at 4490 tokens). For `T <= 16` verify steps, `N >= 42` (or `IRIS_VERIFY_NO_LAYER_FLUSH=1`) skips **all** per-layer flush calls so the entire 42-layer verify pass + `lm_head` + `argmax_rows` submits in one command buffer. Bit-exact: skipping a flush adds no hazard because every `Cmd::dispatch` defaults to `sync=true` and appends a compute+transfer `VkMemoryBarrier` (`src=SHADER/TRANSFER_WRITE`, `dst=SHADER/TRANSFER_READ|WRITE`) in the same command buffer, so writes from layer `i` are visible to layer `i+1`. Only affects prefill/verify scheduling; decode (`T == 1`) and dump paths are unchanged.
- `IRIS_VERIFY_NO_LAYER_FLUSH=1` - opt-in: skip the per-layer `cmd.flush()` for `T <= 16` (DFlash verify) so a full 42-layer verify + lm_head + argmax is submitted in a single Vulkan command buffer (eliminates 42 synchronous queue drains per verify step). Automatically enabled when `IRIS_DFLASH_FAST_CYCLE=1`, unless `IRIS_PREFILL_FLUSH_STRIDE` is explicitly set to `1` (which forces the legacy per-layer flush back on). Default off; token output is bit-identical.

### Model layout and kernels
- `IRIS_FUSE_NORM_ADD=1` - opt-in bit-exact norm fusion: `rmsnorm_add_inplace` computes `rmsnorm(src, weight)` and folds residual `dst += normed` in one dispatch for post-FF and PLE post-norms (same fp32 sqrt + fp64 reciprocal scale plus `precise` multiply/add as `rmsnorm` + `add_inplace`), and Q/K/V norms run in-place on `b_q`/`b_k`/`b_v` (removing the three `copy_buf` per layer). Default off; startup `rmsnorm_add_inplace` selftest compares fused vs `rmsnorm`+`add_inplace` bitwise (has_w=1/0).
- `IRIS_USE_Q4_PREFILL_BN128=1` - opt-in tiled Q4 prefill kernel `matmul_q4_wmma64_bn128` (BM64xBN128, WG256 = 8 wave32 subgroups in a 2Mx4N grid, 2x2 C fragments/wave, declared LDS 29184 B so 2 workgroups/WGP fit in 64KB, same 8x K16 WMMA + per-group fma flush order as `matmul_q4_wmma64`). Routes tiled Q4 matrices with `tin >= 17` and `OUT % 128 == 0`; all 339 tiled projections qualify (1024/2560/4096/10240/262144). Default off; startup selftests (rowmajor + tiled) run only when the flag is set and fall back to BM64/BM128 if they fail. Increments `tiled_bm64_bn128` in the `q4 counters` line.
- `IRIS_USE_Q4_WMMA_BK32=1` - opt-in high-occupancy low-LDS Q4 prefill kernel `matmul_q4_wmma_bk32` (BM128xBN64, BK=32 sub-tiles, WG=256 = 8 wave32 in a 4Mx2N grid, 2x2 C fragments/wave). Shared memory is `sD[192 rows][10 u32 words]` = 7,680 B (8 data words + 2 pad words for the 16-row coopMatLoad bank pattern) plus the four scale planes 1,536 B = 9,216 B total LDS (vs 29,696 B for `matmul_q4_wmma`), RADV shaderstats VGPR=128 with 0 VGPR/SGPR spills, scratch=0, LDS=9216, Subgroups/SIMD=8 => 4 workgroups/WGP can co-reside (2x occupancy vs BK=128's 2 WGs/WGP LDS cap). Within each G=128 group the scale planes are loaded once, the same integer accumulators stay live across the 4 BK=32 sub-tiles (2 x K16 steps each = the same 8 sequential K16 integer WMMA additions in the same order), `FLUSH_FRAG` runs once at group end, and the next sub-tile's global loads are register-prefetched ahead of the current WMMA stream (only the arrived register->shared store sits after the WAR barrier) => bit-exact vs `matmul_q4_wmma`. Routes `tin > 64` in both tiled (`tiled_bm128_bk32`) and rowmajor (`rowmajor_bm128_bk32`) Q4 paths (appended to the `q4 counters` line; `tiled_bm128` drops to 0 when it is active). Default off; startup selftest runs only when the flag is set, in rowmajor + tiled modes, and compares bitwise against `matmul_q4_wmma` (BM128 reference) reporting `vs_bm128_mismatch=0 maxerr=0` plus the normal pinned-reference PASS (`y_mismatch=0 maxerr=0`); it is disabled if the selftest fails or `IRIS_NO_Q4_WMMA` is set. Measured at T=512 with `IRIS_Q4_PREFILL_TILED=1`: kernel per-dispatch avg 1.325 ms vs 1.633 ms for BM128 (1.23x faster GEMM; total profiled kernel time 1531 vs 2077 ms for the same 683/687 dispatches), bitdiff=0 logits + KV at T=128 and T=512. A double-buffered 2xLDS (18,432 B, 3 WGs/WGP) variant was measured slower (1.429 ms/dispatch), so the single-buffer 9,216 B layout is kept.
- `IRIS_FA2_ONLINE=1` - opt-in single-pass online-softmax FA2 prefill kernels (`fa2_d512_online` for full-attention layers, `fa2_d256_online` for sliding-window=512 layers); default off, leaving the bit-exact two-pass FA2 path untouched. `IRIS_REF_ATTN=1` takes precedence. Running row max `m_i`, rescale factor `alpha = exp(m_old - m_new)`, denominator `l_i` and the persistent `coopmat<float>` `O_i` accumulator all stay fp32 across every BN=16 K-tile (causal + sliding-window=512 masking applied before max/exp, final normalization once at the end); only the P block is cast fp16 for `coopMatMulAdd`. Single-K-tile rows (T<=16) are bit-identical to the two-pass kernel; multi-K-tile rows differ only by fp16 P quantization at the running max (measured T=5 exact, T=65 mean KL 0.0101 / top1 65/65, T=512 mean KL 0.0289 / top1 503/512 vs default two-pass). Composes bit-exactly with `IRIS_Q4_PREFILL_TILED=1`.
- `IRIS_FA2_ONLINE_V2=1` - opt-in V2 online-softmax FA2 prefill kernels (`fa2_d512_online_v2` / `fa2_d256_online_v2`), default off, bit-identical to `IRIS_FA2_ONLINE=1` (`bitdiff=0`/`maxerr=0`). Same M=16 (4 GQA heads x 4 tokens) WG=128 / 4 waves / BN=16 K-block loop and exact fp32 online-softmax arithmetic order, but: (1) Q is staged once through `skv4` into per-wave `coopmat<float16_t>` A register fragments `qreg[KSTEPS]` at startup, eliminating the 16,640 B `sq4` shared tile and per-KV-step shared Q loads; (2) the fp32 O fragments are rescaled directly in registers using the deterministic wave32 16x16 accumulator mapping `row = 2*k + (lane >> 4)` (`oacc[nt][k] *= srowalpha[2*k + (lane>>4)]`), removing the 16 KB `sred` store/barrier/scalar-mul/load/barrier round-trip on rescale blocks; (3) `sred` shrinks to `4*256` floats (wave QK partials, in-place masked/scaled scores in the wave-0 slice, final per-wave O store) and `srowtmp` max/psum reductions use subgroup shuffles (psum keeps the exact `((p0+p1)+p2)+p3` order) plus a 16-float `smax` block. Declared LDS: d512 21,760 B vs 52,160 B (RADV shaderstats 22,528 vs 52,224 B, VGPR 224 vs 208, 0 spills, Subgroups/SIMD 4 vs 2); d256 13,568 B vs 27,648 B (RADV 14,336 vs 27,648 B, VGPR 128, 0 spills, Subgroups/SIMD 8 vs 4) => 2x wave occupancy for both D. When enabled, model load also loads the V1 pipelines and runs a startup selftest that bit-compares V2 vs V1 over 6 synthetic cases (`D=512 T=65 pos0=0`, `D=512 T=37 pos0=31`, `D=256 T=65 sliding=512`, `D=256 T=65 pos0=600 sliding=512 seq=665`, `D=512 T=17`, `D=256 T=5`), reporting `bitdiff=0/<n> maxerr=0`; any bit difference fails model load. Selftest dispatches are excluded from `IRIS_PROFILE` stats. `IRIS_REF_ATTN=1` / `IRIS_REF_DECODE_ATTN=1` still take precedence. Measured via `scripts/fa2_online_v2_gate.sh all` vs `IRIS_FA2_ONLINE=1`: T=65 and T=512 logits + KV bit-identical (`bitdiff=0`), FA2 kernel total T=512 100.19 → 55.05 ms (1.82x; d512 2.768 → 1.420 ms/dispatch, d256 0.878 → 0.502 ms), T=1024 (two 512-token chunks) 175.22 → 97.23 ms (1.80x; d512 5.994 → 3.266 ms/dispatch, d256 1.304 → 0.736 ms).
- `IRIS_FA2_ONLINE_V3=1` - opt-in V3 **Br=32** online-softmax FA2 prefill kernels (`fa2_d512_online_v3` / `fa2_d256_online_v3`, from `fa2_online_v3_common.glsl`), default off, **bit-identical to `IRIS_FA2_ONLINE_V2=1` (`bitdiff=0`/`maxerr=0`)**. `WG=256` = 8 wave32 subgroups = 2 query groups `qm in {0,1}` x 4 split-D waves `wd in 0..3`; the 2 query groups are 2 consecutive 4-token M16 GQA-packed tiles (`2*wg_q + qm`) of the **same KV head** (32 query rows per WG; grid.x = `ceil(ntiles/2) * n_kv`, tail `qm=1` tiles past `T` are masked/no-op). Each `qm` preloads its own `qreg[KSTEPS]` at prologue (staged sequentially through `skv4` as `qm=0` then `qm=1`), keeps its own `oacc[NT]` + running `m_i/l_i` stats (32 rows) and disjoint `sred` slices (`8*256` floats) / `sp4` P slices; **all 256 threads cooperatively load each Bc=16 K and V tile into `skv4` ONCE and both `qm` groups consume it**, halving KV global-memory reads (2x KV DRAM reuse) and doubling thread parallelism on K/V loads. The shared KV loop covers the union of both groups' causal/sliding ranges (min/max of the two 16-aligned bounds); out-of-range blocks are all-masked exact no-ops (`s = -1e30f`, `p = 0`, `alpha = 1`), so per-group arithmetic order/results match V2 bit-for-bit. Declared LDS: d512 26,880 B (`skv4` 16,640 + `sred` 8,192 + `sp4` 1,536 + scalars 512) = RADV 27,648 B, VGPR 224, 0 spills, Subgroups/SIMD 4 (2 WGs x 8 waves = 16 waves/WGP); d256 18,688 B = RADV 19,456 B, VGPR 128, 0 spills, Subgroups/SIMD 8 (3 WGs x 8 waves = 24 waves/WGP). When enabled, model load loads V1 + V2 pipelines, runs the V2-vs-V1 selftest, then a V3-vs-V2 startup selftest over 8 synthetic cases (`D=512 T=65`, `D=512 T=37 pos0=31`, `D=256 T=65 sliding=512`, `D=256 T=65 pos0=600 sliding=512 seq=665`, `D=512 T=17`, `D=256 T=5`, `D=256 T=3` tail past T, `D=512 T=512`) reporting `bitdiff=0/<n> maxerr=0`; any bit difference fails model load. Selftest dispatches are excluded from `IRIS_PROFILE` stats; `IRIS_REF_ATTN=1` / `IRIS_REF_DECODE_ATTN=1` still take precedence. Measured via `scripts/fa2_online_v3_gate.sh all` vs `IRIS_FA2_ONLINE_V2=1`: T=65 and T=512 logits + KV bit-identical (`bitdiff=0`), FA2 kernel total T=512 56.565 → 43.411 ms (1.303x; d512 1.4915 → 1.0830 ms/dispatch, d256 0.5098 → 0.4036 ms), T=1024 (two 512-token chunks) 97.22 → 71.67 ms (1.357x; d512 3.337 → 2.254 ms/dispatch, d256 0.721 → 0.573 ms; second run 98.48 → 73.90 ms, 1.333x). 4096-token prefill (text mode, combo `IRIS_Q4_PREFILL_TILED=1 IRIS_USE_Q4_PREFILL_BN128=1 IRIS_USE_Q4_WMMA_BK32=1 IRIS_FUSE_NORM_ADD=1 IRIS_PREFILL_FLUSH_STRIDE=42`, 3 runs each): FA2 kernel 1082 → 729 ms (1.49x; d512 14.96 → 9.54 ms/dispatch, d256 0.91 → 0.70 ms), overall prefill 564.4 → 589.4 t/s median (+4.4%).
- `IRIS_Q4_PREFILL_TILED=1` - tile every eligible Q4 projection (rows%64==0, cooperative-matrix) for prefill: all projection roles (q/k/v/gate/up plus down/o) instead of the hybrid default (tiled=339/339 tensors vs 84/339). Zero extra bytes; canonical CRC unchanged; dispatch stays per-T (T=1 tiled scalar, <=16 wmma16, <=64 wmma64, >64 BM128) and logits/KV are bit-identical to the default layout.
- `IRIS_NO_Q4_SIDE=1` - disable outlier side-plane loading/application (opt-in side model behavior).
- `IRIS_NO_Q4_BM64=1` - disable BM64 prefill dispatch (uses BM128 path where applicable).
- `IRIS_NO_Q4_TILED=1` or `IRIS_NO_Q4_WMMA=1` - disable tiled Q4 layout/WMMA path.
- `IRIS_Q4_GENERIC_TILED=1` - enable tiling for generic large-row shapes (default tiling covers hybrid roles).
- `IRIS_USE_Q4_TBATCH=1` - enable tiled Q4 tbatch dispatch.
- `IRIS_USE_WMMA16_PREFETCH=1`, `IRIS_USE_WMMA16_BN128=1` - opt-in WMMA16 alternative dispatch paths.
- `IRIS_NO_WMMA=1` - disable Q8 WMMA; `IRIS_NO_Q8_TBATCH=1` - disable Q8 tbatch dispatch. The scalar `matmul_q8` kernel now flushes the per-block `fma(sumi_b, dw*dx, acc)` chain strictly sequentially in block order (bit-exact ggml q8_0 semantics, matching `matmul_q8_wmma16`/`matmul_q8_tbatch` and the host reference; for `IN > 16384` it falls back to the legacy reduction, never hit by model shapes).

### DFlash speculative decoding
- `IRIS_DFLASH=1` - enable draft container/draft model; `IRIS_DFLASH_BLOCK_TEST` / `IRIS_DFLASH_FILE` are draft test/override hooks.
- `IRIS_DFLASH_SPEC=1` - enable greedy speculative decoding (text mode requires `--temp 0 --repeat-penalty 1`); `IRIS_NO_DFLASH_SPEC=1` disables it.
- `IRIS_DFLASH_SPEC_NMAX=N` - draft token count per cycle (clamped to draft block limit); default 4.
- `IRIS_DFLASH_PMIN=P` - minimum acceptance probability threshold (numeric, default 0.0).
- `IRIS_DFLASH_STAGED_VERIFY=1` - opt-in staged early-verify mode; requires decode-exact verify config (conflicts with reference/fallback verify flags and `IRIS_NO_DFLASH_BLOCK`). Default is batch verify.
- `IRIS_DFLASH_STAGED_AUTO=1` - opt-in causal adaptive staged/batch verify selector; requires decode-exact verify config (same guards as `IRIS_DFLASH_STAGED_VERIFY`). Cycle 0 (and any cycle with fewer than 3 completed prior cycles in this generation) uses batch verify; a cycle uses staged early-verify only when the last 3 completed speculative cycles of the current generation all accepted <= 1 token. Acceptance history resets at the start of each generation request. Ignored (warning) if `IRIS_DFLASH_STAGED_VERIFY=1` is explicitly forced, if speculative decoding is off, or in the `IRIS_D3_MULTI_FILE` harness. Default is batch verify for every cycle.
- `IRIS_DFLASH_FAST_CYCLE=1` - opt-in fast speculative cycle: (a) the draft lm_head is only computed for the `IRIS_DFLASH_SPEC_NMAX` needed rows (instead of the full draft block) — the draft transformer mask/KV behavior is bit-identical — and (b) both draft greedy token selection and target verify greedy token selection run the `argmax_rows.comp` Vulkan compute shader on the GPU, reading back only 8 bytes per row instead of full 262144-vocab logits (eliminates ~13.6 MB/cycle of GPU->CPU logits readbacks and the CPU 262k argmax scans), and (c) auto-enables `IRIS_VERIFY_NO_LAYER_FLUSH` (unless `IRIS_PREFILL_FLUSH_STRIDE=1` is explicitly set) so a T<=16 verify pass submits in one command buffer. Requires speculative decoding and decode-exact verify config. Ignored (warning) with `IRIS_DFLASH_PMIN > 0` (needs full host logits rows for the probability threshold), with debug logits dumps active (`--dump-dir` or `IRIS_DUMP_DECODE_LOGITS`), or when the `argmax_rows` pipeline is unavailable. Token output is bit-identical to `IRIS_DFLASH_FAST_CYCLE=0`. Also auto-enables `IRIS_DFLASH_WMMA16_LMHEAD` (see next bullet) unless `IRIS_NO_WMMA16_LMHEAD=1`. Default OFF (host logits download + CPU argmax).
- `IRIS_DFLASH_WMMA16_LMHEAD=1` - route Q8_0 `top.embed` lm_head verification (`verify_scalar=true`, `cn` in `[2..16]`, `vocab % 64 == 0`, `hidden % 128 == 0`) to `matmul_q8_wmma16` in both the host-download (`lm_head_rows_from`) and GPU argmax (`argmax_rows_from`) paths, instead of dispatching scalar `matmul_q8` once per token row. The 713 MB embed weight is streamed once per verify cycle instead of `cn` times (~28 ms saved per 5-row verify cycle); results are bit-exact with the sequential scalar kernel (verified bitdiff=0 on top.embed cn=5, full 262144-vocab logits, and pregate T=2/5/8 logits+KV). Standalone opt-in, and auto-enabled whenever `IRIS_DFLASH_FAST_CYCLE=1`. Disabled by `IRIS_NO_WMMA16_LMHEAD=1`, by `IRIS_NO_WMMA=1`, or when the `q8_wmma16`/`q8_wmma` selftests fail. Default OFF unless FAST_CYCLE is on.
- `IRIS_DFLASH_BATCH_INJECT=1` - opt-in batched draft feature injection at the end of each non-staged speculative cycle (one `T=Tacc` `draft_inject_features` call instead of a serial T=1 loop); off by default.
- `IRIS_DFLASH_CLAMP_BLOCK=1` - opt-in: clamp the 5-layer draft block token count `T` from `block_size` (8) down to the rows actually consumed by the draft lm_head (`anchor row 0 + nmax rows`, i.e. `nmax + 1`; with default `nmax=4` this is `T=5` instead of `8`), clamped to `[1, block_size]`. When enabled the effective draft lm_head row count is also clamped to `T-1` so no stale rows from a previous cycle are read. Optional `IRIS_DFLASH_BLOCK_T=N` (unset/empty/`0` ignored; invalid or negative values fail with an error in `iris-run`) overrides the requested `T`, clamped to `[1, block_size]` (e.g. `4` yields 3 draft rows). The draft noise block is non-causal, so removing `[MASK]` peers can slightly change drafts/tau, but greedy target verification guarantees the emitted target tokens are identical to `CLAMP_BLOCK=0` (all 5 P128 prompts `all_ident=1`). Default OFF (`T = block_size`).
- `IRIS_DFLASH_FAST_DRAFT_NORM=1` - opt-in bit-exact in-place rmsnorm path (also auto-enabled when `IRIS_FUSE_NORM_ADD=1`): draft Q/K rmsnorm in `draft_block_forward_nolh` and `draft_inject_features` runs in place on the projection buffers (`b_draft_q`, `b_draft_knoise`, `b_draft_kproj`), and target-forward Q/K/V rmsnorm runs in place on `b_q`/`b_k`/`b_v` removing the three `copy_buf(b_tmp2 -> b_q/b_k/b_v)` dispatches + barriers per layer (126 per 42-layer verify cycle). Same shader math as `rmsnorm` + `copy_buf`/`add_inplace`; verified bit-identical (`bitdiff=0`) on target logits, draft KV, draft block outputs and decoded tokens. Default OFF (out-of-place unless `IRIS_FUSE_NORM_ADD=1`).
- `IRIS_FUSE_PREATTN_QUANT=1` - opt-in fused pre-attention rmsnorm + Q4 G=128 activation quantize (`src/shaders/rmsnorm_quant_q4.comp`): when the layer's pre-attention input feeds only Q4 projections (`!need8 && need4`, `H <= 4096 && H % 128 == 0`, not the dump layer) the separate `rmsnorm` + `quantize_q4_act` dispatch pair is replaced by one kernel that writes the quantized `(qd, qm)` planes and *optionally* the exact f32 norm output. The exact f32 norm write (`b_tmp`) is skipped unless a side-plane consumer needs it (`write_y = (!no_q4_side && (q_proj->out8 || (kv_active && (k_proj->out8 || v_proj->out8))))`), saving up to 2x T*H*4 B of DRAM traffic per layer (1.93 GB x2 at T=4490 on `nemotron-q4.iris`). The fused `add_rmsnorm_quant_q4` path gains the matching `write_yn` push-constant skip for `b_tmp2` when neither `gate->out8` nor `up->out8` consumes it (another 1.93 GB saved at T=4490). Startup `rmsnorm_quant_q4` selftest bit-compares fused vs sequential `rmsnorm -> quantize_q4_act` on QD/QM/YN for `write_y=1` and `write_y=0` (0 bitdiff). Logits bit-identical (`bitdiff=0`) to the unfused path. Default OFF (12-byte legacy `PC_AddRms` push constants preserved when OFF).
- `IRIS_Q4_BK32_SWIZZLE=N` - opt-in L2 M-grouped workgroup swizzle for `matmul_q4_wmma_bk64`, `matmul_q4_wmma_bk32`, and `matmul_q4_wmma_gate_up_gelu`: remaps the `(gm, gn)` tile visit order so `group_n` consecutive N-tiles are processed across all M-rows before moving to the next N-group, keeping the weight slab resident in the 2 MB L2 across M-tiles (`grid_m` up to 36 at T=4490). `0`/unset = OFF (natural N-inner order); `1` = default `group_n=6`; `>= 2` uses that value (passed packed as `(group_n << 8) | is_tiled` in `pc.tiled`). Bit-exact (`bitdiff=0`). Default OFF.
- `IRIS_Q4_SWIZZLE=auto|1|N` - opt-in adaptive L2 M-grouped workgroup swizzle across `bk64`, `bk32`, and `gate_up_gelu`: `auto`/`1` sizes `group_n` per `IN` so `group_n * 64 * (IN/128) * 68 B <= 1.5 MiB` (e.g. `group_n=4` at `IN=10240`, `11` at `IN=4096`, `16` at `IN=2560`); `N >= 2` fixes `group_n=N`; `0` disables. Bit-exact (`bitdiff=0`). Note: on Radeon 780M (`gfx1103`, 6 WGPs, 2 MB L2) clean-window 4k testing measured −4% to −7% regression vs natural N-inner order (which keeps shared `A` rows L2-resident). Default OFF.
- `IRIS_PREFILL_KV_SHARE_ELIDE=1` - opt-in exact causal-cone dead-token elision for shared-KV layers (`first_shared..n_layers-1`, layers `24..41` on Nemotron-Bolt-E4B). Because shared-KV layers write no KV cache and only attend to `kv_k/kv_v[src < first_shared]`, layers `24..41` are 100% token-diagonal: when DFlash is off, prefill compacts to `tail_rows` (`0` on non-final chunks, `1` on the final chunk) at `i == first_shared` (**−42.85% layer-tokens**, `bitdiff=0` on logits and KV); when DFlash is on, layers `>= max_dflash_tap` (`36..41`) unconditionally compact to `tail_rows` (`bitdiff=0` even with `prefix_reuse`), and when `prefix_reuse` is off (e.g. CLI DFlash) layers `24..35` and `draft_inject_features` also compact to `draft->sliding_window` (`1024`). Default OFF.
- `IRIS_NO_DFLASH_BLOCK=1` - prevent draft block loading (conflicts with speculative decoding).
- `IRIS_DFLASH_SPEC_TRACE=1` - emit per-cycle `SEL_TRACE` stderr diagnostics (includes the `staged=` field of the cycle's verify mode); off by default.
- `IRIS_SPEC_FORCE_ROUNDS=...` - debug forced draft rounds (test gate only).

### Correctness/debug hooks
- `IRIS_REF_ATTN=1`, `IRIS_REF_DECODE_ATTN=1`, `IRIS_NO_VERIFY_DECODE_ATTN=1` - reference/fallback attention-verify diagnostic paths (not decode-exact; incompatible with staged verify and `IRIS_D3_PERF_ASSERT`).
- `IRIS_NO_FUSE_ATTN_MLP=1` - debug opt-out of fused post-attn/pre-FF norm path (uses unfused rmsnorm path; side-plane gate comparison).
- `IRIS_D3_PERF_ASSERT=1` - performance-gate assertion mode; requires decode-exact verify config.
- `IRIS_D3_PREGATE_DIR=...`, `IRIS_D3_DUMP_KV=...`, `IRIS_D3_MULTI_FILE=...`, `IRIS_D3_MULTI_GEN=N`, `IRIS_DUMP_DECODE_LOGITS=...` - test/gate dump and multi-harness controls.
- `IRIS_DFLASH_SPEC_TRACE=1` records per-cycle accepted/drafted/nmax/forced plus draft/verify ms in the `SEL_TRACE` line documented above.

### Waves 15–17 controls & CLI flags (2026-12-27, HEAD `c3517eb`)
- `IRIS_MLP_GATE_UP_FUSED=1` — opt-in Wave 16-A (`9dd6150`): fused `T=1` `gate+sparse_up` kernel (`matmul_q4_gate_up_sparse.comp`), bit-exact (`bitdiff=0`).
- `IRIS_DECODE_RING=1` — opt-in Wave 16-B (`b249091`): two-slot decode command-buffer ring to overlap host submit/readback with GPU execution, bit-exact (`bitdiff=0`).
- `IRIS_SPARSE_DOWN_GATE=1` — opt-in `w.down_T` v2 (`67944a6`): exact column-transposed `w.down_T` + ordered 1,280 B bitmask `uint32[320]` (`gelu_mul_compact.comp` + `matmul_q4_sparse_down.comp`, zero atomics, `findLSB`). Safe sweet spot: `u05_d05` (`27.06 t/s`, `72.8%` skip, `PASS_391`).
- `IRIS_SPARSE_DOWN_EPS=F` — activation-product threshold `|gelu(gate)*up| > eps` for `w.down_T` v2 compaction (numeric, default `0.0`).
- `IRIS_SPARSE_DOWN_STATS=1` — print per-run `w.down_T` active-neuron skip statistics.
- `IRIS_Q8_VERIFY_MODE=0|1|2` — `q8` verify fix (`5c4a160` + `8ccb419`): routes `Q8_0` in `verify_decode_attn` through bit-exact `p_matmul_q8_wmma16` (`T=2..16`) / `p_matmul_q8_tbatch` (`T=2..8`); respects `IRIS_NO_WMMA=1` and `IN<=16384`.
- `IRIS_FWHT_Q3=1` — opt-in Wave 17-A (`6ea4bed` + `c3517eb`): enable in-kernel `FWHT-128` + `.iris` v2 `Q3_AFFINE_G128` (`52 B/128`, dtype id `5`) path for `mlp.gate_proj`/`up_proj`.
- `iris-serve --allow-prod-port` (`87f7eb4`) — opt-in flag that unblocks **only** port `8081` (keeps `8082`/`4100`/`8005` blocked). Used by `<SYSTEMD_DROP_IN>/iris.conf`.
- `iris-quantize --preset q4mix|q4mix-s1|q4mix-s2|q4mix-s3` (`051d36f` + `7aa8225`) — mixed-precision presets keeping sensitivity-critical tensors (e.g. `PLE per_layer_projection`, `attn.q/k/v_proj`) in `Q8_0`.
- `iris-quantize --fwht-q3-mlp` (`6ea4bed` + `c3517eb`) — emit `.iris` v2 `Q3_AFFINE_G128` for `mlp.gate_proj`/`up_proj` only (without this flag, `iris-quantize` emits v1).

### Production service update (2026-12-28)
- `IRIS_SERVE_JSON_GRAMMAR=1` — opt-in Pod #30 (`5633431`, [json_grammar.hpp](./src/json_grammar.hpp)): byte-exact RFC 8259 JSON Schema token-masking decoder for `response_format=json_schema|json_object`. Leaves `<|channel>thought ... <channel|>` unconstrained, supports DFlash dual-masking (`S[0..m]`) with `Tacc` rollback and cross-boundary truncation at `<channel|>`, allows EOS only at `Done`, and auto-disables if `IRIS_SERVE_MICROBATCH=1` (also bypasses `greedy_gpu`/`fast_cycle` for active requests). Default OFF; `0` overhead when unset.
- `<PROD_LLM_SERVICE>` (`0.0.0.0:8081`) now runs **`build/iris-serve`** (`5633431`) with `nemotron-q4mix-s2.iris` + `dflash-q8.iris` (`IRIS_SERVE_DFLASH=1 IRIS_DFLASH_SAMPLED=1 IRIS_SERVE_PREFIX_SLOTS=4 IRIS_SERVE_JSON_GRAMMAR=1`) via drop-in `<SYSTEMD_DROP_IN>/iris.conf` (original unit file untouched; `WorkingDirectory=<REPO_ROOT>`).
- Rollback to `llama-server`: `sudo rm <SYSTEMD_DROP_IN>/iris.conf && sudo systemctl daemon-reload && sudo systemctl restart <PROD_LLM_SERVICE>`.
- Disable grammar only: remove `Environment=IRIS_SERVE_JSON_GRAMMAR=1` from `<SYSTEMD_DROP_IN>/iris.conf`, `sudo systemctl daemon-reload && sudo systemctl restart <PROD_LLM_SERVICE>`.
