# Iris-llm Implementation Plan

Target: build a standalone C++/Vulkan (AMD RADV compute, hand-written GLSL -> SPIR-V)
inference engine for **NVIDIA-Nemotron-3.5-Bolt-E4B** on **target-host** (AMD Radeon 780M iGPU,
RDNA 3 / `gfx1103`), with DFlash speculative drafting, own quantizer/format, own tokenizer +
chat template, and an OpenAI-compatible server on `127.0.0.1:18081` — measured honestly against
`llama.cpp`. Working dir and ownership boundary: `<REPO_ROOT>` on target-host.

## Verified Step-0 facts (captured 2026-12-22)

Machine:
- `target-host` = `<HOST_IP>`, Ubuntu 26.04.1 LTS, kernel `7.0.0-44-generic`, x86_64.
- CPU: AMD Ryzen 9 7940HS (8C/16T, Zen 4, AVX-512 incl. avx512_bf16/vnni).
- RAM: 22 GiB total / 13 GiB used / 9.6 GiB available (swap 8 GiB). Disk: 789 GiB free on `/`.
- Toolchain present: `g++ 15.2.0`, `cmake 4.2.3`, `ninja`, `glslc`, `glslangValidator`,
  `spirv-val`, `vulkaninfo`, `python3 3.14.4`, `git`. ROCm/HIP (`hipcc`, `rocminfo`) absent.
- Network: HF (200) and GitHub (200) reachable.

GPU (must select explicitly, fail otherwise):
- `GPU0`: AMD Radeon 780M Graphics (`RADV PHOENIX`), integrated, Vulkan 1.4.335, Mesa/RADV 26.0.8,
  vendorID `0x1002`, deviceID `0x15bf`.
- `GPU1`: `llvmpipe` (CPU) — must be rejected at device selection.
- Confirmed features/extensions: `shaderFloat16`, `shaderInt8`, `VK_KHR_16bit_storage`,
  `VK_KHR_8bit_storage`, `VK_KHR_cooperative_matrix` (rev 2), `VK_KHR_shader_integer_dot_product`,
  `VK_EXT_subgroup_size_control` (min 32 / max 64, default 64), subgroup shuffle/ballot/rotate/quad.
- Memory carveout: `mem_info_vram_total` = 8,589,934,592 (8 GiB UMA VRAM), `mem_info_gtt_total` =
  12,216,934,400 (~11.4 GiB GTT). RAM available fluctuates with `<PROD_LLM_SERVICE>` load
  (measured ~9–9.6 GiB).
- Vulkan API: instance 1.4.341, device `apiVersion` 1.4.335 (record both in ENVIRONMENT.md).
- Vulkan/cooperative-matrix supported shapes and `dotPacked4x8` path still to be probed in-engine.

Production services (shared host):
- `<PROD_LLM_SERVICE>` — active, llama.cpp `llama-server` (commit `9c003a9`) on `:8081`, GGUF
  `UD-Q4_K_XL`. Owner explicitly allows stopping **this service only** for benchmark windows
  (restart + verify afterwards). `<PROD_APP_SERVICE>` (`:4100`) and `<PROD_STT_SERVICE>`
  (`:8005`) must never be touched. Never bind 8081/4100/8005.
- Existing models under `<MODELS_DIR>/nemotron-3.5-bolt-e4b/`:
  `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` (5.06 GB) and
  `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (398 MB) — baseline-only, never modified.
- Existing production llama.cpp checkout/build at `<LLAMA_CPP_DIR>` (commit `9c003a9`) — not modified.

Model sources (HF):
- `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, license **OpenMDW-1.1**. Files: `model-00001-of-00001.safetensors`
  (15.88 GB), `model-frozen-shared-kv.safetensors` (110 MB), `config.json`, `tokenizer.json`,
  `chat_template.jinja`, `generation_config.json`, `model.safetensors.index.json`, etc.
- Text config (`gemma4_text` inside `Gemma4ForConditionalGeneration`): 42 layers, hidden 2560,
  8 attention heads, 2 KV heads, `head_dim` 256, `global_head_dim` 512, `sliding_window` 512,
  full-attention at 0-based layers 5,11,17,23,29,35,41 (7 total), `num_kv_shared_layers` 18,
  `hidden_size_per_layer_input` 256 / `vocab_size_per_layer_input` 262144 (PLE), vocab 262144,
  `tie_word_embeddings` true, `final_logit_softcapping` 30.0, `hidden_activation` gelu_pytorch_tanh,
  RoPE: sliding default θ=10000; full proportional `partial_rotary_factor` 0.25 θ=1e6;
  bos 2, eos [1, 106], pad 0. Multimodal audio/vision configs exist; this project scopes to text.
- DFlash draft: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4`, license OpenMDW-1.1.
  5 Qwen3-style decoder layers, 1.03B params (671M is an NVFP4 copy of the target output head),
  shares target token embeddings, sliding-window 1024, proposes up to 7 tokens/step.
  `model.safetensors` 580 MB + `config.json` + `hf_quant_config.json`. Also available for comparison:
  `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash` BF16 GGUF (737 MB, baseline-only reference).
  **DFlash is NOT a standalone autoregressive drafter**: `config.json` has `dflash_config.target_layer_ids = [5, 11, 17, 23, 35]`, `causal = false`, `mask_token_id = 4`, hidden 2560, `has_own_lm_head = true`.
  It consumes **target intermediate hidden states** at those layers and is a masked/parallel block
  proposer. Target forward must expose those hidden states (architectural change, not just converter).
  Existence of a target model draft head is unverified (no draft-head keys in target config) — confirm in Phase 1.
- 8-bit GGUF for the quality gate: to fetch from `ggml-org/` or `unsloth/` `NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`
  (confirm exact Q8_0 filename/repo in Phase 0).

## Non-negotiable constraints
- All source, builds, downloads, logs, artifacts live inside `<REPO_ROOT>`.
- Engine at runtime: no llama.cpp, no PyTorch, no other inference framework; no GGUF read by engine.
- Never modify `<MODELS_DIR>/`, `<LLAMA_CPP_DIR>`, no root installs,
  no reboots, no pushes/uploads, no touching `prod-app`/`prod-stt`.
- Owner has approved stopping `<PROD_LLM_SERVICE>` for benchmark windows (that unit only); log every
  stop/start, restore and verify `active` after each window. Any non-benchmark stop (e.g. heavy
  conversion) requires explicit owner confirmation first.
- Server binds `127.0.0.1:18081` by default.
- Keep `PROGRESS.md` updated at every milestone (done / proven by which test / next / tried-failed).
- Attribute every borrowed idea/draft/model/kernel with its license.
- Honest reporting: never weaken baseline or drop a row; label concurrent-load conditions.
- Long jobs run in background and are polled.

## Architecture & key decisions
- **Language/backend**: C++20, CMake + Ninja. Vulkan compute via RADV, GLSL shaders compiled with
  `glslc`; every shader validated with `spirv-val` at build time. Device selection enforces
  RADV PHOENIX (vendor 0x1002 / device 0x15bf) and fails on llvmpipe.
- **Own model format**: `IRIS` binary format (docs/FORMAT.md) + own C++ quantizer that reads
  original safetensors (streaming, memory-mapped; never loads whole 15.9 GB into RAM) and writes:
  (a) 8-bit file for the correctness gate, (b) ~4.5 bpw file for the target.
  Handles NVFP4 DFlash safetensors by dequantizing (E2M1/scales) before engine quantization.
- **Memory model**: unified APU memory — prefer `HOST_VISIBLE | DEVICE_LOCAL` weight buffers;
  microbenchmark effective bandwidth before assuming zero-copy vs staged upload better.
- **Kernel strategy**: correctness-first minimal kernel set (f32/f16) to hit the 8-bit logit gate,
  then optimize for 780M: decode GEMV (bandwidth-bound, software-pipelined weight/activation/scale
  loads, LUT vs shift 4-bit unpack, per-group 8-bit activation integer dot via
  `dotPacked4x8EXT`/`VK_KHR_shader_integer_dot_product`, wave32 via subgroup_size_control),
  prefill GEMM (register-tiled, evaluate `VK_KHR_cooperative_matrix` WMMA shapes), fused
  RMSNorm/dequant, GQA attention reading KV once per group, q8_0 KV cache.
- **Determinism**: fixed accumulation order per query so logits are bit-identical across
  batch sizes (1,4,8,16,64) for speed-only changes; strict greedy mode guaranteed equal with/without
  drafting; per-position RNG so seed determinism is unaffected by drafting.
- **KV/sharing**: implement Gemma-4 layer pattern (sliding + global), KV-share semantics and the
  `model-frozen-shared-kv.safetensors` exactly as reference code specifies; prefix KV-cache reuse
  for follow-up turns; append/rollback on rejected draft tokens.
- **Tokenizer/chat template**: own C++ tokenizer from `tokenizer.json`, own focused Jinja subset for
  `chat_template.jinja` (thinking/conversational modes, DeepSeek-style `<think>...</think>`, tool
  calls). If template complexity exceeds a small faithful interpreter, vendor minja with license
  attribution instead of hand-rolling. Parity validated against reference libraries in a Python
  test harness (reference tooling only, never used by engine runtime).
- **Drafting**: DFlash draft (converted weights), model's own draft head if verified present,
  prompt-copy n-gram/suffix guesses. Guesses kept only when target picks that token. Take a long copy
  from the prompt only when the draft model's first guesses agree with it. Measure verify-pass cost
  for n=1..16; dynamic n from confidence buckets.
- **DFlash dataflow**: target forward exposes hidden states at layers `[5, 11, 17, 23, 35]` and
  feeds the masked/parallel DFlash block proposer (`causal=false`, `mask_token_id=4`); integrate taps
  into the Phase 2 forward graph and add draft-mode forward in Phase 5.
- **Sampling ownership**: own sampler module (temperature, top-k, top-p, min-p, repeat_penalty,
  deterministic seed, greedy/argmax) implemented in Phase 2 for the CLI and wired into the server in
  Phase 6; the `test-sampling` target verifies it.
- **Startup timing cache**: small cache file next to the converted model storing startup
  micro-benchmark timings so restarts are fast.
- **Profile-driven**: kernel ideas measured alone before building on them; RADV debug stats /
  `VK_KHR_pipeline_executable_properties` spill checks.

## Milestones and gates

### Phase 0 — Step 0 facts, sources, baselines, quality target
- `docs/ENVIRONMENT.md` (machine, GPU, features, tool versions, disk/RAM, VRAM/GTT carveout numbers,
  Vulkan instance vs device API versions, RAM variation under load, service state, ports).
- Fetch & verify source repos/licenses (main BF16 safetensors, DFlash NVFP4 safetensors, and the
  exact Q8_0 GGUF reference repo/file for the Step 2 gate — **G0 checklist item, hard dependency of
  G2**); download inside `Iris-llm/models/src/` (`models/gguf/` for baseline GGUFs); record sizes/hashes.
- Web search prior art for RDNA3/780M/Vulkan/ROCm engines, DFlash implementations, and **any other
  open draft models trained for this model**, with licenses -> `docs/PRIOR_ART.md`; any
  runnable-without-root engine becomes another baseline.
- Build current `llama.cpp` (Vulkan) inside `baselines/llama.cpp`, record commit; do not touch prod build.
- Baseline harness (same client for all engines): prompt reading 4096 tok; generation without
  drafting; generation with DFlash drafting; 5 fixed prompts (new code, JSON list, story, code edit,
  notes→JSON) × 512 tokens × (1 warm-up + 3 measured) median; startup time; peak RSS/VRAM; follow-up
  turn in long chat. Freeze the exact llama.cpp production flags
  (`-ngl 99 -fa on -c 16384 -np 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --jinja --reasoning-format deepseek --temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.0`),
  the DFlash drafting row flags (`-md <MODELS_DIR>/nemotron-3.5-bolt-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf --spec-type draft-dflash`; tune `--spec-draft-n-max` by sweeping n over a fixed prompt set, pick median-best, record the sweep in `baselines/COMMANDS.md` before G0 freeze),
  and every command in `baselines/COMMANDS.md`; record the `--help` flag-support check for `draft-dflash`
  as a G0 artifact; the baseline does not change after G0. Contingency: if
  llama.cpp cannot run the DFlash row at the pinned commit, label the row "unsupported", report the
  drafting gain against the llama.cpp no-draft row plus the engine's own drafting row with that
  limitation stated, and use the HF DFlash reference harness (Python, outside engine runtime) as the
  acceptance reference. Save raw
  output under `baselines/`. Stop `<PROD_LLM_SERVICE>` for benchmark windows if needed
  (owner-approved, log + restart/verify afterwards); otherwise label concurrent load.
- Quality target with `llama-perplexity`: 8-bit GGUF logits on 100 chunks wikitext-2 test;
  score `UD-Q4_K_XL` (ppl, KL, same-top-token) -> `baselines/quality/`. Single-source the quality
  harness (chunk set + protocol) here so both the `UD-Q4_K_XL` baseline score and the engine's own
  4.5-bit file are scored identically.
- **Gate G0**: all baseline/quality artifacts reproducible; baseline flags frozen; docs complete; no
  prod disturbance.

### Phase 1 — Reference semantics & conversion spec
- Read HF reference (transformers Gemma4 text + config) and llama.cpp gemma4 implementation (at
  9c003a9 and current), inspect `model-frozen-shared-kv.safetensors` and DFlash `config.json`/`hf_quant_config.json`.
- DFlash architecture study: masked/parallel block proposer (`causal=false`, `mask_token_id=4`),
  target hidden taps at `target_layer_ids = [5, 11, 17, 23, 35]`, `has_own_lm_head = true`; confirm
  whether the target model itself has a draft head (no draft-head keys in target config) -> record
  conclusion in `WEIGHTS.md`.
- Write `WEIGHTS.md`: every conversion/transform (norm offsets, head ordering, RoPE partial
  proportional scaling, sliding/full pattern, KV sharing + frozen KV, PLE, tied embeddings,
  logit softcap 30, gelu_tanh, attention scaling/head dims, special tokens, chat template semantics,
  DFlash weight layout/NVFP4 dequant math).
- Validate understanding with a tiny Python reference forward (outside engine runtime) matched
  against HF/llama.cpp logits on a short prompt (target logits as the reference for the Phase 2
  engine-correctness check).
- **Gate G1**: WEIGHTS.md complete; reference forward agreement on a short prompt.

### Phase 2 — Engine v0: 8-bit file + correctness gate
- CMake skeleton, Vulkan compute core (device guard, queue, buffers, pipelines, fences, timestamps).
- IRIS format spec `docs/FORMAT.md`; streaming safetensors quantizer → 8-bit file. Use a
  Q8_0-compatible block scheme (32-element blocks, fp16 scale, int8 quants) to minimize quantizer
  mismatch with the llama.cpp 8-bit GGUF gate.
- Minimal correct kernel set: embeddings+PLE, RMSNorm, GEMM/GEMV, RoPE, attention (GQA, sliding/global,
  KV share), MLP gelu_tanh, logits + softcap, KV cache; tap hidden states at
  `target_layer_ids=[5,11,17,23,35]` in the forward graph for Phase 5.
- `iris-run` CLI + own tokenizer; own sampler module (greedy/argmax + temperature, top-k, top-p,
  min-p, repeat_penalty, deterministic seed).
- Startup timing cache next to converted model (record micro-benchmark timings for fast restarts).
- **Gate G2 (hard stop)**: (a) engine-only correctness check vs the Phase 1 BF16/HF reference logits;
  (b) logits agree with llama.cpp's 8-bit GGUF logits, KL < 0.001 on fixed prompts/wikitext chunks
  (dump reference logits via llama.cpp tooling in `baselines/`); (c) tokenizer token-id parity
  confirmed. If the KL gate fails, diagnose by comparing dequantized tensors vs the GGUF
  tensor-by-tensor, aligning rounding/scale/accumulation order; escalate/report rather than bypass
  or weaken. Do not proceed to 4.5-bit until it passes.

### Phase 3 — 4.5-bit quantizer + quality target
- Nearest rounding per-group → activation-weighted error → GPTQ full second moments / per-group
  mixed precision sized to ~4.5 bpw (≤ ~4.8 GiB).
- Compare ppl / KL / same-top-token vs `UD-Q4_K_XL`; iterate to match or beat.
- Single reproducible quality-table command.
- **Gate G3**: quality table meets/beats target; PROGRESS.md updated.

### Phase 4 — Speed on Radeon 780M (gfx1103)
- Microbenchmarks: effective bandwidth (HOST_VISIBLE|DEVICE_LOCAL vs DEVICE_LOCAL), `dot4I8Packed`
  path, cooperative matrix availability/shapes, wave32 vs wave64, register pressure/spill stats.
- Decode GEMV and prefill GEMM tuning, fused ops; measure each idea alone.
- Bit-identical logits across batch sizes 1,4,8,16,64 for speed-only changes.
- **Gate G4**: speed table vs baseline rows; honest wins/losses.

### Phase 5 — Drafting (DFlash + model head + prompt matching)
- Wire target hidden-state taps `[5, 11, 17, 23, 35]` into the DFlash masked/parallel drafter
  (`causal=false`, `mask_token_id=4`, `has_own_lm_head=true`).
- Convert DFlash safetensors (NVFP4 dequant) into IRIS format. Before trusting it, check the
  dequantized-NVFP4 draft against the BF16 DFlash GGUF reference (737 MB) for acceptance-rate parity
  and record dequant error; verify accepted guesses/step against reference on the same prompts.
  If llama.cpp's DFlash row is unsupported at G0, use the HF DFlash reference harness for acceptance.
- Model's own draft head only if Phase 1 verified one exists.
- Prompt-copy n-gram/suffix guesses; only accepted if target picks token; take a long copy from the
  prompt only when the draft model's first guesses agree with it.
- Measure verifying n guesses cost for n=1..16 -> dynamic n by confidence.
- Tests: rejected guess leaves no trace (bit-exact), greedy-with-draft == greedy-without (strict mode),
  same seed text identical with/without drafting.
- **Gate G5**: draft acceptance matches reference; dequant parity checkpoint recorded; drafting
  speedup row measured.

### Phase 6 — Tokenizer, chat template, reasoning, tool calls, HTTP server
- Tokenizer + chat template parity vs reference libraries on large generated test set: zero mismatches.
- `<think>...</think>` / reasoning_budget / reasoning_content; tool calls; OpenAI-compatible
  `/v1/chat/completions`: SSE streaming, follow-up turns reading only new text via prefix KV reuse,
  deterministic seeds. Bind default `127.0.0.1:18081`.
- Server tests: follow-up prefix reuse, SSE, thinking, tool call, seed determinism.
- **Gate G6**: all parity/server tests pass.

### Phase 7 — Final benchmarks + report
- Final benchmark matrix same client/prompts/token counts on idle machine (or labeled concurrent),
  startup, peak RSS/VRAM, long-chat follow-up; quality table; compare every Step-0 engine that can
  return token probabilities.
- Build-time shader check: `spirv-val` all shaders + spill/register stats.
- `REPORT.md`: plain-language table vs baseline per row, quality table, how to build/run, how model
  and DFlash files were built, what failed, limits, where baseline remains ahead; update PROGRESS.md.

## Required single-command tests (Makefile targets under Iris-llm/tests)
- `make test-agreement` — 8-bit agreement + final quality table.
- `make test-quality-others` — same quality test for other engines that return probabilities.
- `make test-bit-identical` — logits bit-identical across batch sizes 1,4,8,16,64.
- `make test-shaders` — `spirv-val` every shader + pipeline stats spill check.
- `make test-reject-trace` — rejected guess leaves no trace (bit-for-bit).
- `make test-greedy-draft` — greedy with drafting == without (strict mode).
- `make test-sampling` — chi-square frequencies on ≥3 prompts/temps incl. dominated prompt;
  filters never pass excluded token; same seed same text with/without drafting.
- `make test-tokenizer-chat` — tokenizer + chat template zero mismatches vs reference libraries.
- `make test-server` — follow-up KV reuse, SSE, thinking, tool call, deterministic seed on :18081.

## Risks and mitigations
1. Gemma-4 complexity (PLE, KV-share/frozen KV, sliding/global mix, proportional RoPE, softcap) —
   mitigated by WEIGHTS.md + Python reference forward before engine work + KL<0.001 gate.
2. DFlash is a masked/parallel proposer that consumes target hidden states at layers `[5,11,17,23,35]`
   and is published NVFP4-only — architect hidden-state taps into the target forward; implement
   NVFP4 dequant; validate dequant against the BF16 DFlash GGUF baseline (acceptance parity);
   document any quality loss.
3. RAM pressure (15.9 GB BF16 on 22 GB box) — stream/mmap tensor-by-tensor quantization; stop
   `<PROD_LLM_SERVICE>` only for owner-approved benchmark windows and restore; request explicit
   confirmation for any non-benchmark stop.
4. Benchmark noise from shared production services — measure idle windows, record conditions,
   never misrepresent numbers.
5. Performance likely loses some rows on unified-memory APU — report honestly; focus on fusion,
   decode bandwidth efficiency, and DFlash speculative speedup.
6. Tooling gaps (no ROCm; cooperative matrix shapes unknown) — Vulkan/RADV default; fall back to
   tuned register-tiled GEMM if WMMA not beneficial.
7. Scope size (multi-day) — gate-driven progress, update PROGRESS.md each milestone, keep all
   artifacts reproducible inside Iris-llm.

## Immediate next actions after plan agreement
1. Stop/start nothing yet; create `docs/`, `src/`, `tests/`, `baselines/`, `models/` structure in Iris-llm.
2. Execute Phase 0: write ENVIRONMENT.md, fetch source weights/GGUFs, build baseline llama.cpp,
   run baseline + perplexity quality target; update PROGRESS.md.
3. Then Phase 1 -> WEIGHTS.md + tiny reference forward.
