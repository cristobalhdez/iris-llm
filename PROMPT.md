# Iris-llm — Build Your Own LLM Engine on target-host (Adapted Prompt)

Adapted from Alex Ziskind's "Build your own LLM engine" prompt for **target-host** (`AMD Ryzen 9 7940HS` + `Radeon 780M` / RDNA 3 `gfx1103` iGPU) and **NVIDIA-Nemotron-3.5-Bolt-E4B** (with its companion **DFlash** draft model).

Paste the prompt block below into a coding agent that can run commands on **target-host** (`<USER>@<HOST_IP>`).

What to expect (honest expectations):
- **It is a long job.** Plan for several days of agent time (the original run took ~2 days on a discrete RDNA 4 R9700 card, reusing earlier kernel experiments).
- **This hardware is an integrated APU, not a discrete card.** The Radeon 780M (`gfx1103`, RDNA 3) shares unified system memory bandwidth with the CPU. Where `llama.cpp`'s Vulkan (`RADV`) backend is already strong on RDNA 3, a custom engine may win mainly on **DFlash speculative drafting**, **memory-traffic fusion**, and **avoiding generic dispatch overhead** — or it may tie/lose on some rows. The prompt requires honest reporting.
- **DFlash is already huge here.** You already have the companion draft model GGUF (`dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf`, 381 MB) on disk, and `<PROD_LLM_SERVICE>` is NOT currently using it. Measure `llama.cpp` both without drafting and with DFlash drafting as part of the baseline.
- **Disk space is comfortable:** ~789 GiB free on `/`.
- **Production runs on this same box:** `<PROD_LLM_SERVICE>` (`:8081`), `<PROD_APP_SERVICE>` (`:4100`), and `<PROD_STT_SERVICE>` (`:8005`) run continuously on target-host. Never stop, modify, or disturb them unless the owner explicitly schedules a maintenance window.

```text
Build a standalone inference engine for one model on one GPU, and measure it against llama.cpp.

Environment (already filled in — verify all values in Step 0):
- Model: NVIDIA-Nemotron-3.5-Bolt-E4B (verify exact Hugging Face safetensors repo ID under `nvidia/` — note the architecture is Gemma-4-E4B-it-derived with ~8B total / ~4B effective active parameters, plus companion DFlash draft model repo).
  - Existing production GGUF (for baseline only, never read by the engine): `<MODELS_DIR>/nemotron-3.5-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` (4.8 GiB)
  - Existing DFlash draft GGUF (for baseline only, never read by the engine): `<MODELS_DIR>/nemotron-3.5-bolt-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (381 MiB)
- GPU and machine: `target-host` (`<HOST_IP>`, user `<USER>`, Ubuntu 26.04.1 LTS, kernel `7.0.0-44-generic`)
  - CPU: AMD Ryzen 9 7940HS (8C/16T, Zen 4)
  - GPU: AMD Radeon 780M Graphics (Phoenix1, RDNA 3 / `gfx1103`, integrated GPU, Vulkan `GPU0`: `vendorID=0x1002`, `deviceID=0x15bf`, `RADV PHOENIX`, Mesa 26.0.8, Vulkan API 1.4.335). NOTE: `GPU1` is `llvmpipe` (CPU software rasterizer) — ALWAYS select `GPU0` explicitly and fail if it is not the AMD iGPU.
  - Memory: ~22 GiB OS-visible RAM + ~8 GiB dedicated UMA VRAM carveout (`mem_info_vram_total = 8589934592`) + ~11.4 GiB GTT (`mem_info_gtt_total = 12216934400`). Because this is unified memory, avoid double-buffering weights in both host RAM and device-visible memory unnecessarily.
  - Toolchain currently installed: `g++ 15.2.0`, `cmake 4.2.3`, `ninja`, `glslc`, `glslangValidator`, `spirv-val`, `vulkaninfo`, `python3`, `git`. ROCm/HIP (`hipcc`, `rocminfo`) is NOT currently installed.
- Working directory: `<REPO_ROOT>` (nothing outside it is yours; keep all source, builds, downloaded safetensors, calibration data, and logs inside it).
- Size target: ~4.5 bits per weight (comparable to `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` at ~4.8 GiB, fitting comfortably within the 8 GiB VRAM carveout + small KV cache for `-c 16384`).
- Known GPU/machine limits:
  - Integrated APU sharing unified DDR5/LPDDR5 memory bandwidth with the CPU; decode is heavily memory-bandwidth-bound.
  - Production services share this host: `<PROD_LLM_SERVICE>` (port 8081, Vulkan/RADV, `c=16384`, `q8_0` KV cache, `-fa on`), `<PROD_APP_SERVICE>` (port 4100), and `<PROD_STT_SERVICE>` (port 8005). While `<PROD_LLM_SERVICE>` is running, only ~9.5 GiB of host RAM is free and the GPU is not idle. Do NOT stop, restart, or modify any systemd unit. Coordinate with me for an idle window before running final benchmarks, or record concurrent-load conditions clearly in every measurement.
  - Choose a GPU runtime deliberately in Step 0: Vulkan compute (`RADV` + SPIR-V shaders, already installed and used by production `llama.cpp`) is the default zero-root choice. Only consider ROCm/HIP if it can live inside the working directory or is already installed (no root installs without asking).
  - Do NOT expose your test server on port `8081` (used by `<PROD_LLM_SERVICE>`), `4100` (`prod-app`), or `8005` (`prod-stt`). Use a free localhost port (e.g., `18081`) when testing.
  - Bind any test server to `127.0.0.1` only.

What I want
- A C++ program on the GPU runtime (`Vulkan` / `RADV` compute shaders written in GLSL/SPIR-V by hand for Radeon 780M `gfx1103` / RDNA 3 — or HIP/ROCm only if justified in Step 0 and available without root). At run time there is no `llama.cpp`, no PyTorch, and no other inference framework.
- Its own quantizer and file format, made from the original `safetensors` weights. No GGUF is read anywhere by the engine.
- Prompt reading, generation, and drafting:
  - DFlash speculative drafting (companion open draft model for `Nemotron-3.5-Bolt-E4B`),
  - the model's own draft head if it has one, and
  - guesses copied from the prompt (n-gram / suffix matching).
  A guess is kept only when the model picks that token itself.
- Sampling with temperature, top-k, top-p, and min-p (plus `repeat_penalty` and deterministic seed support).
- Its own tokenizer and chat template, matching the model's reference ones (`tokenizer.json`, `chat_template` / Jinja semantics, DeepSeek-style reasoning tags `<think>...</think>`) exactly.
- An OpenAI-compatible HTTP server (`127.0.0.1:18081` by default): streaming (SSE), thinking/reasoning (`reasoning_budget`, `reasoning_content`), tool calls, and follow-up turns that read only the new text (prefix KV-cache reuse).

Step 0, before writing any engine code
- Inspect the machine again: GPU (`GPU0` RADV Phoenix, NOT `llvmpipe`), UMA VRAM/GTT limits, Mesa/RADV version, available RAM while `<PROD_LLM_SERVICE>` is running, compiler, shader tools (`glslc`, `glslangValidator`, `spirv-val`), and free disk. Tell me if anything needed is missing.
- Verify the exact Hugging Face repo IDs and licenses for:
  1. `NVIDIA-Nemotron-3.5-Bolt-E4B` original `safetensors` weights,
  2. the companion `DFlash` draft model `safetensors` weights, and
  3. any other open draft models trained for this model.
- Search the web for what already runs this model on AMD RDNA 3 / Radeon 780M (`gfx1103`) besides `llama.cpp`: Vulkan/ROCm engines, forks tuned for Phoenix/RDNA 3 APUs, and speculative decoding implementations for DFlash. List them with their licenses. Any that run here without root are baselines too: measure them with the same prompts and client as `llama.cpp`. Do this before claiming anything is the fastest, and do not answer from memory.
- Build current `llama.cpp` inside `<REPO_ROOT>/baselines/llama.cpp` (with Vulkan; also note the existing production build at `<LLAMA_CPP_DIR>`, commit `9c003a9`, without modifying it).
- Obtain or verify an 8-bit GGUF of `Nemotron-3.5-Bolt-E4B` (for the Step 2 logit agreement gate) alongside the ~4.5 bpw target GGUF (`NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf`). Do not modify files in `<MODELS_DIR>/`.
- Measure `llama.cpp` with its best settings (matching production `-ngl 99 -fa on -c 16384 -np 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --jinja --reasoning-format deepseek --temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.0`) for each row:
  - prompt reading (4,096 tokens),
  - generation without drafting,
  - generation with DFlash drafting (`dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf`),
  - on five fixed prompts (new code, a JSON list, a story, editing a code file, turning notes into JSON), 512 tokens each, one warm-up and three measured runs, median.
  - Also measure start-up time, peak RSS/VRAM, and a follow-up turn in a long chat.
  Save the exact commands and raw output in `baselines/`. This is the baseline, and it does not change later.
- With `llama-perplexity`, save the 8-bit GGUF's logits on 100 chunks of `wikitext-2` (test), and score the size-target GGUF (`UD-Q4_K_XL`) against them: perplexity, KL divergence, same-top-token rate. This is the quality target.

Order of work
1. Read the model's reference code (including Gemma-4 / Nemotron-3.5-Bolt-E4B specifics: norm offsets, attention/head ordering, RoPE scaling, MoE/shared-layer/PLE details if present, tied embeddings, KV cache layout, and sliding-window vs global attention if applicable) and write down every conversion the weights need in `WEIGHTS.md`.
2. Engine with an 8-bit file first. It must agree with `llama.cpp`'s 8-bit logits: KL divergence under `0.001`. Do not go on until it does; every later quality number depends on it.
3. The ~4.5-bit file. Start with nearest rounding, then weight the error by activation magnitude, then GPTQ with full second moments (or better per-group mixed precision matching the target size budget). Keep improving until it matches or beats the quality target (`UD-Q4_K_XL`) on perplexity, KL divergence, and same-top-token rate.
4. Speed of generation and of prompt reading on **Radeon 780M (RDNA 3 / `gfx1103`)**:
   - Decode (few tokens against all weights, heavily memory-bandwidth-bound on unified DDR5/LPDDR5).
   - Prefill (many tokens at once, compute-bound using RDNA 3 subgroup/matrix features: e.g. `VK_KHR_cooperative_matrix` / `WMMA` if exposed and fast on RADV Phoenix, or tuned register-tiled GEMM).
5. Drafting. What matters is the cost of checking `n` guesses in one pass, so measure that cost for every `n` (`n = 1..16`) and let the measurements choose how many guesses to make.
6. Tokenizer, chat template (including `--reasoning-format deepseek` `<think>...</think>` handling and tool calls), and OpenAI-compatible HTTP server on `127.0.0.1:18081`.
7. Read the companion **DFlash** draft model's reference code, convert its `safetensors` weights into the engine's own file format, and run it inside the engine. Verify it against the reference: accepted guesses per step on the same prompts should match the reference engine's own log.
8. Go back to the cost of checking `n` guesses. With a strong DFlash drafter, that verification pass is most of every step, so it is where the remaining latency lives.

Ideas tailored to AMD RDNA 3 (`gfx1103`, Radeon 780M, Vulkan RADV). Treat them as starting points and measure:
- Check Vulkan device features first (`vulkaninfo` / `vkGetPhysicalDeviceFeatures2`): `shaderInt8`, `shaderFloat16`, `VK_KHR_shader_integer_dot_product` (`dot4I8Packed`), `VK_KHR_cooperative_matrix` (RDNA 3 WMMA), `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`, `VK_EXT_subgroup_size_control` (wave32 vs wave64 on RDNA 3).
- Activations rounded to 8-bit integers per small group, multiplied with 4-bit weights using integer dot-product instructions (`dotPacked4x8EXT` / `VK_KHR_shader_integer_dot_product`); weights unpacked via lookup or bit-shift arithmetic — measure both on RDNA 3 wave32.
- Unified memory advantage: test `HOST_VISIBLE | DEVICE_LOCAL` (ReBAR/APU) vs `DEVICE_LOCAL` allocations carefully; measure actual effective bandwidth (GB/s) with a standalone microbenchmark before assuming copy vs zero-copy is faster.
- Issue weight, activation, scale, and row-scale loads well ahead of use (software pipelining / register prefetch) to hide memory latency on the APU.
- Before building a large idea, time the kernel with the suspected cost removed (wrong numbers, right timing) so you optimize the real bottleneck instead of guessing.
- For DFlash drafting, measure acceptance rate by confidence bucket online and dynamically pick the number of draft tokens `n` to verify.
- Take a long copy from the prompt only when the draft model's first guesses agree with it.
- Cache start-up micro-benchmark timings in a small file next to the converted model so restarts are fast.
- Grouped-query attention (GQA) kernel that processes all query heads sharing a KV head together so the `q8_0`/FP16 KV cache is read once.
- Validate every shader with `spirv-val` at build time and check register pressure / spilling via Mesa RADV debug stats (`RADV_DEBUG=shaderstats` or `VK_KHR_pipeline_executable_properties`!). Spilling to scratch memory on integrated APUs tanks bandwidth and can expose driver bugs.
- After integer rounding, two kernels that are "the same math" can differ by ~1% in logits. Compare variants by KL divergence, or demand bit-identical results inside one kernel family.

Tests I must be able to rerun, one command each
- 8-bit agreement with `llama.cpp`, and the quality table for the final file.
- The same quality test for every other engine from Step 0 that can return token probabilities, on the same tokens.
- After any change made for speed alone: logits are bit-identical to before across several batch sizes (`1, 4, 8, 16, 64`).
- Build-time shader check: `spirv-val` passes on every shader, plus a pipeline executable stats check flagging unexpected scratch/register spilling (via `VK_KHR_pipeline_executable_properties` or `RADV_DEBUG=shaderstats`).
- A rejected guess leaves no trace: next logits equal those of a run that never made the guess, bit for bit.
- Greedy text with drafting equals greedy text without it, with a strict mode where that is guaranteed.
- Sampling: frequencies of a few thousand draws match the model's probabilities (chi-square) on at least three prompts and temperatures, including one dominated by a single token. Filters (`top-k`, `top-p`, `min-p`) never let an excluded token through. Same seed gives the same text with and without drafting.
- Tokenizer and chat template against the reference libraries on a large generated test set: zero mismatches.
- The HTTP server on `127.0.0.1:18081`: follow-up turns (prefix KV reuse), streaming (SSE), thinking (`<think>...</think>` / `reasoning_content`), a tool call, and deterministic seeds.

Rules
- Measure every kernel idea alone before building on it. Benchmark only when the machine is idle (or clearly label concurrent load if `<PROD_LLM_SERVICE>` is running). Use the same prompts, token counts, and client for your engine and for the baseline.
- Do not weaken the baseline, change the test, or drop a row to make the result look better. If `llama.cpp` or another engine is still ahead on a row after real effort, say so with the numbers. A clear "it did not win here" is a valid end.
- Say what is not yours. Every draft model, kernel trick, or idea taken from another project is named with its license.
- Keep `PROGRESS.md` in `<REPO_ROOT>` updated at every milestone: what is done, what is proven by which test, what is next, and what was tried and failed.
- Run long jobs in the background and poll them.
- Stay inside `<REPO_ROOT>`. No root, no touching `<PROD_SERVICE>`, no modifying `<MODELS_DIR>/`, no modifying `<LLAMA_CPP_DIR>`, no reboots, no pushes, no uploads, unless I explicitly say so.
- Decide reversible things yourself and note them. If I interrupt you, stop and answer me first.

When it is done
One report in plain language: a table against the baseline for every row, the quality table, how to build and run it, how the model and DFlash files were built, what did not work, and the limits. Say clearly where the baseline is still ahead.
```
