# Iris-llm

A standalone **C++20 + Vulkan compute** LLM inference engine and OpenAI-compatible HTTP server built specifically for the **AMD Radeon 780M iGPU** (`gfx1103`, RDNA 3, `RADV`) running **`NVIDIA-Nemotron-3.5-Bolt-E4B`** with companion **DFlash** speculative decoding.

> **Honest disclaimer:** I am not an LLM systems or GPU kernel expert — this project is largely **vibe-coded** using multiple AI coding agents working together. The reason it works (and beats `llama.cpp` on this hardware) is strict engineering guardrails: isolated experiments, bit-exact selftests, shader validation (`glslc` + `spirv-val`), clean-window benchmarks, and **independent critic reviews** where a second agent reviews every change before merge.

If you have a Radeon 780M (or similar RDNA 3 iGPU) and want to experiment, benchmark, or help improve it with your own coding agent, you are very welcome here.

---

## Measured Results vs `llama.cpp` (Vulkan / RADV)

Target hardware: **AMD Ryzen 9 7940HS** w/ **Radeon 780M** (`gfx1103`, 6 WGP / 12 CU, wave32, 64 KB LDS/WGP, DDR5 UMA).
Baseline: `llama.cpp` Vulkan/RADV running `UD-Q4_K_XL` (commit `9c003a9`).

| Workload | `llama.cpp` | **Iris-llm** | Speedup / Note |
|---|---:|---:|---|
| **Prefill 4k (Lossless Q4, `E1+E2`)** (`H1 + FA2 V5 + PLE Q8 + L23_CUT + LDS_RING`) | `875.89 t/s` | **`1,762.21 t/s`** | **`2.012×`** (`KL=4.07e-9`, `E2` alone `bitdiff=0`) |
| **Prefill 4k (Prod + DFlash, `E1+E2+H6`)** (`q4mix-s2`, `MAX_T=2048` + `E1+E2+H6`) | `875.89 t/s` | **`1,571.05 t/s`** | **`1.794×`** (`KL=1.48e-9`, `tau=4.333`, `exact64`) |
| **Prefill 4k (Prod + DFlash, exact taps, `E1+E2`)** (`q4mix-s2`, `MAX_T=2048` + `E1+E2`) | `875.89 t/s` | **`1,450.64 t/s`** | **`1.656×`** (`bitdiff=0`, `tau=5.000`; w/ `--prefix-reuse` + `E3b+E4+E5`: **`1,331.05 t/s`**, **`+37.7%`** vs `966.9 t/s`) |
| **Prefill 4k (Fuzzy Prefix, `H8`)** (`q4mix-s2 + DFlash`, edited prompt) | — | **`701–949 ms`** | **`2.73×–5.78×`** vs cold (`KL=9.4e-8..4.1e-7` single edit; `0.111` template; `100%` `top1`/`exact32`) |
| **Prefill 4k (42 dense layers)** (`IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1 ...`) | `875.89 t/s` | **`917.87 t/s`** | **`1.048×`** |
| **Base Decode P128** (`w.down_T` v2 sparse, `u05_d05`) | `21.59 t/s` | **`27.06 t/s`** | **`1.253×`** (`72.8%` `w.down_T` skip) |
| **Base Decode P128** (dense exact, `16A+16B`) | `21.59 t/s` | **`24.03 t/s`** | **`1.113×`** (`bitdiff=0`) |
| **DFlash Decode P128** (CLI greedy, `nmax=7`) | `46.00 t/s` | **`52.89 t/s`** | **`1.150×`** (up to `65.81 t/s` JSON) |
| **HTTP Sampled Code (`R1..R6+Q8_VF+Top3`)** (`q4mix-s2`, `temp=0.6`, DFlash) | — | **`51.33 t/s`** | `fast_stats`: `64.81 ms/cyc`, `τ=3.32` (`top3_all` w/ `q4mlp`: `63.31 ms/cyc`, `47.76 t/s`, `τ=3.03`) |
| **HTTP Sampled Prose (`R1..R6+Q8_VF+Top3`)** (`q4mix-s2`, `temp=0.6`, DFlash) | — | **`43.57 t/s`** | **`+71.9%`** vs `25.35 t/s` (`63.62 ms/cyc`, `τ=2.79`; `fast_stats` `q8`: `40.29 t/s`, `64.35 ms/cyc`) |
| **HTTP Sampled 4k Context (`R1..R6+Q8_VF+Top3`)** (`q4mix-s2`, `P=4060`, `temp=0.6`) | — | **`51.81 t/s`** | **`+79.0%`** vs `28.94 t/s` (`72.71 ms/cyc`, `τ=3.77`; `fast_stats` `q8`: `43.69 t/s`, `73.70 ms/cyc`) |
| **HTTP Greedy Code (`R1..R6+Q8_VF+Top3`)** (`q4mix-s2`, `temp=0.0`, DFlash) | — | **`53.99 t/s`** | `q4mlp` + `GREEDY_CONF_MIN`: `62.65 ms/cyc`, `τ=3.37` (`top3_all`: `53.55 t/s`, `62.12 ms/cyc`; CLI `q4`: `55.75 t/s`) |
| **HTTP `json_schema` (Email Triage, `R1+R3+R4+R5+R6`)** (`q4mix-s2`, `temp=0.6`, DFlash) | `20.24 t/s` med | **`52.59 t/s`** | **`+48.8%`** vs `35.34 t/s` short (~330 tok); **`35.90–37.42 t/s`** @ 5.4k tok (`1,403–1,433 t/s` cold prefill, `664 ms` fuzzy hit) |
| **HTTP `json_schema` (Warm KV, pre-R1..R6)** (`iris-serve`, `temp=0.6`, grammar) | `20.24 t/s` med | **`34.15 t/s`** | **`1.69×`**, `0` retries, `tau=3.722` |
| **Continuous Microbatch** (`IRIS_SERVE_MICROBATCH=1`, `B=4`) | — | **`53.00 t/s`** | `2.42×` aggregate vs `B=1` |

On an 18-case real-schema structured output & tool-calling evaluation, `iris-serve` (`nemotron-q4mix-s2.iris` + lossless sampled DFlash + `json_schema`) scored **18/18** (`0` leaks, `0` errors) vs `llama-server` (`10/10` JSON, `7/10` role, `7/8` amount).

Full historical logs, clean-window ablations, and the prefill roofline roadmap live in [`PROGRESS.md`](./PROGRESS.md), [`docs/PREFILL_BEYOND_917_ROADMAP.md`](./docs/PREFILL_BEYOND_917_ROADMAP.md), and [`docs/`](./docs/).

---

## What's Inside

- **Zero external inference frameworks** — own C++20 runtime (`src/vk.cpp`, `src/model.cpp`, `src/draft.cpp`), own tokenizer (`src/itok.cpp`), own minimal strict JSON parser (`src/json.hpp`), and own custom `.iris` v1/v2 weight format (`src/iris_format.hpp`, `src/quantize.cpp`).
- **102 Vulkan compute shaders** (`src/shaders/*.comp` + 10 `*.glsl` includes) compiled with `glslc` and validated with `spirv-val` during CMake build — including cooperative-matrix WMMA Q4/Q8 kernels (`IRIS_Q4_LDS_RING=1` 2-stage `30.7 KB` LDS ring, `IRIS_Q8_WMMA_FAST_SCALE=1` 4-lane hardware scale unpack, `IRIS_Q8_VERIFY_FAST=1` prefetched small-T Q8 WMMA16 + Q8 pre-attn/interlayer fusion, `IRIS_FUSE_GATE_UP_L2_QUANT=1` L2 last-arriver quantize, `IRIS_FUSE_VERIFY_GATE_UP=1` BM=16 BN=32 fused gate+up+gelu_l2q verify + BN=32 `w.down`, `IRIS_DRAFT_Q4=1` `silu_mul_quant_q4.comp`, + `f16_unpack_check.comp` selftest), fused GPU speculative rejection sampling (`IRIS_GPU_SPEC_SAMPLE=1` + `IRIS_GPU_SPEC_FAST_STATS=1`: `spec_row_stats_v2.comp` `8 KB` LDS + `spec_row_stats_v2_finalize.comp` `32 KB` LDS + `spec_reject_sample.comp`), FlashAttention-2 online v2–v5 (`Br=64 / 16 tokens/WG`, `2×` KV reuse), single-KV-read batched split-K decode verify attention (`IRIS_BATCH_VERIFY_ATTN=1` + `IRIS_BATCH_VERIFY_ATTN_V2=1`: `WG=512` `decode_attn_tbatch_d512_v2.comp` w/ `8 KB` LDS + `max_splits=16`, `decode_attn_tbatch_d256/d512.comp`, `decode_attn_combine_tbatch.comp`) and token-tile batched DFlash draft attention (`draft_attn_d128_v2.comp`), half-split RoPE KV phase-shift (`kv_rope_shift_f16.comp`), FWHT-128 rotated Q3 (`Q3_AFFINE_G128`), and sparse gate-predicated `w.up` / column-transposed `w.down_T` MLP kernels.
- **DFlash speculative decoding** — both greedy and lossless Leviathan/Chen sampled rejection (`IRIS_DFLASH_SAMPLED=1`), per-slot draft KV cache, and tail-only reset on prefix divergence.
- **Byte-exact JSON Schema constrained decoding** (`src/json_grammar.hpp`, opt-in `IRIS_SERVE_JSON_GRAMMAR=1`) — RFC 8259 automaton running in `~0.15–0.24 ms/tok` on `V=262,144`, leaving `<|channel>thought ... <channel|>` unconstrained, supporting DFlash dual-masking & rollback.
- **OpenAI-compatible HTTP server** (`src/serve.cpp`) — `/health`, `/v1/models`, `/v1/chat/completions`, SSE streaming with validated UTF-8 buffering, `tools` / `tool_calls`, `reasoning_content`, `response_format=json_schema|json_object`, LRU multi-slot prefix-KV pool (`IRIS_SERVE_PREFIX_SLOTS=N`), differential fuzzy prefix-KV reuse (`IRIS_SERVE_FUZZY_PREFIX=1`), and continuous micro-batching (`IRIS_SERVE_MICROBATCH=1`).
- **Hardened across 4 full audit waves** — independent audits + critic reviews covering HTTP parsing, engine core, Vulkan runtime/shaders, tokenizer, sampler, and quantizer (`VERDICT: PASS`, `0` warnings in `iris-serve`).

---

## Requirements

- **OS:** Linux (tested on Ubuntu with Linux 7.x and Mesa `RADV`)
- **GPU:** AMD Radeon 780M (`0x1002:0x15bf`, `RADV PHOENIX`). `src/vk.cpp` intentionally refuses to run on `llvmpipe` or non-780M devices so benchmarks stay honest.
- **Memory:** ~12 GiB free RAM/UMA for serving `q4mix-s2` + DFlash with `kv_slots=4` (`~22 GiB` total system RAM recommended).
- **Build tools:** CMake >= 3.20, C++20 compiler (`g++`), Vulkan SDK headers & loader, `glslc`, `spirv-val`.

---

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

This builds and validates all 102 compute shaders (`iris-shaders`) plus:
- `build/iris-serve` — OpenAI-compatible HTTP server
- `build/iris-run` — CLI inference & benchmark binary
- `build/iris-quantize` — safetensors → `.iris` converter/quantizer (`q4mix`, `q4mix-s2`, `q4mix-s3`, `--fwht-q3-mlp`)
- `build/iris-tokenize` — standalone tokenizer tool
- `build/iris-bench` — low-level Vulkan bandwidth/compute microbenchmarks

---

## Quick Start

### 1. Convert weights to `.iris`
Prepare your `NVIDIA-Nemotron-3.5-Bolt-E4B` safetensors directory (and optional DFlash draft model converted to `models/iris/dflash-q8.iris` via `scripts/gguf_to_iris_draft.py`):

```bash
./build/iris-quantize \
  --index /path/to/model.safetensors.index.json \
  --config /path/to/config.json \
  --out models/iris/nemotron-q4mix-s2.iris \
  --bits 4 \
  --preset q4mix-s2
```

### 2. Run CLI inference (`iris-run`)
```bash
IRIS_FAST=1 IRIS_FA2_ONLINE_V5=1 IRIS_Q4_PREFILL_TILED=1 \
IRIS_USE_Q4_WMMA_BK64=1 IRIS_FUSE_GATE_UP_GELU=1 IRIS_PLE_WMMA=1 \
IRIS_PLE_PROJ_Q8=1 IRIS_PREFILL_KV_SHARE_ELIDE=1 \
IRIS_PREFILL_L23_CUT=1 IRIS_Q4_LDS_RING=1 IRIS_MAX_T=4608 \
./build/iris-run \
  --model models/iris/nemotron-q4mix-s2.iris \
  --tokenizer /path/to/tokenizer.json \
  --chat-user "Explain why UMA bandwidth limits LLM decode." \
  --n-predict 256
```

### 3. Run the OpenAI-compatible server (`iris-serve`)
Note: run from the repo root so the default relative draft path `models/iris/dflash-q8.iris` resolves (or set `IRIS_DFLASH_FILE`).

```bash
IRIS_SERVE_DFLASH=1 \
IRIS_DFLASH_SAMPLED=1 \
IRIS_SERVE_PREFIX_SLOTS=4 \
IRIS_SERVE_FUZZY_PREFIX=1 \
IRIS_SERVE_JSON_GRAMMAR=1 \
IRIS_LOGITS_CACHED=1 \
IRIS_GPU_SPEC_SAMPLE=1 \
IRIS_GPU_SPEC_FAST_STATS=1 \
IRIS_DRAFT_Q4=1 \
IRIS_DFLASH_FILE=models/iris/dflash-q4mlp.iris \
IRIS_Q8_VERIFY_FAST=1 \
IRIS_FUSE_VERIFY_GATE_UP=1 \
IRIS_BATCH_VERIFY_ATTN=1 \
IRIS_BATCH_VERIFY_ATTN_V2=1 \
IRIS_DFLASH_ADAPTIVE_NMAX=1 \
IRIS_DFLASH_GREEDY_CONF_MIN=0.10,0.03,0.06 \
./build/iris-serve \
  --model models/iris/nemotron-q4mix-s2.iris \
  --tokenizer /path/to/tokenizer.json \
  --alias nemotron-3.5-bolt-e4b \
  --max-seq 16384 \
  --reasoning-format deepseek \
  --host 127.0.0.1 \
  --port 18081
```

Test it:
```bash
curl -s http://127.0.0.1:18081/health
```

### Key Opt-in Environment Flags (all default OFF unless noted)
| Flag | Purpose |
|---|---|
| `IRIS_FAST=1` | Recommended performance preset (respects explicit `=0` overrides) |
| `IRIS_PREFILL_KV_SHARE_ELIDE=1` | Exact causal-cone dead-token elision in shared-KV layers `24..41` + PLE slices (`bitdiff=0`) |
| `IRIS_FA2_ONLINE_V5=1` | FlashAttention-2 online V5 (`WG=512`, `Br=64 / 16 tokens/WG`, `2×` KV reuse, `bitdiff=0`, `2.01×` faster `d512`) |
| `IRIS_PLE_PROJ_Q8=1` | Load-time `F32 -> Q8_0` quantization of `top.ple_model_proj` (`−75.5 MiB` VRAM, routes to `matmul_q8_wmma`) |
| `IRIS_PREFILL_DFLASH_APPROX_TAP36=1` | Target-lossless (`0` KL) DFlash tap-36 proxy at layer 24 (`1,458–1,501 t/s` w/ DFlash + `--prefix-reuse`) |
| `IRIS_FA2_ONLINE_V4=1` | Fused 4-barrier FlashAttention-2 online kernel (heavy-first LPT workgroup order) |
| `IRIS_SPARSE_UP_GATE=1` / `IRIS_MLP_GATE_UP_FUSED=1` | Gate-predicated sparse `w.up` (optional `IRIS_SPARSE_UP_EPS`) |
| `IRIS_SPARSE_DOWN_GATE=1` | Column-transposed sparse `w.down_T` v2 ordered bitmask |
| `IRIS_DECODE_RING=1` | Two-slot overlapped command-buffer ring for `T=1` greedy decode |
| `IRIS_LOGITS_CACHED=1` | Scope `HOST_CACHED` strictly to `b_logits`, `b_argmax`, & `b_spec_out` (weights/KV/activations stay `DEVICE_LOCAL`; `+35.3%` sampled, no greedy penalty) |
| `IRIS_GPU_SPEC_SAMPLE=1` | Fused GPU `softcap` + optional grammar mask + exact truncated-softmax Leviathan/Chen rejection sampler (`41/41` selftest PASS, `−1.6..−2.8 ms/cyc`) |
| `IRIS_GPU_SPEC_FAST_STATS=1` | Fast 2-pass multi-WG 11-bit bucket top-K (`spec_row_stats_v2` `8 KB` LDS + `finalize` `32 KB` LDS, `overflow == 1` radix fallback; `41/41` selftest PASS, `−1.07..−2.37 ms/cyc`) |
| `IRIS_DRAFT_Q4=1` | Opt-in Q4 draft weight loading (`dflash-q4mlp.iris`, `silu_mul_quant_q4.comp` `bitdiff=0`, `−1.08..−1.28 ms/cyc` on `draft_ms`; repack via `iris-quantize --repack-draft-q4`) |
| `IRIS_Q8_VERIFY_FAST=1` | Prefetched `BM=16 BN=64` Q8 WMMA16 (`T=1..16`, `draft_inject_features`, sibling overlap) + Q8 pre-attn/interlayer fusion + `IRIS_VERIFY_FUSE=1` (`bitdiff=0`) |
| `IRIS_VERIFY_FUSE=1` | Keep bit-exact norm/quant/QKV fusions active on `T <= 16` DFlash verify (implied by `IRIS_Q8_VERIFY_FAST=1`; `IRIS_VERIFY_FUSE=0` disables) |
| `IRIS_FUSE_VERIFY_GATE_UP=1` | Prefetched `BM=16 BN=32` fused `gate+up+gelu_l2q` verify + `BN=32` `w.down` (`bitdiff=0`, `−1.1..−1.3 ms/cyc`) |
| `IRIS_BATCH_VERIFY_ATTN=1` | Single-KV-read batched split-K verify attention + `16×`-reuse `draft_attn_d128_v2` (`bitdiff=0`, `−3.3 ms/cyc` short ctx, `−10 ms/cyc` @ 4k) |
| `IRIS_BATCH_VERIFY_ATTN_V2=1` | `WG=512` single-KV-read `D=512` verify attention (`nchunks=1` for `T <= 8`, `8 KB` LDS) + L2-resident `max_splits=16` (`bitdiff=0`, `verify −1.47 ms/cyc` @ 4k) |
| `IRIS_DFLASH_ADAPTIVE_NMAX=1` | Target-lossless confidence-gated dynamic draft length `m ∈ {0, 1..7}` (sampled `q_max` + GPU `fast_cycle` greedy `top1-top2` margin, 8-cycle rolling EMA) |
| `IRIS_DFLASH_GREEDY_CONF_MIN` | Greedy-only `theta_step,theta_chain,theta_bail` override for `IRIS_DFLASH_ADAPTIVE_NMAX=1` (inherits `IRIS_DFLASH_CONF_MIN` when unset) |
| `IRIS_READBACK_CACHED=1` | Legacy `HOST_CACHED` for all `host_required` buffers `<= 64 MiB` (prefer `IRIS_LOGITS_CACHED=1` for DFlash) |
| `IRIS_SERVE_DFLASH=1` | Enable DFlash speculative decoding in `iris-serve` |
| `IRIS_DFLASH_SAMPLED=1` | Lossless Leviathan/Chen rejection sampling for `temp > 0` |
| `IRIS_SERVE_PREFIX_SLOTS=N` | Multi-slot LRU prefix-KV cache pool (`1..8`) |
| `IRIS_SERVE_FUZZY_PREFIX=1` | H8 differential 2-segment KV reuse (`2.73×–5.78×` on edited/template prompts; knobs `IRIS_SERVE_FUZZY_HALO=512`, `TAIL=64`, `MIN_SAVED=256`) |
| `IRIS_SERVE_JSON_GRAMMAR=1` | Byte-exact RFC 8259 JSON Schema constrained decoding |
| `IRIS_SERVE_MICROBATCH=1` | Continuous micro-batched decode (mutually exclusive with DFlash & prefix pool) |

---

## Using Your Own AI Coding Agent

If you want to hand this repo to Cursor, Claude Code, Codex, Gemini, OpenCode, etc., paste something like:

> Read `AGENTS.md`, `CONTRIBUTING.md`, and `README.md` first. Build the project with CMake, run the unit/gate checks without starting a second GPU instance if a server is already running, and explain what you plan to change before editing. Keep new optimizations behind opt-in `IRIS_*` flags (default OFF) and finish with an independent critic review of your diff.

---

## Project Layout

```text
src/
  vk.hpp / vk.cpp         Vulkan 1.3 runtime, memory allocator, Cmd & descriptor pools
  model.hpp / model.cpp   Transformer forward, KV/prefix pool, DFlash, routing, selftests
  draft.hpp / draft.cpp   DFlash draft model loader & validation
  serve.cpp               OpenAI-compatible HTTP server, SSE, tools, microbatcher
  json_grammar.hpp        Byte-exact RFC 8259 JSON Schema automaton & token masking
  dflash_adaptive.hpp     Confidence-gated dynamic DFlash draft-length controller
  itok.hpp / itok.cpp     BPE tokenizer + Gemma4/Nemotron chat template renderer
  iris_format.hpp         .iris v1/v2 binary format, Q8/Q4/Q3 quantizers & FWHT-128
  quantize.cpp            Safetensors -> .iris CLI converter (atomic .tmp + rename)
  sampler.hpp             NaN/Inf-safe top-k/top-p/min-p/repeat_penalty sampler
  json.hpp                Minimal strict RFC 8259 JSON parser (O(N) duplicate-key handling)
  main.cpp                iris-run CLI entry point
  shaders/                102 Vulkan compute shaders (*.comp) + 10 *.glsl includes
scripts/                  Gate scripts, KL/quality evaluators, and benchmark runners
docs/                     Architecture notes, profiles, roadmaps, and readiness reports
```

---

## Scope & Limitations

- **Single-GPU, single-family focus:** tuned for Radeon 780M (`gfx1103` / `RADV`) and `Nemotron-3.5-Bolt-E4B`. PRs generalizing support for other RDNA 3 / Vulkan 1.3 GPUs are welcome as long as they don't regress 780M performance or exactness.
- **No model weights included:** you bring your own weights.
- **Some older scripts in `scripts/`** still contain author-local paths from early experiments — use CMake directly or override paths via env/CLI.
- **Not battle-tested as a public multi-tenant server:** intended for local/LAN inference on dedicated hardware.

See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for testing and review rules, and [`AGENTS.md`](./AGENTS.md) for AI-agent instructions.

---

## License

Released under the [MIT License](./LICENSE). Anyone is free to use, modify, distribute, and contribute.
