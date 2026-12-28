# AGENTS.md — Playbook for AI Coding Agents

Read this file first before making any edits in **Iris-llm**.

## What This Repo Is
- Standalone C++20 + Vulkan 1.3 compute LLM inference engine and OpenAI-compatible HTTP server (`iris-serve`).
- Specifically targets **AMD Radeon 780M iGPU** (`0x1002:0x15bf`, `gfx1103`, RDNA 3, wave32, 6 WGP / 12 CU, 64 KB LDS/WGP, ~22 GiB DDR5 UMA) running `NVIDIA-Nemotron-3.5-Bolt-E4B` + companion `DFlash` draft model.
- Built via multi-agent vibe-coding with strict verification: **never skip builds, shader validation, selftests, or independent critic reviews.**

## Hard Operational Constraints
1. **Single GPU process on UMA:** Never launch a second `iris-serve` or heavy `iris-run` process while another server instance holds VRAM/GTT on a ~22 GiB host.
2. **Never touch production ports/services** (e.g. `:8081`) without explicit user permission. Use `--port 18081` for tests.
3. **Never weaken selftest tolerances** or silence warnings with casts/hacks just to make a build pass.
4. **Never commit secrets, model weights, local IPs/hostnames, `.worktrees/`, `.commandcode/`, or `logs/`.**

## Key Commands
```bash
# Configure & build everything (also compiles + runs spirv-val on all 79 shaders)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target iris-shaders iris-serve iris-run iris-bench iris-quantize iris-tokenize -j"$(nproc)"

# Run quick server health check (adjust port as needed)
curl -s http://127.0.0.1:18081/health
```

## Architecture Map
- `src/vk.hpp`, `src/vk.cpp` — Vulkan 1.3 context, budget-aware memory allocator (`HOST_CACHED` opt-in via `IRIS_READBACK_CACHED=1`), `Cmd` descriptor pools (tracks both set count and descriptor count), `in_flight_fence` lifecycle, `destroy_pipeline()`.
- `src/model.hpp`, `src/model.cpp` — Model loader, activation/KV arena allocator, `forward()`, multi-slot LRU prefix-KV pool (`prefix_pool_plan` / `prefix_pool_commit`), DFlash inject/verify, decode ring (`decode_ring_greedy`), and startup selftests.
- `src/draft.hpp`, `src/draft.cpp` — DFlash draft model loader (`.iris` v1/v2, strict validation, RAII `FdGuard`, cleans up on throw).
- `src/serve.cpp` — HTTP/1.x parser, SSE streaming with `Utf8StreamBuffer` + `utf8_safe_prefix_len`, `ReasoningStreamParser`, `ToolOutputParser`, `StopFilter`, `MicroBatcher`, `response_format` validation + 1 bounded repair retry.
- `src/json_grammar.hpp` — Opt-in byte-exact RFC 8259 JSON Schema automaton (`IRIS_SERVE_JSON_GRAMMAR=1`), lazy post-`<channel|>` activation, DFlash dual-masking & rollback.
- `src/itok.hpp`, `src/itok.cpp` — BPE tokenizer + Gemma4/Nemotron chat template (`render_chat`, `strip_thinking`, tool declarations/responses).
- `src/iris_format.hpp`, `src/quantize.cpp` — `.iris` v1/v2 format, `f32_to_fp16`, Q8/Q4/Q3 quantizers (clamped to finite fp16), FWHT-128, atomic `.tmp` + `rename` writer.
- `src/sampler.hpp` — `Sampler::sample()` / `Sampler::dist()` with NaN/±Inf/`repeat_penalty` guards.
- `src/json.hpp` — Minimal strict RFC 8259 JSON parser (`O(N)` last-wins duplicate keys, streaming `read_text_file`).
- `src/shaders/` — 79 compute shaders (`*.comp`, `*.glsl`).

## Critical Invariants (Do Not Break)
- **Opt-in flags:** New performance/behavior changes go behind `IRIS_*` env vars (default OFF).
- **`f32_to_fp16` subnormals:** All 19 shader copies AND `src/iris_format.hpp` use `if (e < -25) return sign;` (exact round-to-nearest-even at exponent `-25`). Keep all copies identical.
- **Shared-memory bounds (`MAXG=80`):** Q4/Q3 scalar & sparse shaders assume `IN <= 10240 && IN % 128 == 0`. Keep host guards matching shader bounds.
- **FA2 shape guard:** Hardcoded `n_heads == 8 && n_kv == 2 && D == (full ? 512 : 256)`.
- **Vulkan object lifetimes:**
  - `VkCtx` must be declared before `Model` so `Model::~Model()` destroys all buffers/pipelines before `VkCtx::shutdown()`.
  - `Cmd::submit_fence()` stores `in_flight_fence`; callers using raw fences must clear via `wait_in_flight()` and destroy `Cmd`s *before* `vkDestroyFence`.
  - Subgroup feature/range checks in `create_pipeline()` must run *before* creating shader module / DSL / layout.
- **`MicroBatcher::finish_job(MbJobPtr j)`:** Must take `j` by **value** (not `const MbJobPtr&`), because `slots[j->slot].reset()` would otherwise null an aliased reference!
- **`decode_ring_greedy` `max_tokens == 1`:** Must call `emit(first_tok)` and return `true` (returning `emit()`'s stop bool causes duplicate emission on fallback).
- **`JsonParser::parse_object()`:** Must stay `O(N)` (`unordered_map` when keys `>= 16`); a linear scan turns `tokenizer.json` (262k keys) into a `>90 s` hang.
- **Prompt sanitization:** Always sanitize client-supplied messages, tool metadata, and repair-retry prompts with `sanitize_control_markers()` before `render_chat()`.
- **StopFilter ordering:** Always apply `StopFilter` *after* `ToolOutputParser` / `ReasoningStreamParser` on emitted user-visible text (never on raw tokens before parsing).
- **UTF-8 safety:** Never slice a lookahead buffer by raw byte count without `utf8_safe_prefix_len()`.

## Recommended Multi-Agent Workflow
1. **Implementer agent:** Makes a small, targeted diff following the invariants above.
2. **Verify locally:** Build affected targets (`glslc + spirv-val` + `0` new warnings) and run relevant unit/gate tests.
3. **Critic agent (separate, read-only):** Reviews `git diff` strictly for P0/P1/P2 bugs (no style nits). Fix every confirmed issue and re-verify before commit/PR.
4. **Update `PROGRESS.md`** when landing meaningful features, audits, or clean-window benchmarks.
