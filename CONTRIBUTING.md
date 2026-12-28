# Contributing to Iris-llm

Thanks for checking out Iris-llm!

This project is an honest, hardware-focused **vibe-coding experiment** built with multiple AI coding agents. You do **not** need to be a GPU wizard to contribute — you just need to follow a few strict rules so we never trade correctness or honesty for flashy numbers.

---

## Core Rules

1. **Opt-in flags by default**
   - Every new optimization, kernel variant, or serving behavior must sit behind an opt-in `IRIS_*` environment flag (default **OFF**).
   - The default path must keep working cleanly and match existing behavior.

2. **Fail closed, never silently corrupt**
   - Check tensor dimensions, shared-memory bounds (`IN <= 10240` for `MAXG=80` shaders, `H % 128 == 0`, etc.), push-constant sizes (`<= 128` bytes, multiple of 4), and Vulkan feature support **before** dispatching or creating resources.
   - Return clear errors instead of reading/writing out of bounds or silently ignoring bad inputs.

3. **Keep shaders and CPU math in sync**
   - Every edited `.comp` / `.glsl` shader must pass `glslc` and `spirv-val` (automatic via CMake's `iris-shaders` target).
   - If a shader mirrors a CPU helper (e.g. `f32_to_fp16` in `src/iris_format.hpp` — `e < -25`, FWHT-128, Q4/Q3 packing), update **all** copies together so bit-exactness holds.

4. **Independent critic review (author != reviewer)**
   - Before merging any non-trivial change, run a **separate** review pass (either a human or an independent AI agent/model in read-only mode) focused strictly on **P0/P1/P2 bugs**: memory safety, bounds checks, Vulkan lifetimes, UTF-8/JSON edge cases, race conditions, and silent fallbacks.
   - Fix all real P0/P1 issues and re-verify before merging.

5. **Clean builds & zero new warnings**
   - Build with `Release` (`-O2 -Wall -Wextra`). Do not introduce new compiler warnings (keep `iris-serve` at **0 warnings**).

6. **Privacy & repo hygiene**
   - Never commit model weights, `.iris`/`.gguf`/`.safetensors`/`.bin` files, API keys, `.env` files, personal IPs/hostnames, systemd unit paths, or large logs/dumps.
   - Prefer relative paths (or CLI args / env vars) over hardcoded home directories in new scripts.

---

## Testing & Verification Checklist

Before opening a PR (or asking for a review), run the checks relevant to what you touched:

### 1. Build & shader validation (always)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target iris-shaders iris-serve iris-run iris-bench iris-quantize iris-tokenize -j"$(nproc)"
```
Confirm:
- Every modified shader shows `glslc + spirv-val <name>` with no errors.
- No new warnings are introduced.

### 2. Built-in GPU selftests
`iris-run` and `iris-serve` automatically run bit-exact GPU selftests at startup (Q4/Q8 WMMA, tbatch, attention, DFlash capture/silu/attn, side-fused, etc.). Any failure throws and aborts startup — never weaken a selftest tolerance to make a broken change pass.

### 3. Unit tests for CPU components (when touching `json.hpp`, `json_grammar.hpp`, `itok.cpp`, `sampler.hpp`, `iris_format.hpp`, `serve.cpp`)
Test edge cases explicitly:
- **JSON (`src/json.hpp`):** strict RFC 8259 numbers (`01`, `1.`, `1e`, `1e999` rejected), control chars `< 0x20` rejected, lone/invalid surrogates rejected, duplicate keys last-wins in `O(N)` (benchmark `tokenizer.json` load time — must stay `< 1 s`!).
- **Sampler (`src/sampler.hpp`):** `vocab <= 0`, `NaN`, all-`-INF`, `+INF` ties, tiny/negative/`NaN` `repeat_penalty`.
- **Tokenizer (`src/itok.cpp`):** invalid/negative/huge token IDs (`>= 1<<21`), orphan `role:"tool"` messages, `model`/`assistant` turn merging, `strip_thinking` preserving literal mid-text `<|channel>`.
- **Server (`src/serve.cpp`):** SSE UTF-8 splitting across 2/3/4-byte chars and invalid bytes, `StopFilter` applied *after* `ToolOutputParser`/`ReasoningStreamParser`, `sanitize_control_markers` on messages/tools/repair retries, `MicroBatcher::finish_job` taking `MbJobPtr` by value.
- **Grammar (`src/json_grammar.hpp`):** empty-piece tokens in both `WaitingStart` and `Active`, EOS only allowed at `Done`, DFlash rollback snapshots.

### 4. Gate scripts & live HTTP smoke test (when touching engine/serve/shaders)
Check `scripts/*_gate.sh` (e.g. `serve_smoke_gate.sh`, `serve_tools_gate.sh`, `prefix_kv_gate.sh`, `fa2_online_v4_gate.sh`, `d3_gate_all.sh`, `decode_ring_gate.sh`, `mlp_gate_up_fused_gate.sh`).
- **Warning:** on a 22 GiB UMA host, do **not** start a second `iris-serve` or `iris-run` GPU process while another instance is already loaded.
- For `iris-serve`, test against a non-production port (default `18081`). Port `8081` is blocked unless `--allow-prod-port` is explicitly passed.

### 5. Benchmarking rules (for performance PRs)
- Always compare **A/B in the same clean window** (idle GPU, identical prompt, identical `max_tokens`, `temp=0.0` for deterministic speed comparisons).
- Report **raw `t/s` AND `ms/cycle` / `tau` / `accept_rate`** for DFlash runs — a single-prompt `t/s` jump can be sampling variance in `tau`, not a real speedup.
- Report **exactness** (`bitdiff=0` or KLD/top-1 delta) alongside speed. Lossy optimizations must state their KLD trade-off honestly.

---

## Using AI Coding Agents to Contribute

Using AI agents is encouraged here — just follow the workflow that keeps this repo clean:

1. Have one agent inspect the code and propose/implement a **small, focused diff** (one concern per PR).
2. Compile and run selftests/unit tests locally.
3. Have a **different, read-only critic agent** review `git diff` for real P0/P1/P2 bugs.
4. Fix every confirmed issue and re-verify before submitting the PR.
5. In the PR description, state clearly:
   - What changed & which `IRIS_*` flag gates it
   - Exact commands/tests run and their results
   - Whether a critic review was run and what it caught/fixed

Please keep PRs concise and avoid unrequested large refactors.
