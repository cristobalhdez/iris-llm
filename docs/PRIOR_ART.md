# Prior-Art Notes (AMD / iGPU inference, tinygrad, Rust vs C++)

Survey done during Phase 0/2 to decide implementation language and kernel strategy for Iris-inference.
PROMPT.md fixes the engine as C++ + hand-written GLSL/SPIR-V compute on Vulkan/RADV; these notes
record what existing AMD/iGPU projects do and which ideas are worth borrowing.

## Projects surveyed

- **llama.cpp (Vulkan backend)** — the performance baseline. GGUF weights, mul_mat_vec/compute
  pipelines, flash-attn, DFlash speculative decoding. Its Vulkan and CPU backends differ by
  ~0.005 mean KL on this model, so the G2 gate reference must be the CPU backend for bit-level
  comparison, not Vulkan.
- **tinygrad** — JIT compiler over a graph IR; lowers to AMD/others; strong on generated kernels for
  simple ops but no prebuilt LLM runtime features (KV cache, quant formats, sampling, spec decode)
  for us to drop in; porting its compiler approach would be a rewrite and is not what the plan asks.
- **Mechres/ocak**, **Maggus407/Crimson**, **zelo533/radeon-ultra-engine** — smaller AMD/iGPU
  engines. Ideas worth borrowing (not code):
  - kernel batching / command-buffer grouping to avoid per-op submit overhead (RADV dispatch
    overhead is meaningful on 780M, as seen in our prefill amdgpu timeout fix);
  - upfront memory-arena planning with explicit budgets (aligns with the `VK_EXT_memory_budget`
    allocator we added after hitting `VK_ERROR_DEVICE_LOST` on heap overcommit);
  - speculative-decoding scheduling patterns for DFlash (Phase 5).

## Rust vs C++

The plan (PROMPT.md) specifies C++ + Vulkan compute shaders; no other inference framework at runtime.
Reasons this holds up:

- The dominant work is matching ggml/llama.cpp numeric semantics (`quantize_row_q8_0` rounding,
  double-accumulated RMSNorm, Q8_0 block dot order, f16 KV). That reference implementation is C/C++,
  so direct comparison/porting is easiest in C++.
- Shader and memory behavior determines performance; in Rust, Vulkan calls and any low-level layout
  work require `unsafe`, erasing Rust's safety advantage for this code.
- tinygrad-style alternatives would change the runtime stack (JIT/DSL) rather than match the spec.

Conclusion: stay C++ with GLSL/SPIR-V + minimal raw Vulkan wrapper; borrow ideas from the projects
above where they map cleanly.
