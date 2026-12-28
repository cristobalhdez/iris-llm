# Iris-Inference Performance Plan: Optimize Q8 + 4-bit Kernels for target-host (780M/RADV)

Status: revision 2 for critic review (GLM-5.3 Flash) before Batch 0.
User-approved target: **beat llama.cpp UD-Q4_K_XL baseline by >= 1.5x (no-draft)** with our own
~4-bit IRIS format; Q8 tier optimized and compared against llama.cpp Q8_0. Work in small batches,
each batch ends with a critic review (VERDICT: AGREE/REQUEST_CHANGES) + benchmark report.
(Revision 2 addresses critic findings: 4-bit quality sweep moved up front, prefill tiling derived
from DRAM roofline, int4 bias granularity fixed to 4-element sub-groups with interleaved packing,
quality-gate recalibration protocol, quantize-kernel and decode-sync additions, subgroup/flash-attn
tile specifics, mixed-precision ledger.)

## 1. Measured facts (clean window, same 5 prompts x 512 tok, 3-run medians)

| Metric | llama Q8_0 no-draft | llama UD-Q4_K_XL no-draft | Iris-Inference v0.1 (Q8 IRIS) |
|---|---|---|---|
| Startup | 3.74 s | 2.13 s | 5.85 s |
| Prefill 4096-tok prompt reading | 1044.8 t/s | 877.8 t/s | 22.79 t/s |
| Prefill short prompts (57-136 tok) | ~350-570 t/s | ~350-570 t/s | 30.7-31.8 t/s |
| Decode 512 tok (5 prompts) | 15.78-15.82 t/s | 21.39-21.44 t/s | 11.81-12.02 t/s |
| Decode + DFlash draft n=4 | 26.1-42.6 t/s | 34.1-52.0 t/s | n/a (not implemented) |
| Streamed bytes / token (incl. tied lm_head) | 4.99 GB | 3.46 GB | 4.99 GB |
| Effective decode bandwidth | ~79 GB/s (88% peak) | ~74 GB/s (83% peak) | ~60 GB/s (67% peak) |
| Prefill compute rate (4.03 B params x tok/s) | ~4.2 T MAC/s | ~3.5 T MAC/s | ~0.12 T MAC/s (1.5%) |

Hardware (target-host): Ryzen 9 7940HS 8C/16T (AVX-512/VNNI); 2x16 GB DDR5-5600 = **89.6 GB/s DRAM
peak** (32 GB physical, 8 GB VRAM carveout, ~22.8 GiB OS-visible); Radeon 780M (RADV PHOENIX,
gfx1103) 12 CU / 768 lanes @ 2.8 GHz (~4.1 TF fp32; int8 dot4 peak ~8.3 T MAC/s nominal,
provisional until Batch 0 microbench); device-local heap 12.9 GiB in clean window. Vulkan:
shader_integer_dot_product (signed/mixed accelerated), cooperative_matrix KHR (usable configs not
yet enumerated), shader_float16, subgroup size control, memory_budget/priority, 64 KB shared.

Model: 7.52 B params total = 2.82 B `per_layer_token_embd` (PLE, gather rows only; NOT streamed) +
0.67 B `token_embd` (gather row for input, doubles as tied lm_head and IS streamed) + 4.03 B layer
weights. Streamed matrices per token = 4.70 B params (4.03 B layers + 0.67 B tied lm_head).
Exact block layouts (pinned for Batch 4):
- Q8 IRIS weight block = 36 B = 9 u32: word0 low 16 bits = f16 scale d (upper 16 = 0); words1..8 =
  32 int8 weights, 4 per word little-endian.
- Q8 activation block (xq, Q8 matmul path) = same 9-u32 (36 B) layout: word0 f16 scale d (padded
  in u32), words1..8 = 32 int8 activations.
- Q4-path activation block = 13 u32 (52 B): word0 f16 scale d (low 16, upper 0); words1..4 = 8
  int16 sums of each 4-element activation group g=0..7 (2 per word: low half g=2k, high half
  g=2k+1); words5..12 = 32 int8 activations (same packing as Q8).

## 2. Targets (acceptance = clean-window benchmark, 1 warmup + 3 runs, same harness/seeds)

Primary (user-selected):
- **4-bit tier vs llama UD-Q4_K_XL**: no-draft decode **>= 32.1 t/s** (1.5x 21.4) and 4096-token
  prompt reading **>= 1317 t/s** (1.5x 878); short-prompt prefill and startup recorded.
- Quality gate for the 4-bit tier: KLD vs Q8 logits on 100 wikitext-2 chunks <= 0.0249, same-top
  >= 94.4%, PPL(kl) <= 118.85 (UD-Q4_K_XL numbers). Measurement protocol in §5 (transfer factors
  against our own Q8 logits + llama offline evaluator both reported).
Secondary (diagnostic, same weights):
- **Q8 tier vs llama Q8_0** (revised after Batch 0 measured 80.5 GB/s DRAM read ceiling):
  prefill >= 1567 t/s (1.5x 1045); decode **parity/slight win**: llama 15.8 t/s streams 4.99 GB
  at ~79 GB/s (98% of the measured 80.5 GB/s ceiling); our current 36-byte IRIS layout streams
  5.306 GB/token (measured from IRIS header: layers 4.441 + token_embd 0.755 + proj F32 0.110)
  -> measured-BW cap only ~15.1 t/s; Batch 3 repacks to 34 B/block + proj BF16 (4.962 GB/token,
  cap ~16.2 t/s); target beat 15.8 as ceiling allows (stretch 16.0-16.2).
Correctness gates on every batch (re-measured protocol, §5):
- G2 regression vs llama.cpp CPU Q8_0 ref: mean KL **<= re-measured pre-batch value** (currently
  0.00572 at T=5); logits diff/top1 tracked per batch; structural intermediates unchanged.
- Determinism/bit-stability: repeated runs identical; kernel tiling changes validated by KL vs
  reference (not assumed).
- Tokenizer/template parity tests + `--dump-layer`/gate tools still pass.

## 3. Physics constraints (why the plan is shaped this way)

- **Decode is DRAM-bandwidth bound.** Batch 0 measured DRAM read ceiling = **80.5 GB/s** (not
  the 89.6 theoretical). Exact IRIS GPU bytes: streamed 5.306 GB/token = layers 4.441 GB
  (3.947 B Q8 params x 1.125 B) + tied lm_head 0.755 GB (0.671 B params) + fixed extras 0.110 GB
  (proj F32 0.110, BF16 later 0.055; norms ~0). Streamed quantized params = **4.616 B**.
  Q4 decode budgets at 80.5 GB/s (in parens with proj BF16 = 0.056 GB extras):
  4.25 bits -> 2.563 GB (2.508) -> max **31.4 t/s (32.0)**;
  4.125 bits -> 2.490 GB (2.436) -> max **32.2 t/s (33.0)**;
  4.0 bits -> 2.418 GB (2.363) -> max **33.2 t/s (34.0)**.
  llama Q4 baseline runs at 74 GB/s (92% of measured ceiling) with 3.46 GB/token (~5.9 bits on
  the 4.616 B streamed params + 0.057 GB extras). So the user-approved 1.5x decode target
  requires **<= ~4.1-4.2 bits average + ~95-100% of measured DRAM bandwidth** (kernel-only;
  fallback: DFlash drafting). Q8: current 36 B/block 5.306 GB/token -> 15.1 t/s cap; llama 34 B
  layout 4.99 GB -> 16.1 cap (measured 15.8 = 98% of ceiling); compact layout + BF16 proj
  4.962 GB -> 16.2 cap.
  -> The 4-bit quality-vs-bits question is the top project risk; Batch 0B sweep (Q4_0 0.58 KLD,
  Q4_1 0.53, Q4_K_M 0.38, Q4_K_S 0.40, Q5_K_M 0.11, Q6_K 0.037 vs UD-Q4_K_XL 0.0249 at 5.89 bits)
  shows static quants miss UD quality by 4-10x at comparable bits; Batch 0B-2 (imatrix dynamic
  allocation / target-bpw, BF16 source) must establish what is reachable at ~4.1-4.2 bits.
- **Batch 0 measured ceilings** (`docs/PERF_PROFILE.md`): DRAM read 80.5 GB/s (90% of 89.6
  theoretical); int8 dot4 6.1 T MAC/s median / 6.64 best in a simple 8-chain latency-limited
  loop with 1 warmup (ramp-contaminated lower-bound-ish; re-measure GEMM-shaped + coopmat in
  Batch 1); fp32 FMA 5.73 TFLOP/s (clocks not measured; empirical only); cooperative-matrix KHR
  available with 16x16x16 int8 (UINT8 x SINT8 -> SINT32/UINT32) + f16 configs (WMMA throughput
  TBD Batch 1). Q8 prefill target 6.3 T MAC/s sits at the measured dot4 figure -> coopmat-int8 or
  better dot4 scheduling required. Prefill profile: 82% matmul_q8t, 4.5% proj matmul_f32
  (prefill ~95 ms), 0.9% quantize, <1% attention at 61 tokens. Decode T=1 profile: 91% matmul_q8,
  ~10 ms/pass non-matmul dispatch latency (rmsnorm 3.8 ms, attn_scores 2.75 ms, quantize 1.25 ms,
  proj 1.5 ms).
- **Prefill is compute bound, with a weight-traffic roofline.** Per 512-token chunk, weight
  traffic = W_bytes x ceil(T/BM) (per matrix; weights ~27-44 MB each >> L2). For a 4096-token
  prefill at 1317-1567 t/s the chunk time is 512/1567 = 0.327 s (Q8) or 512/1317 = 0.389 s (Q4).
  With BM=64 each 512-token chunk re-reads the streamed weights 8 times (4.99 GB x 8 = 39.9
  GB/chunk; a 4096-token prompt = 64 passes over 4.99 GB = ~319 GB) -> 3.56 s at 89.6 GB/s ->
  ~1150 t/s bandwidth cap, below the Q8 target (1567) and Q4 target (1317; note Q4 streamed
  weights ~2.5-2.6 GB per the decode budget (~4.3 bits) would give ~160-170 GB -> ~2200 t/s at
  BM=64, so the binding constraint is the Q8 prefill target). Therefore **BM >= 192-256 for
  T<=512 chunks (weight re-read <= 2-3x; e.g. BM=256: 16 passes -> 80 GB -> 0.89 s -> ~4600 t/s
  bandwidth cap; leaving room for activation traffic + attention)** or a weight-stationary
  schedule (W tile held in shared/registers, loop over token tiles -> 1x W traffic; Q8 IRIS is
  36 B/32 weights = 1.125 B/weight: W tile 16 rows x 2560 x 1.125 B = 46 KB fits 64 KB shared but
  limits occupancy to ~1 WG/CU, 8 rows = 23 KB gives 2 WGs/CU). Activation
  X traffic is handled by L2 reuse (X tile for BM=256, IN=2560: ~737 KB at 1.125 B/weight; workgroups must be
  scheduled/ordered x-major so concurrent workgroups share the same token tile; verify L2
  behavior in profile; BN>=32-64 bounds X re-reads otherwise).
  Compute targets: Q8 1567 t/s = 6.3 T MAC/s; Q4 1317 t/s = 5.3 T MAC/s. Attention MACs at a
  4096-token causal prompt average ~0.19 B MAC/token (config: 35 sliding layers x 8 heads x 256
  dim x 512 window x 2 = 73.4 M + 7 full layers x 8 x 512 x 2048 avg x 2 = 117.4 M; max ~0.31 B
  at fully-filled seq) = ~4.7% of the 4.03 B matmul MACs per token. Nominal dot4 peak ~8.3 T
  MAC/s is provisional (RDNA3 dot4 rate not necessarily full rate) until Batch 0 measures it;
  coop-matrix may raise the ceiling. Fallback:
  CPU AVX-512 VNNI hybrid only if GPU ceiling is short (Batch 5, user-approved first).

## 4. Batches (each: implement -> correctness -> clean benchmark -> critic review -> report)

### Batch 0 - Instrumentation, microbenchmarks, and 4-bit quality sweep (parallel track 0B)
0A (engine profiling):
- Add `IRIS_PROFILE=1` to `iris-run`: Vulkan timestamp queries (fallback category CPU timing if
  unsupported) accumulating GPU ms per op class (q8 gemm prefill/decode, quantize, attn
  scores/softmax/value, rmsnorm, ple, gelu, rope, copy, other, submit/barrier overhead) for
  decode T=1 and prefill T=64/512, plus dispatch counts and small-shape timings (ple_gate/
  ple_proj/k_proj/v_proj) so split-K is decided on data.
- Add `iris-bench` tool: DRAM read/copy bandwidth (uint4 streaming over 256 MB-1 GB); int8 dot4
  GEMM peak (and fp16/fp32 FMA peak); cooperative-matrix probe via
  `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` (enumerate configs; compile+run
  16x16x16 f16/int8 if usable; record glslc GL_KHR_cooperative_matrix support); confirm glslc
  packed dot support (`GL_EXT_shader_integer_dot_product` builtins -> OpSDot/OpUDot/OpSUDot in
  spirv-dis).
- Acceptance: `docs/PERF_PROFILE.md` with per-op time split + measured ceilings (GB/s, T MAC/s),
  profile archived; actual achievable read bandwidth sets the byte budget in §2.
0B (offline 4-bit quality sweep - starts now, runs in parallel with Batch 1):
- Evaluate candidate quant schemes for KLD/PPL vs Q8 logits on wikitext-2 100 chunks using
  llama.cpp as evaluator: generate test GGUF variants (gguf-py writer / llama-quantize) and run
  `llama-perplexity --kl-divergence --kl-divergence-base baselines/quality/q8_logits.bin`:
  reference points Q4_0, Q4_1, Q4_K_S, Q4_K_M, IQ4_XS; then our custom block sizes, symmetric vs
  asymmetric, group 32/64/128, MSE-optimal per-block scale, and tensor-sensitivity-driven mixed
  precision.
- Produce bits/param vs KLD curve on streamed matrices; select format meeting KLD <= 0.0249 +
  same-top >= 94.4% within <= <= ~4.1-4.3 bits average over the 4.616 B streamed quantized params (explicit
  per-tensor bit ledger, including tied lm_head; PLE gather excluded from stream budget and may
  stay higher precision at no decode cost; per_layer_model_proj 55 MB BF16 fixed).
- Candidate GPU-friendly design (validate in 4B): symmetric int4 q in [-8,7], nibble plane with
  **interleaved packing**: byte j = (w_j | w_{j+4} << 4) for j=0..3 per 8-weight word, so
  `w & 0x0F0F0F0F` -> packed uint8x4 (w0..w3) and `(w>>4) & 0x0F0F0F0F` -> (w4..w7) match
  contiguous 4-int8 activation groups; one 32-bit weight word -> two packed uint8x4 words ->
  OpUDot/OpSUDot vs int8 activations (mixed signedness accelerated). Bias +8 correction is
  **per 4-element activation group**: unpacked dot = sum((q+8)*x) = sum(q*x) + 8*sum4(x), so
  the quantized activation 32-block header stores the 8 sub-group sums (8x int16 packed in 4
  u32 words; block becomes 13 u32 = 52 B per the exact layout pinned in §1; activation buffers
  tiny). Scale plane separate (f16 per 64 weights -> 4.25 bits; per 128 -> 4.125 bits;
  asymmetric adds min plane -> +0.25 bits at 64). Asymmetric (min-plane) variant: w = s*q + m;
  the correction becomes offset * sum4(x) (constant if storage offset is fixed; per-block
  min/zero-point derived otherwise; per-block sum32(x) is also available from the 8 group sums)
  — keep the general formula, do not inherit the +8 identity for asymmetric blocks.
- **Batch 0B-2 follow-up (after sweep shown in docs/PERF_PROFILE.md §3)**: quantify what quality
  is reachable near 4.1-4.3 bits with importance-matrix + dynamic precision allocation:
  run llama-imatrix on a calibration corpus (wikitext train slice or repo text), quantize with
  --imatrix and the new --target-bpw/--target-scoring dynamic allocator, ideally from a BF16
  GGUF source (convert safetensors once if time/disk allow) to remove Q8->Q4 requantization
  confound; also try IQ4_XS + imatrix. Report KLD/same-top/PPL curve vs bits to user.
- Acceptance: format + ledger chosen with measured KLD/same-top/PPL; go/no-go reported to user
  before Batch 4 (fallback: DFlash drafting phase or revised target with user).

### Batch 1 - Q8 prefill GEMM v2 (biggest single gap: 30 -> 300-1000+ t/s)
- First: extend `iris-bench` with a coop-matrix int8 (16x16x16 UINT8 x SINT8 -> SINT32) and f16
  microbench to measure WMMA throughput on 780M and validate GLSL coopmat usage; choose
  coopmat vs dot4 tiling for prefill. Also optimize BF16 `matmul_f32` (per_layer_model_proj; 4.5%
  of prefill) via a tiled f32/BF16 GEMM or promote to BF16 dot path.
- Replace `matmul_q8t` (8 tok x 1 row/workgroup, scalar int8 extraction, 8x 8-stage shared tree)
  with a tiled GEMM kernel whose tiling is derived from the §3 roofline:
  - BM >= 192-256 tokens (T<=512 chunks; weight re-read <= 2-3x) and BN >= 32-64 outputs with
    x-major workgroup ordering for L2 reuse of X, OR weight-stationary variant (BN=8/16 rows, W
    tile in shared, loop over token tiles, 1x W traffic) - decide from Batch 0 microbench/profile.
  - K iteration in 32-weight Q8 blocks; shared-memory staging for X blocks and W blocks;
    wave64-aware thread map (workgroup 256 threads = 4 waves; all workgroups full 64-lane
    waves, full-subgroup invocation guaranteed via subgroup-size-control: query/enable
    VK_EXT_subgroup_size_control, requiredSubgroupSize 64 or computeFullSubgroups feature);
    vectorized uint4 global loads.
  - Packed int8 dot (OpUDot/OpSUDot via GLSL ext; VOP3P dot4) for the 32 int8 products per
    block; block integer sum then float accumulate dw*dx as today; deterministic order.
  - Hoist activation quantization: quantize each activation tensor once per layer (share xq
    across q/k/v and gate/up with per-consumer offsets) instead of per mm_q8 call.
  - Sub-step (critic P1-6): optimize `quantize_q8.comp`: compute amax/scale/id once per block
    (one lane + shared broadcast; only one fp64 division pair per block instead of 32 lanes x2),
    element conversion without per-element fp64 (f32 multiply; verify bit-exact RNE vs current
    on large random + real activation samples, keep fp64 fallback if any mismatch; re-verify xq
    byte-identical to reference quantized dumps). Saves prefill overhead at 1500+ t/s.
  - Split-K for small shapes (ple_gate/ple_proj, k/v_proj) only if Batch 0 profile shows it
    matters.
- Correctness: block integer sums identical; logits KL vs CPU ref <= re-measured pre-batch value
  (§5); determinism; tiling validated via KL not assumed.
- Acceptance: short-prompt prefill >= 300 t/s first milestone (was 31); profile shows weight
  traffic <= ~3x W per chunk and X L2 hit behavior validated; then iterate to Batch 2 target.

### Batch 2 - Prefill GEMM v3 + attention kernels (long-context target)
- Iterate tiling/occupancy/dot4 scheduling based on profile; try cooperative-matrix path if Batch
  0 shows usable configs and it beats dot4; tune BM/BN/split-K/shared layout.
- Attention: fused flash-style kernel replacing S[T,NH,seq] materialization: per q-block x head
  workgroup, KV tile **BM_kv pinned to 16 (double-buffered 2x16 KB at D=512 f16=16 KB) or 32
  (single-buffer 32 KB), K and V sharing the same shared buffer sequentially** (total <= 64 KB
  with Q tile), online softmax in f32 (max/rescale/sum), sliding-window bounds, GQA head->kv
  mapping; preserves numerical closeness (documented order; KL checked). Faster T=1 decode
  attention: subgroup dot-reduce over D, parallel over kv blocks.
- Acceptance: 4096-token prompt reading >= 1317 t/s (Q4 tier) / >= 1567 t/s (Q8 tier) reached
  with Batch 1+2 kernels; attention share < ~10% at seq 4096 (profile).

### Batch 3 - Q8 decode kernel + dispatch/barrier/host-sync overheads (bandwidth saturation)
- Rewrite `matmul_q8` matvec: multi-row workgroups, uint4 coalesced weight loads, dot4 per
  block, wave64 subgroup reductions (`subgroupAdd`/shuffle, full-subgroup enabled as in Batch 1)
  instead of 8-stage shared tree with 8 barriers; one wave per output row (or 2 rows/2 waves);
  block sum order preserved.
- Descriptor/dispatch overhead: cache descriptor sets per (pipeline, buffer-set) instead of
  one allocation per dispatch (vk.cpp:388 today); lighter compute->compute pipeline barriers
  (COMPUTE stages only; SHADER_WRITE -> SHADER_READ|SHADER_WRITE) instead of broad masks; measure
  barrier/submit cost via --profile. Keep prefill flush guard for amdgpu gfx timeouts, grouping
  layers where safe (verify no gfx timeout).
- Host sync (critic P1-5): replace per-token `lm_head_rows` `cmd.flush()` + 1 MB logits
  readback stall: persistent mapped staging + vkQueueSubmit fence wait instead of full flush;
  evaluate GPU-side sampling (top-k/top-p/min-p/temp) to return only the sampled token id and
  cut the 1 MB readback; bench protocol uses sampling so GPU sampler must match the CPU sampler
  distribution/algorithm (deterministic w/ same RNG seeding sequence for bench comparisons).
- Layout compaction: repack Q8 weights in memory from 36 B/block (f16 scale stored in u32) to
  32 B data plane + 2 B f16 scale plane = 34 B/block (5.34 -> 5.05 GB streamed/token, matches
  llama.cpp's block size) before decode tuning; verify dumps/KL unchanged (dequant math else
  identical).
- Acceptance (revised after Batch 0 measured 80.5 GB/s ceiling): beat llama Q8 decode 15.8 t/s
  where the ceiling allows (34 B layout cap ~15.8-16.1 t/s at ~100% of measured BW; stretch
  parity+), prefill unchanged/improved; profile shows matmul bandwidth-bound; per-token
  overhead cut measured.

### Batch 4 - IRIS 4-bit format: quantizer, quality gate, kernels
- 4a: implement IRIS Q4 layout (`iris_format.hpp`: nibble plane interleaved per §4-Batch0B, f16
  scale plane [and optional min plane], per-tensor metadata for mixed precision) in
  `iris-quantize` (`--bits 4`, per-tensor ledger), streaming convert from safetensors.
- 4b: quality gate: generate 4-bit IRIS file; compare logits on 100 wikitext-2 chunks (chunked
  `run_logits`, avoid 4.3 GB buffer) vs (i) our archived IRIS-Q8 logits (re-baselined after
  Batches 1-3) and (ii) llama.cpp transfer numbers from 0B; report KLD, same-top, PPL; must meet
  KLD <= 0.0249, same-top >= 94.4%, PPL(kl) <= 118.85 (or the re-anchored equivalent per §5).
- 4c: Q4 kernels: decode matvec (streaming nibble planes + scales, uint4 loads, mask/shift ->
  two packed uint8x4 -> mixed-sign dot4 + per-4 subgroup bias fix -> scale -> subgroup reduce)
  and prefill tiled GEMM (reuse Batch 1/2 tiling; unpack overhead benchmarked; consider
  dequant-to-fp16 + coopmat if faster at prefill).
- Acceptance: quality gate met; decode >= 32.1 t/s; 4096 prompt reading >= 1317 t/s (clean window).

### Batch 5 - Final tuning, full matrix, gates & report
- Memory placement: keep hottest weights device-local (clean heap 12.9 GiB); evaluate moving
  gather-only PLE embeddings (~3.0 GB Q8 / ~1.6 GB Q4) to host-visible/GTT to free VRAM (no
  decode bandwidth cost; helps coexistence with athena services); VK_EXT_memory_priority;
  trim activation buffers; startup load speed (5.85 s vs 3.74 s: stream-convert at load; consider
  parallel load/mmap).
- Optional stretch with user approval: CPU AVX-512 VNNI hybrid prefill; DFlash drafting engine.
- Full clean-window benchmark suite (startup, prompt reading 4096, 5 prompts x 512 no-draft,
  follow-up cached turn, Q8 + Q4 tiers); update BASELINE.md/PROGRESS.md; final critic review.

## 5. Validation, quality-gate recalibration & measurement protocol
- Clean-window rule: scripts stop prod-llm + prod-embed + 4 timer units, restore via trap
  and verify active.
- Each batch: benchmark via scripts/bench_iris.py (1 warmup + 3 runs median, fixed prompts/seeds),
  `--profile` record, determinism check (2 identical runs), and G2 KL vs llama CPU Q8 ref
  (gate_kl tracks 2,100,200,300,400 tokens).
- **KL gate recalibration**: the per-batch G2 threshold is the re-measured pre-batch value (run
  gate_kl before the change; after the change require mean KL <= it + noise band, top1/top5 not
  worse). Report deltas; never silently accept drift.
- **Q8 reference re-baseline**: after Batches 1-3 (and before Batch 4's quality testing),
  generate and archive IRIS-Q8 logits on the fixed wikitext-2 chunks; measure IRIS-Q8 vs
  llama-Q8 KLD (transfer factor) once; report both absolute and transfer-adjusted numbers so
  the 0.0249/94.4% thresholds stay apples-to-apples. Offline GGUF evaluator (Batch 0B) remains
  the primary format-selection tool (same protocol as the llama.cpp baseline).
- Critic review after each batch: GLM-5.3 Flash (iris-critic) reviews diff + results until
  `VERDICT: AGREE`; batch outcome reported to user. Small diffs; only Iris-llm repo changes
  (plus clean-window service pauses restored).

## 6. Risks / open items
- 4-bit quality vs ~4.3-bit budget is the main risk -> resolved early in Batch 0B; fallbacks:
  DFlash drafting phase, or report revised decode target to user.
- Coop-matrix usable configs / glslc support unknown -> Batch 0 probe; fallback int8 dot4 (+
  optional CPU hybrid).
- `--profile` timestamp query support on RADV compute queues unknown -> fallback CPU-category
  timing (force flush per op in a debug build/profile mode).
- Attention numerical drift from flash online-softmax order (existing ~1e-4 vs llama CPU);
  KL gate recalibration catches regressions; G2 <0.001 gate remains separate later work.
- GPU power governor untouched (default boosts ~2.8 GHz; no sysctl/power changes without user).
- Memory budget when prod-llm/embed are active: allocator already budget-aware; clean-window
  numbers are the benchmark basis; coexistence behavior kept safe.

## 7. Immediate next step
Execute Batch 0A (profile + microbench) and start Batch 0B (offline 4-bit quality sweep) in
parallel; then Batch 1 with critic review between.

## Revision 3 - analysis of external RDNA3/gfx1103 review (verified on target-host)

Verified on device/header/sweep3:
- Subgroup control: RADV reports subgroup 32-64, subgroupSizeControl + computeFullSubgroups supported
  and now enabled (VkPhysicalDeviceVulkan13Features). Measured coopmat int8 peak: default wave64
  7.58 T MAC/s vs required wave32 (full subgroups) 7.77 T MAC/s -> wave32 is only ~+2.5% for WMMA
  (not 2x); still prefer wave32 for subgroup-reduction kernels (5 vs 6 steps) and latency.
- BDA: bufferDeviceAddress=true, shaderInt64=true, maxPushConstantsSize=256 (RADV): migrate kernels
  to VK_KHR_buffer_device_address style (GL_EXT_buffer_reference) passing 64-bit pointers via push
  constants; drop descriptor-set alloc/bind; enables static/reusable decode command buffers with
  pos/token-id in a mapped state buffer.
- per_layer_model_proj: 27.5M BF16-exact values (range 1.3e-9..0.379); FP16 roundtrip differs on
  4,723 elements (0.017%, tiny subnormal-range values). Better: store as BF16 in IRIS (55 MB vs
  110 MB F32) and reconstruct exact f32 by shift on load; keep f32 FMA (no fp16 numeric change).
  RDNA3 has no packed BF16 VALU and coopmat configs expose F16 (not BF16); fp16 WMMA for proj is
  optional/low priority (proj is <1% compute).
- Q4 bias simplification (review is right; previous 8x per-4 sums were unnecessary): affine
  w = s*u + m with unsigned nibble u in [0,15], f16 s and m per scale-group G; dot = s*sum(u*x)
  + m*sum(x). Only ONE scalar Sx per G needed (activation 32-blocks can carry their int16 sum in
  the unused upper 16 bits of word0; sum 4 blocks for G=128 -> zero extra bytes; no 52B block).
  Mixed signedness: OpSUDot(act signed, weight unsigned) - add a tiny GPU unit test for operand order.
- Asymmetric G=128 costs 4 + 32/128 = 4.25 bits total (same as symmetric G=64) and should close much
  of the KLD gap: G=64 asym = 4.5 bits; lm_head can use G=32 asym (5 bits) if KLD experiments
  justify the +63 MB vs G=128. Sweep3 (300-chunk imatrix) barely changed KLD (tb44 0.1066->0.1049,
  km 0.1515->0.1508) -> calibration size is not the lever; asymmetric scale+min + allocation is.
- Q8 block 64 (66 B/64w = 8.25 bpw vs 8.5) saves ~3% decode bytes and halves WMMA scale flushes, but
  changes weights vs Q8_0 GGUF reference -> quantify KLD vs CPU ref and re-baseline parity gate (or
  keep block32 parity tier + block64 fast tier documented separately).
- FlashAttention-2 with coopmat F16 (16x16x16 -> f32 accum config exists): strict sliding-window KV
  range [max(0,q0-512), q_end] for the 35 sliding layers (naive kernel currently loops full seq and
  masks, wasting ~87% of sliding attention work); share KV tiles across 4 GQA q-heads. FP16 QK/PV
  changes logits vs CPU ref -> keep exact-integer/f32 kernels as parity reference, measured fast-tier
  KL vs ref and vs llama Vulkan envelope (~0.005).
- DFlash: ridge point 7.8T/80.5GB/s ~95 MAC/B; Q4 decode arithmetic intensity ~1.6 MAC/B => ridge
  ~60 tokens -> verifying block 8-16 draft tokens is still bandwidth-bound (~same weight read as 1
  token). DFlash elevated from fallback to core multiplier (block 8, taps [5,11,17,23,35], SWA 1024,
  mask id 4); needed to robustly exceed 1.5x vs llama (draft baseline 34-52 t/s too).
- No standard Vulkan/GLSL non-temporal load hint for L2 (2MB claim unverified/AMD docs); rely on
  x-in-shared/register per WG + workgroup ordering rather than cache hints.
- Reviewer execution order adopted with notes: Batch 2 = FA2 WMMA F16 + strict window + GQA +
  K=64/128 scale-block WMMA GEMM + LDS double-buffering/swizzle; Batch 3 = wave32 subgroup kernels,
  BDA + static command buffers + fusions (add+rmsnorm+quantize; gate+up+geglu; independent q/k/v and
  gate/up no-barrier) + Q8 layout/sampling; Batch 4 = Q4 asymmetric G=128 format/kernels +
  DFlash drafting integration. Sweep3 results recorded in PERF_PROFILE §5 (addendum).

## Revision 4 - fixes from technical follow-up (G=128 activation alignment, FA2 layout, Q4 ledger)

1. BUG FIX (G=128 weight vs G=32 activation scales): exact dot over 128 weights with affine
   w = s_w*u + m_w and per-32 activation blocks (d_x,b, q_b, S_x,b) is
   s_w * sum_b d_x,b*U_b + m_w * sum_b d_x,b*S_x,b -> U_b cannot be summed across differing
   d_x,b, and S_x,b cannot be summed before weighting by d_x,b. Fix for the Q4 path:
   **G=128 activation quantization** (one f16 d_x + one int16 S_x per 128 activations; max
   |sum q| = 128*127 = 16256 < 32767). Block layout: 32 data words (128 int8) + 1 header word
   (low16 f16 d_x, high16 int16 S_x) = 132 B per 128 = 8.25 bits/activation (smaller than current
   36 B/32 = 9.0 bits). Then 8 consecutive K=16 WMMA accumulate in int32 exactly, followed by
   s_w*d_x*U + m_w*d_x*S_x. Mandatory KLD test on down_proj (post-GEGLU channel outliers):
   if G=128 activations degrade it, use G=64 (4 WMMA/flush, 4.5-bit weights) or keep G=32
   activations only for down_proj (Option B: flush every K=32 + per-block d_x,b*(s_w*U_b+m_w*S_x,b)).
   Q8 parity path stays block32/block32 (unchanged reference semantics; Q8 block64 deferred).
2. FA2 layout pinned (verified register/LDS math): wave32 subgroup (required size 32 + full
   subgroups); M=16 tile = 4 GQA heads x 4 query tokens (same KV head/bounds; 4x KV reuse, no
   extra O regs). Split D across waves: D=512 -> 4 waves (128 threads/WG, each wave owns
   D_sub=128: O fragment = 16x128 f32 /32 lanes = 64 VGPRs/thread); D=256 -> 2 waves
   (D_sub=128, same 64 VGPRs/thread). QK^T: per-wave partial 16x16 f32 S reduced across waves
   via 4x16x16 f32 LDS (4 KB) before online softmax. K/V LDS aliasing: Bc=16 at D=512 f16 =
   16 KB; load K -> S=QK^T -> barrier -> overwrite same buffer with V -> O+=PV; Q kept in
   coopmat fragments (8 K16 steps = ~32 VGPRs/wave). Total LDS ~21-24 KB -> >=2 WGs/CU.
   Strict sliding-window KV range [max(0,q0-512), q_end] for the 35 sliding layers.
3. Coopmatrix configs (verified from enum): both orders exposed: A=UINT8,B=SINT8 and
   A=SINT8,B=UINT8 -> SINT32/UINT32 (plus SINT8xSINT8, UINT8xUINT8, F16xF16->F32). No transpose
   trick required; still add an OpSUDot operand-order unit test. Nibble packing verified:
   (lo_0,hi_0,lo_1,hi_1) yields contiguous K=16 bytes after mask/shift unpack.
4. Static decode CB + BDA: split-KV decode attention with fixed grid (e.g. 6 splits x 2 KV heads
   = 12 WGs, each reads pos from mapped state buffer and early-exits if empty, then small combine
   pass) keeps all 12 CUs busy at seq 4096 with static dispatch dimensions. BDA declarations
   readonly + buffer_reference_align=16; check VGPR/SGPR via RADV_DEBUG=shaderstats.
5. DFlash verify: Q4 G=128 (0.531 B/w) x T=8 -> 15.1 MAC/byte; at 80.5 GB/s compute demand is
   ~1.22 T MAC/s (~20% of dot4 ceiling). Use a dedicated skinny multi-token T=8 dot4 matvec
   (load 8 quantized x vectors into LDS/VGPR once, stream weights directly from DRAM with
   coalesced uvec4, no weight LDS write-back), not BM=128 WMMA (M=16 waste). Budget:
   verify ~34 ms + draft (5-layer + shared lm_head) ~8-12 ms -> ~42-46 ms/cycle; tau = 1 +
   accepted_draft -> tau 3-4 => 65-90 t/s effective.
6. Q4 KLD gap plan: keep L22/L23 k_proj/v_proj at Q8_0 (7.86 M params -> ~4 MB, ~0.16% of
   stream; KV shared by 18 downstream layers); bit-ledger promote lm_head (G=32 asym 5 bits =
   +63 MB vs G=128), full-attn o_proj/v_proj and ffn_down layers 0/1/40/41; compress middle
   ffn_gate/up (largest share ~2.0 B params) to G=128 asym 4.25 (or test 3.5-bit) to keep avg
   <= ~4.3-4.35 bpw. Evaluate candidate ledgers offline by fake-quantizing weights to BF16/F16
   GGUF (our affine scheme simulated) and running llama-perplexity --kl-divergence-base
   q8_logits.bin before implementing engine kernels. Skip Q8 block64 (only ~0.4-0.5 t/s gain,
   complicates parity gate).

## Revision 5 - final pre-implementation sign-off locked (Batch 2/4 format + kernel specs)

1. Q4 G=128 activation buffer = split-plane (SoA), never 132B interleaved blocks (132 % 16 = 4,
   breaks uvec4/buffer_reference_align=16 & coopMatLoad strides):
   - xq_data: contiguous int8 [T, K] (rows 128B aligned since all IN are multiples of 128;
     K=2560/10240/2048/4096/256 all /128 exact).
   - xq_meta: contiguous uint32 [T, K/128], low16=f16(d_x), high16=int16(S_x) (max |Sx| = 128*127
     = 16256 < 32767). Matches weight split-plane (nibble data plane 4 bits + f16 scale/min plane
     per 128 group; meta row stride K/128*4 B multiple of 16 for all but ple_proj K=256 (8B),
     handled scalar/small path).
2. FA2 layout: single kernel family wave32 (requiredSubgroupSize=32 + full subgroups), WG=128
   threads (4 waves), M=16 tile = 4 GQA heads x 4 query tokens; split D across 4 waves (D_sub=128
   for D=512 and 64 for D=256 - note D=256 uses 4 waves x D_sub=64 i.e. 4 K16 steps, O slice
   16x64 f32 = 32 VGPRs/wave; D=512 => 8 K16 steps, O 16x128 = 64 VGPRs/wave). v_wmma f16
   fragments duplicated across lane halves cost ~8 VGPRs/lane per 16x16 A/B fragment -> keep Q in
   LDS (16x520 f16 = 16.6 KB) rather than 64 VGPRs of live A fragments; recheck RADV_DEBUG=
   shaderstats after compile; fallback/keep 1-2 A fragments live only if stats allow.
   LDS row stride padded +8 f16: D=512 -> 520 f16 (1040 B, 16B aligned, breaks 128B bank
   aliasing); D=256 -> 264 f16 (528 B). LDS budget: Q 16.6 KB + K/V alias 16.6 KB + Sreduce 4 KB
   + P 0.5 KB ~= 38 KB/WG (<=64 KB per-WG limit; check WG/CU occupancy via shaderstats).
   K/V alias sequentially: load K -> S=QK^T -> barrier -> overwrite same buffer with V -> O+=PV.
   FA2 implementation note: WMMA f32 accumulators cannot be row-rescaled in place without
   store/load; use two-pass per tile (pass1 row-max over KV, pass2 exp/P + PV accumulate into
   persistent f32 coopmat O fragments, final normalize by l) = 1.5x attention MACs (attention is
   ~5% of prefill MACs) and preserves exact fp32 softmax scaling before f16 cast of P in [0,1].
   Numerics checks: sliding condition is q - k < 512 (our existing bounds lo=qpos+1-sliding,
   inclusive self); verify max|Q|,|K| < 65504 before f16 cast (q_norm/k_norm); scale/mask/sum in
   f32; softmax scale=1.0.
3. Decode attention split-KV only for the 7 full-attention layers (D=512): static 6 splits x 2 KV
   heads = 12 WGs + small combine dispatch. 35 sliding-window layers: single-pass decode kernel
   (no combine/barrier), 2-8 WGs with 4 wave32s/WG splitting the <=512-token window (128 tokens/
   wave) and one LDS online-softmax reduction. (Decode KV traffic at seq 4096: ~112 MB/token for
   7 full layers + ~35 MB/token for 35 sliding = ~1.8 ms minimum at 80.5 GB/s -> split-KV matters.)
4. Batch 2 Q8 block32 WMMA: use a 2x2 (or 2x4) C-accumulator tile per wave so WMMA issue
   interleaves with the every-2-K16 int32->f32 scale flush and amortizes d_x/d_w loads; accept
   ~5.5-6.0 T MAC/s cap for Q8 block32, move on once FA2 + Q8 WMMA beat llama prefill; full
   ~7+ T comes from Q4 G=128 (8 WMMA/flush).

Implementation progress this batch:
- Applied strict causal/sliding-window loop bounds in attn_scores.comp, softmax.comp (extended
  PC with NH/pos0/sliding; residue-aligned start preserves exact per-thread summation partition
  -> bit-identical results), attn_value.comp (extended PC; kv loop restricted to [lo,end)).
  Verified KL unchanged bit-for-bit (meanKL 0.00379278, top1 5/5).
  Timing: prefill 61tok 179.0 t/s, 136tok 193.6 t/s, 4096-tok prompt reading 66.3 -> 70.8 t/s
  (57.9 s). Remaining ~35 s is scalar attention (3 kernels ~22 G MAC/s effective) -> WMMA FA2 is
  the next implementation step.

## Revision 6 - Batch 2 review: Amdahl profile, quantize rewrite, Q8 WMMA architecture locked

T=4096 profile baseline (before quantize rewrite, logs/profile_4096_before.log): kernel 14.01 s
(matmul_q8_tiled 8.42 s 60.1%; fa2_d512 2.54 s 18.1%; quantize_q8 1.22 s 8.7%; fa2_d256 0.73 s
5.2%; rmsnorm 0.42 s; gelu_mul 0.27 s; add 0.17 s; matmul_f32_tiled 0.15 s).
After quantize rewrite + hoist (logs/profile_4096_after_quant.log): kernel 13.48 s, timing 276.5
t/s (14.81 s); quantize_q8 -> 239.8 ms (5.1x; hoisted q/k/v and gate/up + wave32 zero-LDS
clustered-max kernel, per-block one fp64 div pair + f32 multiplies validated bit-identical:
parity gate 0.00379278 exact, FA2 gate 0.00543136 exact). Remaining at 4096: matmul_q8_tiled 8.76s
65%, fa2_d512 2.64s 20%, fa2_d256 0.71s 5%, rmsnorm 0.42s 3.1%, gelu_mul 0.29s, quantize 0.24s,
add 0.17s, f32_tiled 0.15s. Target 2.61 s means GEMM must reach ~7+ T MAC/s AND non-GEMM
(attention 3.35 s + other ~1.3 s) must shrink to ~0.5 s -> FA2 scaling follow-ups required too.

Q8 WMMA GEMM (next kernel) locked per review:
- DRAM intensity math: Q8 36 B/32w = 1.125 B/w; BM=64 hard wall = 64/1.125*80.5 = 4.58 T MAC/s;
  BM=128 clears = 9.16 T (> 7.77 T WMMA peak). MAX_T=128 chunking streams layers 3.945B*1.125 =
  4.44 GB/chunk x32 chunks = 142 GB = 1.76 s at 80.5 GB/s (target budget 2.61 s) -> raise MAX_T to
  256/512 (~12-24 MB extra scratch; b_scores 19->75 MB etc fits) + N-major strip or 2D-swizzled
  workgroup scheduling so 2-4 M-tiles share the same BN weight strip in L2.
- Tile: WG 256 threads = 8 wave32s (4x2 wave grid), BM=128 tokens x BN=64 outputs, KB=32 (one Q8
  block = two SINT8xSINT8->SINT32 16x16x16 WMMA). Each wave owns 2x2 C-tiles (32x32): 4 f32 C
  fragments (32 VGPR) + 4 i32 tmp (32 VGPR) + A/B int8 frags (~8 VGPR) ~= 96-112 VGPR -> no spills,
  2 WGs/CU.
- Split-plane LDS staging double-buffered: unpack 36 B/block global layout (word0 f16 scale + 8
  packed int8x4 words) to int8 data plane + f32 scale plane:
  lds_A[2][128][36B] (4.6 KB/buf) + lds_scale_A[2][128] f32 + lds_B[2][64][36B] (2.3 KB/buf) +
  lds_scale_B[2][64] f32 -> ~15.3 KB total. Row stride 36 B (9 dwords, gcd(9,32)=1 -> no bank
  conflicts) vs 48 B (16B aligned for uvec4) -> microbench both. Global 36 B/block is misaligned
  for uvec4 -> load 9 uint32 words per block row across threads.
- Zero-LDS int32->f32 scale flush: verify lane->(row,col) mapping of the RDNA3 wave32
  v_wmma_i32_16x16x16_iu8 accumulator (8 c_i32 VGPRs per lane; expected constant row = l%16 and
  col = 2*k + l/16) by coopMatStore(RowMajor) dump probe + runtime startup self-test; then per
  K=32 block load d_a(row)/d_b(col) directly into registers from LDS scale planes and do
  c_f32 = fma(float(c_i32), d_a*d_b, c_f32) purely in VGPRs (zero LDS round-trips/barriers),
  interleaving scale flush with next K-block WMMA/coopMatLoad from the alternate buffer.
- Q8 block32 flush ceiling ~5.5-6.0 T MAC/s accepted; don't over-invest once FA2+Q8 WMMA beat
  llama prefill; rely on Q4 G=128 (8 WMMA/flush) for the 7+ T ceiling.
- FA2 scaling follow-ups after Q8 WMMA: at 4096 fa2_d512 2.64 s + fa2_d256 0.71 s = 3.35 s (24.9%
  of kernel time; fa2_d512 past the 20% threshold) -> (1) Bc 16->32 on fa2_d256 (LDS 22.5->~31 KB),
  (2) process 2 M-tiles (8 query tokens x 4 GQA heads) per K/V load on fa2_d512, (3) reduce
  staging/barrier/softmax overheads (single-pass alternatives considered; two-pass currently 1.5x
  attention MACs). rmsnorm/gelu_mul/add/f32_tiled (~1.0 s combined at 4096) also need fusions or
  rewrite (rmsnorm 9664 dispatches, gelu 0.29s, add 0.17s) to fit the target budget.

## Revision 7 - Revision 6 review locked (targets, Q8 WMMA traps, FA2 DRAM, fusions)

1. Realistic prefill targets: Q8 block32 4096 prefill -- compute floor 16.17 T MAC / 7.77 T peak =
   2.08 s; at 5.5-6.0 T GEMM takes 2.70-2.94 s -> realistic total ~3.4-3.7 s = ~1100-1200 t/s
   (beats llama Q8_0 1045 by ~10-15%); do not chase 1567 t/s on Q8 block32. Q4 G=128 (8 WMMA per
   scale flush, ~6.5-7.0 T) -> ~2.3-2.5 s GEMM -> total ~3.1-3.3 s = ~1240-1320 t/s, reaching
   ~1.5x over llama UD-Q4_K_XL (878) as primary goal. Move to Batch 3/4 once Q8 GEMM hits 5.5-6.0 T.
2. Q8 WMMA implementation traps:
   - Coalesced global loads: 8 contiguous threads per row (KB=32) covering the 8 packed int8x4
     words as a 32 B burst + lane0 scale word; preferred KB=64 variant (16 threads/row, 2 blocks =
     72 B contiguous) computing block0 (2 WMMA + in-reg flush) then block1 before next barrier:
     halves K-loop barriers, double-buffered LDS ~30.6 KB, still bit-exact block32.
   - Lane mapping: RDNA3 wave32 v_wmma likely col=lane%16 (constant/lane), row=2k+(lane/16) (may
     be transposed by RADV RowMajor lowering) - pin via coopMatStore(RowMajor) dump probe + startup
     self-test before trusting hardware mapping. Scale reuse per 2x2 C-tile: constant-axis scale
     loaded once per C-tile (2 scalars), varying-axis 8 values loaded once per pair and shared
     across sibling tiles -> 18 LDS scale reads per 2x2 flush instead of 64.
   - MAX_T=512 directly (not 256): 8 chunks at 4096 -> weight DRAM floor 1.76 -> 0.44 s; per-chunk
     dispatches /4 (rmsnorm 9.6k -> 2.4k). Lazy-allocate b_scores (75 MB) only when IRIS_REF_ATTN=1
     (unused under FA2). Zero-math L2 swizzling: gl_WorkGroupID.x = m_tile (0..3), .y = n_tile so
     the 4 M-tiles of a BN=64 weight strip (147-590 KB over K=2048..8192) co-run across 12 CUs
     inside 2 MB L2 (~4x weight reuse).
3. FA2 at T=4096: current fa2_d512 2.64 s / fa2_d256 0.71 s; KV DRAM footprint high + sync overhead.
   Multi-wave M-tiling (keep every wave's O tile at 64 VGPR):
   - fa2_d512: 256 threads = 8 waves (2x4 grid: M=32 = 8 q-tokens x 4 GQA heads, D_sub=128,
     Bc=16); each wave owns 16x128 O (64 VGPR); K/V tile shared by 2 M-tile wave-rows -> halves KV
     loads; LDS Q 33.3 KB + K/V 16.6 KB + S_reduce 8 KB = 57.9 KB (<64 KB, 2 WGs/WGP).
   - fa2_d256: 256 threads (4x2 grid: M=64 = 16 q-tokens x 4 GQA heads, D_sub=128, Bc=16): cuts KV
     loads 4x (~3% sliding overlap overhead); LDS Q 33.8 + K/V 8.4 + S_reduce 8 = 50.2 KB. Benchmark
     vs Bc=32 (~42 KB) variant.
   - Schedule grid.x=q_tile, grid.y=kv_head so concurrent WGs share kv_head / KV L2 set.
   - Barriers 6->4 per block (pass2): after S store barrier, K is dead -> load V into KV buffer in
     the same phase as softmax; softmax all-thread via subgroupClusteredMax/Add(...,8) (8 lanes/row
     x 2 Bc elems) eliminating thread-subset softmax + LDS barrier pattern like quantize_q8.
4. Elementwise 1.12 s at 4096 is FP32 DRAM traffic (~55-65 GB). Two fusions prioritized after
   WMMA/FA2: (a) gelu_mul + quantize_q8 (read gate+up, write xq directly; removes ffn_act f32 ~14 GB
   ~175 ms); (b) add_inplace + rmsnorm + quantize (update residual, norm, quantize in one pass;
   removes ~17 GB ~210 ms). MAX_T=512 + fusions -> elementwise ~0.40-0.45 s. Optional later: f16
   gate/up GEMM outputs if KL-safe.
Planned batch order (each awaits iris-critic at high effort before code and after diff):
  Batch 2c: lane-map probe + self-test -> Q8 block32 WMMA GEMM (BM128xBN64, 8 waves, coalesced
            KB64 load variant, split-plane double-buffer LDS, in-register scale flush) + MAX_T=512
            + lazy b_scores + m/n scheduling; verify parity/KL/determinism; benchmark 4096.
  Batch 2d: FA2 multi-wave multi-M tiling + barrier/softmax rework; benchmark 4096.
  Batch 2e: elementwise fusions (gelu+quantize; add+rmsnorm+quantize) + rmsnorm/f32 cleanup.
  Batch 3: decode (BDA/static CB/fusions/wave32/layout compaction/sampling).
  Batch 4: Q4 G=128 affine format + kernels + DFlash drafting.

## Revision 8 - addressing Batch 2c review REQUEST_CHANGES (must-fix)

- P0-1 matmul_f32_tiled T>128: add m-tile grid dimension (grid.y = ceil(T/128), shader tbase =
  gl_WorkGroupID.y*128; guards t<T on load/write) and remove the tin<=128 host guard for both
  matmul_f32_tiled and the matmul_q8_tiled fallback (same tbase change). Batch 2c includes this
  before raising MAX_T=512. Add a test with T=136/512 to verify all token rows.
- P0-2 lazy b_scores: decode T=1 always uses the scalar attention path and needs b_scores. Allocate
  always at least 1 row: size = (IRIS_REF_ATTN ? MAX_T : 1) * n_heads * MAX_SEQ * 4 B (decode
  147 KB at max_seq 4608; full ref path 75 MB / 134 MB at 8192). FA2 path never touches b_scores.
- P1-3 bit-exact: use non-FMA flush `acc = acc + float(s)*(dw*dx)` with block order ascending
  (identical to matmul_q8_tiled.comp); scale conversion via the existing f16_to_f32 subroutine;
  verify bit-exactness via logits/dump equality before claiming it.
- P1-4 startup self-test as a hard gate with automatic fallback: at Model::load run a known tiny
  Q8 GEMM (e.g., T=32, IN=128, OUT=64, deterministic host-generated blocks) through the WMMA
  kernel, compare bit-exact against a host integer/float reference; on mismatch log + set
  wmma_ok=false and route all Q8 matmuls to matmul_q8_tiled (no assertion/crash). The lane-map
  probe uses coopMatStore(RowMajor) dump to derive the mapping used in code; runtime self-test
  verifies end-to-end. Record RADV_DEBUG=shaderstats for the new GEMM as a gate (0 VGPR/SGPR
  spills, target 2 WGs/CU) like FA2.
- P1-5 targets restated: Batch 2c acceptance = GEMM >= 5.5-6.0 T MAC/s + parity/determinism/
  self-test. Realistic full-stack forecasts after 2c-2e: Q8 ~1000-1150 t/s (layer MAC floor 16.4 T
  incl PLE = 2.11 s at 7.77 T peak; non-GEMM realistic floor ~1.0-1.3 s), Q4 G=128 ~1150-1250 t/s;
  the user's strict 1.5x Q4 prefill target (1317 t/s) remains the objective but needs additional
  non-GEMM cuts (attention 2d + fusions) to reach. Remove the incorrect rmsnorm dispatch-count
  benefit claim (MAX_T lowers CPU/driver dispatch overhead only; GPU work invariant).
- P2: partial M-tile hygiene: invalid rows zero BOTH int8 data and f32 scale planes; epilogue
  t<T/o<OUT guards; add synthetic odd-shape test (e.g., T=136 tail tile, partial tile). Loader
  mapping pinned for first implementation as KB=32 (8 lanes/row: lane0 loads scale word0 + extra
  word8, lanes1..7 load words1..7; 9-word row; scatter words to int8 data plane at 4B spacing and
  f16->f32 scale plane). KB=64 variant (2 blocks per iteration, 18 words/row) implemented after
  KB=32 parity and benchmarked; row stride 36 B (conflict-free, 4B-aligned) vs 48 B (16B aligned)
  tested in a microbench first; do not claim conflict-free for 18-word stride. Share the WMMA/tiled
  dispatch chooser between mm_q8 and lm_head_rows. 2d: FA2 gate re-baseline protocol; pin exact
  4-barrier placement (V load overlapped into softmax phase); record occupancy at 57.9 KB LDS.
  L2 strip note: down_proj BN=64 strip = 737 KB (K=10240); 4 concurrent strips 2.9 MB > 2 MB L2
  -> ~3x reuse there, ~4x for smaller-K matrices.


---

## Revision 9 — Batch 2c-2 as implemented (chunk128 WMMA Q8) and next-batch proposal

### What shipped (bit-exact with prior gate)
- `src/shaders/matmul_q8_wmma.comp`: Q8 block32 SINT8 WMMA GEMM, unit **BM=128 tokens x BN=64 outputs**,
  WG=256 (8 wave32, 2x2 C fragments/wave, 4x2 wave grid), **N-inner layout** (`grid.x=n_tiles, grid.y=m_tiles`).
- Shared layout: single-buffered **BK_STEP=4 Q8 blocks (K=128 per outer iteration)** in one combined
  `uint sD[ROWS][36]` plane (A rows 0..127, B rows 128..191; 4x8 data words + 4 pad words = 144 B rows,
  16-byte aligned) plus `float sSc[ROWS][4]`; no double buffer. Per chunk: compute 4 blocks (DO_BLOCK 0..3),
  barrier, load next chunk (global->shared), barrier.
- Loader: 8 lanes/row; lane l loads data word l+1 for each of 4 blocks; lane 0 loads 4 f16 scale words,
  converted by branchless bit-exact `f16_to_f32`; scalar shared stores (stride 36 in uint words).
- Compute: explicit fragment variables (no coopmat arrays), 2 K16 WMMAs per block into int32 ci, then
  in-register flush with `fma(float(c), ras*cb, accf)` (explicit FMA; matches previous tiled kernel's FMA
  contraction bit-exactly; `precise` non-FMA version shifted KL 0.00379->0.00454 and was rejected).
- Host: `Model::q8_gemm()` shared dispatcher; WMMA selected when `wmma_ok && IN%128==0 && OUT%64==0 && T>=2`,
  fallback chain `matmul_q8_tiled` (IN%128==0) -> `matmul_q8t` -> scalar `matmul_q8`. Startup self-test
  `selftest_q8_wmma` (T=32,IN=128,OUT=64 deterministic Q8 data, bit-exact vs fmaf host reference) sets
  `wmma_ok`; failures fall back automatically. `lm_head_rows` and all forward matmuls share `q8_gemm`.
- Experiments that drove the final layout (all measured warm, best-of-20 medians, standalone synthetic bench):
  - `uint` shared pointer for coopMatLoad works with stride in uint words (earlier probe failed due to a
    probe copy-stride bug); stride 9/11/13/15/17 caused severe bank/alignment stalls (~1.7 T),
    even strides reached ~3.8-4.0 T; stride 36 (4 blocks + 4 pad) chosen.
  - chunk128 vs double-buffered pair64 (stride18): chunk128 3.56-3.73 T vs pair64 3.25-3.60 T.
  - N-inner grid (`x=n_tiles,y=m_tiles`) 3.56-3.73 T vs M-inner 3.09-3.13 T.
  - compute-only (shared loaded once): **4.7-4.9 T**; loader+barriers add ~0.7-1.0 ms (~28%).
  - VGPR 128 -> 8 subgroups/SIMD (pre-sched 111); Sgpr spills 0, scratch 0. `uvec4` B pointer showed no gain.
  - explicit acceleration-stack: wg512/16-wave low-acc variant 2.4 T; swizzle8 3.36 T; lregs loader 3.73 T.
- Tests on target-host (clean window): self-test PASS mismatch=0; `IRIS_REF_ATTN=1` gate tag b2c2_chunk128_ref
  meanKL=0.00379278 maxKL=0.00752753 top1=5/5 (identical to previous tiled gate); FA2 gate 0.00543136
  identical; logits bit-identical across runs.
- Perf: prefill562 **454.75 t/s** (1235.8 ms, up from 341.2 t/s); prefill4089 **412.43 t/s** (9914.3 ms,
  up from 316.8 t/s / 12.93 s); profile562 matmul_q8_wmma 841.7 ms (was 1237.6 ms tiled); profile4089
  matmul 5253.1 ms (55.5%), fa2_d512 2189.7 ms (23.1%), fa2_d256 584.8 ms, elementwise ~1.2 s.

### Deviations from Rev 8 (documented for review)
- Rev 8 specified double-buffered split LDS KB=32/64 with in-register prefetch. Implementation uses single
  buffer BK_STEP=4 (K=128) + explicit barrier after compute, based on above empirical results
  (bank-conflict alignment + barrier/loader amortization). Register-prefetch variants raised VGPR to 208 /
  occupancy 4 and regressed; deferred.
- WMMA still below Rev6 realistic 5.5-6 T target (3.56-3.73 T standalone full kernel).

### Proposed next batch (needs critic AGREE before code)
1. Batch 2c-3 micro-opts of chunk128: test llama-style magic-bias two-fma flush for speed (only if gate
   parity shift is explicitly accepted; default keep exact gate); investigate loader/barrier overlap
   without VGPR>128; test larger N tile only if LDS/occupancy math holds.
2. Batch 2d FA2: attack 2.19 s d512 (full attention) and 0.58 s d256 at T=4089 (DRAM floor ~1.19 s total);
   evaluate lowering LDS occupancy pressure / KV reuse, or online-softmax to remove duplicated QK pass and
   2nd K load; plan detailed after critic input.
3. Elementwise fusions: `gelu_mul + quantize_q8`, `add_inplace + rmsnorm + quantize_q8` (profile 4089:
   rmsnorm 428 ms, quantize 254 ms, gelu 282 ms, add 191 ms, scale 40 ms = 1.19 s total).
4. Then Batch 3 decode (unchanged plan), Batch 4 Q4 G=128 format/kernels (the main apples-to-apples target).


---

## Revision 10 — Response to iris-critic review of Rev9 (plan changes only; no code written after review)

### 1. Acceptance criterion re-baseline (P1-1)
- Empirical WMMA ceiling on this GPU: microbenchmark (wave32 required subgroup, 2048 WGs, 8 independent
  int8 mulAdd chains, 4096 iters) = **7.77-7.82 TMAC/s**. This is the hard SINT8 WMMA ceiling for the 780M
  (RADV PHOENIX, 12 CU, 2.8 GHz).
- Practical Q8 block32 kernel ceiling: per wave per Q8 block32 = 8 WMMA (32768 MAC), 8 coopMatLoad, 32-element
  flush (32 cvt + 32 mul + 32 fma = 96 VALU) + 18 LDS scale loads; compute-only measured (shared preloaded,
  no loader, 1 barrier/chunk) = **4.70-4.88 TMAC/s = 60-63% of the raw WMMA ceiling**, limited by VGPR 128
  -> 8 subgroups/SIMD occupancy and instruction mix. Realistic compute-core ceiling with optimized flush is
  ~5.0-5.3 TMAC/s (magic-bias two-fma would save ~15% of flush ops; full-kernel ceiling with hidden loader
  ~4.2-4.7 TMAC/s).
- Restated Batch 2c acceptance (replaces Rev8's 5.5-6.0 T): standalone full kernel >= 3.5 TMAC/s AND
  compute-only core >= 4.7 TMAC/s, self-test bit-exact, end-to-end gates bit-identical, prefill4089 >= 410 t/s.
  Stretch (2c-3, only if gate policy permits): full kernel >= 4.0 TMAC/s.
- Consequence for standing goals is quantified in §5 below.

### 2. 2c-3 test & robustness requirements (P1-2, P2-1/2/3/5)
- Extended `selftest_q8_wmma` must run two shapes:
  (a) T=32, IN=128, OUT=64, yscale=1.0 (current);
  (b) **T=136, IN=256 (nb=8 -> nchunks=2), OUT=128 (n_tiles=2), yscale=0.75**: exercises gm=gn=0 and gn=1,
      m_tiles=1..2, all wave_m 0..3 including tail rows 128..135 and zero-padded rows 136..255, multiple
      chunks, and non-unit yscale.
- Fill data must include: a normal-scale row, an all-zero-scale row (scale 0, data zeros), and a subnormal
  f16 scale row (min subnormal 0x0001 and a near-max subnormal e.g. 0x03FF) to exercise the branchless
  `f16_to_f32` subnormal path. Host reference stays `std::fmaf(float(sumi), scaleW*scaleX, acc)`; require
  exact match (bits) on both shapes.
- `q8_gemm` WMMA branch: add explicit debug guard/log if `(in % 128) != 0` (must never reach kernel with
  truncated nchunks) rather than silent truncation.
- Wrap `p_matmul_q8_wmma` pipeline creation in try/catch -> `wmma_ok=false` + fallback (documented contract:
  creation failure falls back; loadp failure of other pipelines still fatal).
- Direct parity evidence (P2-3): add an `IRIS_NO_WMMA=1` debug switch (or build-time forced path) so a
  pre-2c-3 tiled-vs-WMMA logits run can be `cmp`'d bit-for-bit and recorded in PERF_PROFILE.md before any
  flush change is considered.

### 3. Batch 2d FA2 plan changes (P1-3)
- First implementation option (numerics-preserving, default): **two-pass QK-once with global score cache**.
  Pass 0 computes QK once per KV block, applies scale/mask, and writes the 16x16 float masked scores (1 KB)
  to a per-WG global scratch slab (layout `[wg_row][seq_kv]` floats; total scratch = T * n_heads * seq *
  4 B, e.g. 67 MB at T=512, seq=4096; allocated lazily only for fast FA2; reuse across layers/chunks;
  size from actual kv capacity, not fixed MAX_SEQ). Pass 1 reads the exact cached floats, computes exp/P,
  loads V only (no K reload, no second QK WMMA), and does PV. Numerically identical to the current two-pass
  kernel (same QK result reused) -> expected bit-identical FA2 gate; traffic per block drops from
  K+K+V (3x16 KB) to K+V+score(w+r) (~34 KB) and QK WMMA work halves; remove redundant pass-1 K barriers.
  Acceptance: exact FA2 gate 0.00543136 (and ref 0.00379278) unchanged, determinism, shaderstats 0 spill;
  measure 562/4089 timings.
- After QK-once, evaluate occupancy/LDS tile changes: d512 M=32 (2 q-tiles=32 rows per WG sharing KV LDS,
  WG256 8 waves, LDS budget <=64 KB: sq32x520x2=33.3 KB + skv16 x520x2=16.6 KB + sred 8 KB + P 3 KB +
  small ~=61-63 KB -> check maxComputeSharedMemorySize; occupancy 1 WG/CU = 8 waves = same 2/SIMD as now
  but halves KV global traffic) and d256 M=64 (per earlier plan, recalc LDS with score-cache pass1).
  Keep grid ordering: WGID.x=q_tile, WGID.y=kv_head (2D launch) and test vs current.
- Online softmax (removes pass0 + score cache but rescales O): only if QK-once+M-tiles are insufficient,
  and requires defined re-baseline protocol BEFORE code: compare FA2 output/logits against fp64 host
  reference on gate prompts with explicit tolerance (proposal: FA2 fast-tier KL <= 0.0065 at T=5 and KL
  <= 0.04 at 512-token deterministic prompt, top1 no regressions), full gate re-run, determinism, shaderstats;
  explicitly record that cross-kernel bit-identity is no longer the invariant.

### 4. Mandatory regression matrix for every adopted change (P1-4)
For each adopted shader/kernel change run and record:
1. Extended WMMA self-test (both shapes, bit-exact); for FA2 change: FA2 gate.
2. `IRIS_REF_ATTN=1` gate T=5 (expect 0.00379278 if Q8 matmul untouched; else document re-baseline).
3. FA2 gate T=5 (expect 0.00543136 unless attention variant explicitly re-baselined per §3).
4. Determinism: two runs logits `cmp` bit-identical.
5. Prefill 562 and 4089 timings under clean window (prod-llm + embed paused).
6. `RADV_DEBUG=shaderstats`: 0 VGPR/SGPR spills, 0 scratch, record VGPR/LDS/Subgroups per SIMD.
7. Direct tiled-vs-WMMA logits `cmp` for any flush/rounding change; record in PERF_PROFILE.md.

### 5. Hardware budget and standing-goal feasibility (P1-5)
At T=4096 (4089 measured), Q8/Q4 share the same MAC count: 16.17 TMAC (layer weights x tokens).
Component budget (sequential kernels, this GPU, measured ceilings):
| Component | Floor / ceiling | Current (4089) | Optimistic end-state |
|---|---|---|---|
| GEMM (3.95B params/tok) | 2.08 s at 7.77-7.82 T raw peak; 3.44-3.85 s at 4.2-4.7 T full-kernel; 3.05-3.23 s at 5.0-5.3 T compute-core (conditional) | 5.25 s (3.08 T in-model) | 3.05-3.85 s |
| FA2 d512+d256 | current M=16 DRAM 60.1+35.2 GB = 0.75+0.44 s; QK-once+M32/M64 reduces KV traffic ~2-4x -> ~0.4-0.5 s | 2.77 s | 0.8-1.0 s |
| Elementwise (fused) | ~0.35-0.45 s (profiles 1.19 s pre-fusion) | 1.19 s | 0.4-0.5 s |
| f32_tiled + rope + misc | ~0.2 s | 0.25 s | 0.2 s |
| **Total prefill4089** | absolute sequential floors 3.03-3.23 s; realistic (full GEMM 4.2-4.7 T + achievable FA2/elem) 4.84-5.55 s (see Rev11 §B) | kernel-time 9.47 s (432 t/s kernel-only); wall 9.914 s (412.4 t/s wall-clock) | 737-845 t/s realistic; 830-920 t/s conditional on loader-hiding+magic-bias |

- Standing target prefill >=1317 t/s = 3.11 s total at T=4096 requires GEMM <1.6-2.0 s including attention/
  elementwise, i.e. above the 7.77 T raw WMMA ceiling (GEMM alone floor 2.08 s) plus nonzero attention/elementwise
  -> **physically impossible on this GPU with SINT8 WMMA and sequential kernels**. Consistent realistic
  end-state per Rev11 §B: 4.84-5.55 s = 737-845 t/s (primary ceiling); conditional 4.45-4.93 s = 830-920 t/s
  only if loader-hiding + magic-bias are demonstrated by a microbench gate.
- Standing decode target >=32.1 t/s (1.5x baseline 21.4 no-draft): corrected ledger per Rev11 §C:
  weights+lm_head 2.451 GB + proj extras 0.110/0.056 GB = 2.506-2.563 GB/token; at measured 80.5 GB/s
  DRAM ceiling floor = 31.13-31.84 ms = 31.4-32.1 t/s raw. 32.1 t/s requires 98-99% efficiency while also
  reading KV cache and running all elementwise/sampling -> **physically impossible without speculative
  decoding**; realistic no-draft ceiling at 92-95% streaming efficiency + 2-3 ms overhead is **27-29 t/s**
  (1.26-1.35x baseline no-draft 21.4 t/s), or comparable throughput to baseline's DFlash n=4 (34.1-52.0 t/s)
  only once our DFlash drafter is built.
- DECISION POINT: Before Batch 3 (decode) / Batch 4 (Q4) commits to targets, the user must explicitly sign off
  on revised realistic targets (consistent with Rev11 §B/§C): primary Q8/Q4 prefill >=740-850 t/s wall-clock
  at 4096, conditional stretch 850-920 t/s only if loader-hiding is demonstrated; Q4 decode no-draft >=27-29 t/s
  realistic ceiling (32.1 t/s physically impossible), DFlash-draft apple-to-apple comparison once our 5-layer
  drafter is built. User sign-off is PENDING (proposal to be presented in the final report); plan will record
  the decision in Revision 12. Batch 2c-3 (self-test/robustness) and Batch 2d (QK-once + M-tiles) are
  target-independent and should proceed once this revision is approved.


---

## Revision 11 — Corrections to Rev10 §5/§3 per critic verification (F1-F2 + details)

### A. Metric definitions (F2 / P2-4)
- All acceptance and baseline t/s figures are **clean-window wall-clock prefill** (`TIMINGS prefill_ms`,
  prompt_n/prefill_s), unless explicitly labeled "kernel-time". Rev9 measured prefill4089: wall 9914.33 ms =
  **412.43 t/s**; profile kernel 9472.12 ms = 432 t/s kernel-only (label the table cell explicitly).
  Earlier delta 12.93 s -> 9.914 s = 316.2 -> 412.4 t/s (corrected from the 316.8 typo). In-model effective
  GEMM rate at 4089: 16.17 TMAC / 5.2531 s = 3.08 T (kernel), and standalone 3.56-3.73 T.

### B. Corrected prefill budget (F1, P2-5)
32-bit-value ceilings: raw SINT8 WMMA 7.77-7.82 T; practical **full-kernel ceiling 4.2-4.7 T** (Rev10 §1);
compute-core ceiling 5.0-5.3 T only if loader hiding + magic-bias flush are both demonstrated (not assumed).
- GEMM at 4.2-4.7 T full-kernel = **3.44-3.85 s** (16.17 TMAC). At compute-core 5.0-5.3 T = 3.05-3.23 s
  (conditional on demonstrated loader-hiding; double-buffer/register-prefetch regressed in Rev9).
- FA2 achievable after QK-once+M-tiles: 0.8-1.0 s; absolute DRAM floors with ideal M-tiles: d512+d256 ~0.4-0.5 s
  (QK-once cuts 33% WMMA and ~29% KV traffic; M32/64 cuts KV traffic 2-4x).
- Fused elementwise: achievable 0.4-0.5 s; floor ~0.35-0.45 s.
- f32_tiled + rope + misc: ~0.2 s.
- **Absolute sequential floors** (raw WMMA peak GEMM 2.08 s + FA2 floor 0.4-0.5 + elem floor 0.35-0.45 + misc
  0.2) = **3.03-3.23 s** (theoretical 1266-1349 t/s, unreachable: assumes 100% WMMA + attention/elementwise
  at ideal floors).
- **Realistic end-state** with full-kernel GEMM ceiling 4.2-4.7 T and achievable FA2/elementwise:
  4.84-5.55 s = **737-845 t/s** at 4089. If loader-hiding + magic-bias are demonstrated (compute-core
  5.0-5.3 T, GEMM 3.05-3.23 s), total 4.45-4.93 s = **830-920 t/s** (conditional stretch only).
- Sign-off proposal (revised, consistent with these ceilings): primary target **>=740-850 t/s prefill at 4089
  wall-clock** (vs current 412 t/s; vs llama Q4 baseline 878 t/s = ~0.84-0.97x; vs llama Q8 1045 t/s), stretch
  **>=850-920 t/s only if loader-hiding is demonstrated by a microbench gate**. The standing 1317 t/s target
  (3.11 s total) is below the absolute sequential floor 3.03-3.23 s except for a ~0-3% window that assumes
  simultaneously 100% WMMA peak, ideal-floor attention, ideal-floor elementwise, and ideal misc — not a
  credible target; 32.1 t/s no-draft decode is likewise physically impossible (§C).

### C. Corrected decode ledger (P2-3/4)
- Streamed bytes/token ledger (same as §3/§4): layer weights 3.95B params at 4.25 bits = 2.095 GB + tied
  lm_head 0.671B at 4.25 bits = 0.356 GB = 2.451 GB + proj extras (per §3: 0.110 GB F32 equivalent / 0.056 GB
  BF16) = **2.506-2.563 GB/token**.
- DRAM floor at measured 80.5 GB/s: 31.13-31.84 ms = **31.4-32.1 t/s raw** (32.1 t/s requires 98-99%
  efficiency, leaving zero budget for KV/elementwise/sampling).
- Realistic no-draft decode ceiling: 2.51 GB at 92-95% streaming efficiency (74.1-76.5 GB/s) + 2-3 ms
  overhead = 34.8-36.9 ms/token = **27-29 t/s** (~1.26-1.35x baseline no-draft 21.4 t/s). DFlash-draft
  apple-to-apple comparison only after our 5-layer drafter exists (baseline DFlash n=4: 34.1-52.0 t/s).

### D. FA2 QK-once score cache — sizing, visibility, tolerance (remaining P2s)
- Score cache geometry: pass0 writes masked scaled float scores for the current chunk's q rows.
  Per WG slab = 16 rows x seq_kv floats (1 KB per 16x16 KV block). Because the engine prefills in chunks of
  MAX_T=512, buffer size = MAX_T(512) x n_heads(8) x max_kv_seq(cap 4608) x 4 B = **<=75.5 MB** (not 536 MB;
  603 MB at cap 4608 / 536 MB at cap 4096 is only if T=4089 were a single unchunked dispatch, which the
  engine does not do). Lazily allocate
  only when fast attention runs with T>1; reuse across layers/chunks; verify heap headroom in the 12.9 GiB
  heap alongside weights 8.47 GB + KV + activations before implementing (fail -> fall back to current FA2).
- Barrier/visibility pin (pass0 -> pass1): the score-cache SSBO block MUST be declared `coherent` (plain
  SSBO visibility across invocations is not guaranteed by the Vulkan memory model even with barrier); then
  pass0 writes scores to its WG's slab and after the pass0 loop emit `memoryBarrierBuffer(); barrier();`
  before pass1 reads the slab, guaranteeing coherent SSBO write visibility across threads of the WG within
  the same dispatch. Record any performance cost of coherent access in the 562/4089 timings. Inside pass1, `barrier()` remains after P
  shared store before PV; V load barrier unchanged. Pass1 removes K shared load and its barrier; no intra-pass
  global read-after-write hazards.
- Traffic-saving assumption: 14 KB/block saving assumes the eliminated second K read was mostly a miss/L2
  streaming and that the 2 KB score write+read is a DRAM round-trip; this is an assumption to be validated by
  measured 562/4089 timings and gate identity (expected bit-identical FA2 output because pass1 reuses the
  exact float QK scores pass0 computed).
- Online-softmax tolerance protocol (only if QK-once+M-tiles insufficient): first measure the current FA2
  fast-tier vs fp64 host reference KL baseline on deterministic prompts at T=5, T=512, and a long-context
  T>=4089 case with sliding-window populated. Set online-softmax acceptance relative to that measured
  baseline: KL <= 1.25 x baseline + 5e-4 absolute at each length (including >=4089), top1 no regressions at
  T=5; full gate rerun, determinism cmp, shaderstats 0 spills. No fixed 0.0065 threshold above current.
- M-tile LDS check: verify maxComputeSharedMemorySize on Radv PHOENIX before choosing M=32 d512 / M=64 d256;
  recalc exact LDS and occupancy for each; proceed only if occupancy and KV traffic math improves measured
  562/4089 timings.


---

## Revision 12 — Batch 2c-3 implemented & verified (plan Rev11 approved)

### Implemented (target-independent robustness batch approved in Rev10/11)
- `src/model.cpp`:
  - Extended `selftest_q8_wmma`: runs (a) T=32 IN=128 OUT=64 yscale=1.0 and (b) T=136 IN=256 OUT=128
    yscale=0.75; fill includes all-zero scale rows (0x0000), min subnormal (0x0001), max subnormal (0x03FF),
    normal scales; host reference `std::fmaf(float(sumi), scaleW*scaleX, acc) * yscale`; bitwise compare;
    grid (OUT/64, T/128) = (2,2) for shape (b) exercises gn=1, m_tiles=1..2, tail rows 128..135, zero-padded
    rows 136..255, 2 chunks, all wave_m, non-unit yscale.
  - WMMA pipeline creation wrapped in try/catch -> `wmma_ok=false` + stderr fallback notice.
  - `IRIS_NO_WMMA` env switch forces fallback (debug/parity compare).
  - `q8_gemm` logs a one-time warning if WMMA would be requested with IN%128!=0 (impossible under chooser;
    fallback to matmul_q8_tiled/q8t).
- `src/shaders/matmul_q8_wmma.comp`: header contract comment `Requires IN % 128 == 0 (nchunks exact) and
  OUT % 64 == 0; enforced by host chooser`.
- `docs/PERF_PROFILE.md` updated with direct tiled-vs-WMMA logits cmp evidence.

### Verification (clean window, target-host)
- Self-test: both shapes PASS mismatch=0 maxerr=0.
- `IRIS_REF_ATTN=1` gate T=5: meanKL=0.00379278 maxKL=0.00752753 top1=5/5 top5=5/5 (identical).
- FA2 gate T=5: meanKL=0.00543136 maxKL=0.0119844 (identical).
- Direct parity: WMMA build logits `cmp` IRIS_NO_WMMA=1 (tiled) logits on tokens 2,100,200,300,400 ->
  **bit-identical** (`wmma-vs-tiled-logits-identical`).
- User sign-off on revised steady-state targets remains PENDING (will be presented to user with Rev11 budget).


---

## Revision 13 — REORDER per user decision: Q4 + decode first (plan for critic AGREE; no code yet)

### User decision recorded
User answered the Rev11 target-signoff question with **"Prioritize Q4 + decode"**: reorder work to implement
the IRIS Q4 G=128 format/kernels and decode path first, then return to FA2/elementwise fusions. Numeric revised-target sign-off remains **PENDING** (the user answered the reorder question, not the numeric
target question); Rev11 guidance is used for reporting only: report measured throughput vs baseline and vs
the realistic ceilings (~740-850 t/s prefill4089 primary; Q4 no-draft decode ~27-29 t/s realistic) and do
not claim the physically unreachable 1.5x numbers. Batches below are small and re-reviewed after each implementation.

### Pinned IRIS Q4 affine G=128 format (DType::Q4_AFFINE_G128 = 2)
- Per 128-weight group on disk (68 B = 4.25 bits/weight): u16 s (f16 scale), u16 m (f16 min/bias), 64 B
  nibble payload (16 u32). Dequant: w_hat = s * u + m, u in [0,15].
- Nibble packing (pinned, mask/shift-friendly): within each 16-weight K16 sub-block k:
  bytes 0..3 = (u[k+0..3] low nibble | u[k+4..7] high nibble), bytes 4..7 = (u[k+8..11] | u[k+12..15]<<4);
  each K16 expands to 16 contiguous int8/u8 bytes via lo=(A&0x0F0F0F0F), hi=(A>>4)&0x0F0F0F0F for two u32
  inputs [A,B] -> [lo_A,hi_A,lo_B,hi_B]. 128 weights = 8 sub-blocks = 16 u32.
- Quantizer formula per group: min/max over 128 floats; raw scale s_raw=(max-min)/15; store f16(s_raw),
  f16(min); let s_used=fp16(s), m_used=fp16(m); u_i = clamp(round_even(div_rn(w_i - m_used, s_used)), 0, 15)
  where div_rn(a,b)=float(double(a)/double(b)) (f64 divide rounded to f32; same precision convention as the
  Q8 GPU quantizer). s_used==0 -> u=0 (also cover near-zero case where f16(s_raw) rounds to 0/subnormal).
  NOTE: existing host quantize_q8_0_row uses std::round/id=1/d while GPU quantize_q8 uses round_even/div_rn;
  the NEW host Q4 helpers deliberately use round_even + div_rn for both weights and activations so host ==
  kernel == fake-quant bit-for-bit. Host quantizer and engine fake-quant share this exact formula; group
  size K must be multiple of 128 (all model IN values satisfy 2560,10240,2048,4096,256; OUT arbitrary).
- GPU split-plane layout per tensor (stream-converted at load like Q8 34->36 B):
  nibble plane [OUT][K/2 B] rows contiguous, 16B-aligned (K/2 multiple 128 for all IN); meta plane
  [OUT][meta_stride B], meta_stride = align16((K/128)*4), each group u32 word = low16 f16 s | high16 f16 m.
  VkBuf gains optional fields (ir_dtype, nib_off, meta_off, meta_stride); Q8/F32 paths unchanged.
- Mixed-precision ledger in iris-quantize (`--bits 4`, `--keep-q8 <spec>`/ledger file): default Q4 G=128
  for all quantized layer matrices, keep L22/L23 k_proj/v_proj at Q8_0 per Rev4; embed_tokens/lm_head
  configurable (default Q8_0 until Q4 lm_head kernels exist; then promote to Q4 G=32/128 per quality).
  Existing Q8 IRIS files remain fully supported; `--bits 8` default unchanged.

### Batch Q4-1 — format + quantizer + loader (small batch, no forward math yet)
Files: `src/iris_format.hpp` (DType, BlockQ4AffineG128, quantize/dequantize helpers, pack/unpack helpers),
`src/quantize.cpp` (--bits 4/ledger selection, per-tensor dtype, streaming 68B output), `src/model.cpp`
(loader stream-convert Q4 rows into split planes; VkBuf metadata; tensor dtype lookup), `src/vk.hpp` (VkBuf
fields). Acceptance:
- Host unit check (in code or small test path): pack/unpack 128-nibble roundtrip exact; zero-range group
  (s=0), near-zero range where f16(s_raw) rounds to 0/subnormal, negative min, max/min extremes; f16
  rounding behavior; dequant of deterministic rows matches quantize->dequant host reference bit-for-bit.
- `iris-quantize --bits 4` produces Q4 IRIS file from source safetensors (target-host); printed bit ledger
  (tensor dtypes, total bytes, bpw) matches expectations; Q8 file passes existing gates unchanged when Q4
  code unused; Q4 model loads with memory report and correct total bytes (nibble+meta split), no kernel
  dispatch changes yet (running forward with Q4 weights is unsupported -> explicit error, not silent).
- No shader changes in Q4-1.

### Batch Q4-2 — Q4 activation quantizer + Q4 decode matvec kernel + dispatch (T=1 path)
Files: new `src/shaders/quantize_q4_act.comp`, new `src/shaders/matmul_q4.comp`, model buffers/dispatch.
- Activation G=128 split planes: `xq4_data` int8 [T,K] (row contiguous, K multiple128, 16B-aligned rows),
  `xq4_meta` u32 [T,K/128] low16 f16 d_x, high16 int16 S_x. Quantizer per 128 floats: amax; if amax==0 ->
  d=0, id=0, q_i=0, S_x=0; else d=f16(div_rn(amax,127)), id=div_rn(127,amax), q_i=clamp(round_even
  (x_i*id), -127,127), S_x=sum q_i int16 (max |S_x|=16256). Separate buffer from Q8 xq; hoisted norm
  quantizes xq4 for layers with Q4 weights and xq8 only for layers needing Q8 tensors (L22/L23 k/v_proj
  shared-source; lm_head per ledger). Direct bitwise unit test quantize_q4_act vs host recipe (d_x/S_x/q
  bytes) is required in Q4-2 in addition to matmul-level selftest.
- Pinned Q4 dot semantics (one group128):
  U = sum_{i=0..127} int(q_i) * int(u_i) exact int32 (max 128*127*15=243,840);
  sd = f32(s) * f32(d_x); md = f32(m) * f32(d_x);
  acc = fma(float(U), sd, acc); acc = fma(float(S_x), md, acc);
  then output = acc * yscale. Host/fake-quant reference uses this exact formula/order.
- `matmul_q4.comp` decode kernel (T>=1 works, optimized for T=1): wave32 required subgroup, WG=256 (8 waves),
  one wave computes one output row (8 rows/WG; grid (ceil(OUT/8), T)). Lane map per K iteration (1024 weights
  = 8 groups): lane l -> group g=l>>2 (0..7), chunk j=l&3; lane loads 16 B uvec4 nibble chunk (512 B
  coalesced per wave per iteration), unpacks to 32 unsigned 0..15 values (mask/shift), loads 32 matching
  int8 activation bytes (2 uvec4 from L1/L2-cached xq4_data), computes local int32 dot, reduces 4-lane
  groups via xor shuffles width4 -> U_g; lane 4g loads this group's weight meta u32 and activation meta u32
  (coalesced 32 B per iteration across 8 lanes; lane 4g owns both words). Lane 0 then, strictly in ascending
  group order g=0..7 (shuffle raw operands U_g, wmeta_g, ameta_g from lane 4g), decodes s/m/d_x/S_x and
  executes the chained pinned formula into its running acc:
  sd=f32(s)*f32(d_x); md=f32(m)*f32(d_x); acc=fma(float(U_g),sd,acc); acc=fma(float(S_x),md,acc);
  (no standalone per-group rounded term; association identical to host). Remainder groups masked; IN not
  multiple1024 uses valid-group guards; low-IN shapes (K=256 -> 2 groups, K=512) simply leave lanes idle
  (bandwidth-harmless; optional variable-groups mapping later). Final lane0 writes y*yscale.
- Dispatch: `mm_q4` helper parallel to `q8_gemm`; forward chooses per weight dtype (nibble path); lm_head Q4
  T=cn path deferred to Q4-3 (keep lm_head Q8 per Q4-1 ledger default).
- Acceptance: new Q4 kernel self-test deterministic T=1 shapes (IN=128,256,2560; OUT=64,512) with normal/
  zero/negative-min groups, near-zero f16 scale, and zero/negative activation scales; compare against exact
  host pinned formula **bitwise exact** (no tolerance fallback); logits/KL vs Q8 on T=5 gate prompt recorded (Q4 differs by design; must be
  deterministic and top1 coherent; quality ledger tuned in Q4-4); Q8 gates unchanged when loading Q8 file;
  decode T=1 profile shows matmul_q4 dominates and bandwidth measured; clean-window decode512 benchmark
  vs Q8 11.8 t/s / llama Q4 21.4 t/s recorded.

### Batch Q4-3 — Q4 prefill WMMA GEMM + tiled fallback + Q4 lm_head
- `matmul_q4_wmma.comp`: same chunk128 architecture (BM128 x BN64, WG256, N-inner, stride-36 uint shared
  rows, BK_STEP matching groups), but per 128-K group: loader loads A int8 (from xq4_data) and B nibble
  unpacked to uint8 (0..15) into shared data plane; coopmat A=SINT8 x B=UINT8 -> SINT32 (verify
  OpSUDot/coopmat operand order with a unit test first); accumulate 8 K16 WMMAs per group into int32 U
  fragment. Flush once per group in-register using the SAME chained formula as host/decode, per lane
  element: each element corresponds to row r=2k+rpar (relative to fragment rowstart) and fixed column
  c=fragment colstart+col_local; load activation row meta (d_x_r, S_x_r) per row k (8 pairs per m fragment,
  shared across the two n fragments like Q8 ras) and weight column meta (s_c, m_c) per n fragment/group;
  then per element execute:
  sd = s_c * d_x_r; md = m_c * d_x_r; accf = fma(float(U_k), sd, accf); accf = fma(float(S_x_r), md, accf);
  (groups ascending; no broadcast fragment needed because flush is scalar per-element, not coopmat fma).
  Flush-op accounting vs Q8 G32 over 128 K: Q8 = 4 blocks x (1 scale mul + 1 cvt + 1 fma) = 12 ops/elem;
  Q4 = 1 cvt(U) + 2 mul (sd,md) + 2 fma + amortized Sx cvt (~0.5, shared across n) ~= 5.5-6 ops/elem -> ~2x
  (not 4x) fewer flush ops, plus one coopMatLoad/scale-plane load batch per 128 K; target higher effective T;
- Q4 tiled/fallback: `matmul_q4` T>1 or `matmul_q4_wmma` selftest+fallback; `lm_head_rows` Q4 path uses
  WMMA for cn>=2, decode kernel for cn=1. DEFAULT LEDGER: keep embed_tokens/lm_head at Q8_0 in Q4 batches;
  promoting them to Q4 also requires a separate tied-embed row-gather/dequant kernel (embed_q4.comp) and
  lm_head Q4 prefill/decode paths scheduled as a later optional stage; G32 asymmetric lm_head is NOT a free
  ledger toggle (requires new BlockQ4AffineG32 spec + meta layout + kernels; decision dependency).
- Acceptance: WMMA Q4 self-test (T=32/136, IN=128/256/2560, OUT=64/128, zero/negative-min/subnormal f16
  scales) bit-exact vs host pinned formula; determinism; Q4 prefill profile 562/4089; Q8 gates unchanged
  on Q8 file; Q4 logits/KL quality check.

### Batch Q4-4 — decode overheads (Batch 3 plan, reordered) + quality ledger
- BDA (push-constant 64-bit pointers, buffer_reference_align=16) + cached descriptor sets / static reusable
  decode command buffers with mapped token/pos state; reduce per-token dispatch/barrier/sync overhead
  (current non-matmul ~9-10 ms/token): GPU-side sampling/readback reduction (return sampled token id only),
  split-KV decode attention for the 7 full-attention layers (initial static 6 splits x 2 KV heads + combine; later superseded by Rev13.5 dynamic splits<=64 per layer, same kv-head mapping and combine),
  sliding-window layers single-pass <=512 window (superseded by same dynamic-split kernel covering both), proj F32->BF16 storage (bit-exact shift), PLE placement
  (GTT) to keep VRAM headroom; repack remaining Q8 weights to 34 B/block if still used in ledger.
- Quality ledger tuning: evaluate all-Q4 G128 vs keep-Q8 exceptions (L22/23 k/v; optional lm_head G32 requires separate BlockQ4AffineG32 spec+meta+kernels (decision dependency, not free toggle); full-attn
  o/v; ffn_down layer0/1/40/41; middle gate/up) on gate prompts + 100 wikitext chunks via fake-quant
  reference/llama-perplexity KL gate: KLD <= 0.0249, same-top >=94.4%, PPL(kl) <=118.85 vs Q8 logits;
  implement chosen ledger in iris-quantize.
- Acceptance: clean-window decode512/4096 no-draft measured vs realistic ceiling 27-29 t/s and baseline
  21.4 t/s; profile shows matmul_q4 bandwidth-saturated (target >=90% of 80.5 GB/s ceiling with overhead
  accounted); determinism/gates; memory headroom check.

### Deferred (after Q4/decode per user decision)
- Batch 2d FA2 QK-once score cache + M-tiles (Rev11) and elementwise fusions (gelu+quantize; add+rmsnorm+
  quantize), then final clean-window suite Q8/Q4 + report.

### Mandatory regression matrix (same 7 items Rev11 §4) applies to every Q4 batch; Q4-specific additions:
  packing/unpack + quantizer host reference bit checks; split-plane alignment assertions; Q8-file gates
  unchanged; Q4 file gate with documented numeric tolerance; no-silent-Q4-fallback (unsupported path errors).


---

## Revision 13.1 — Batch Q4-1 implemented & verified (format + quantizer + loader)

### Implemented
- `src/iris_format.hpp`: `DType::Q4_AFFINE_G128 = 2`; `Q4_GROUP=128`; `BlockQ4AffineG128` (68 B: u16 s, u16 m,
  uint8 qs[64]); `round_even_f32`, `div_rn_f32`; `pack_q4_nibbles128`/`unpack_q4_nibbles128` (K16-interleaved
  bytes as pinned in Rev13); `quantize_q4_affine_g128_row` (min/max -> f16 s,m; u=clamp(round_even(
  div_rn(w-m_used,s_used)),0,15); s_used==0 -> u=0); `dequantize_q4_affine_g128_row`;
  `q4_format_selftest_quiet()` covering pack/unpack roundtrip, zero-range/constant, negative min, extremes,
  near-zero subnormal scale, general sine row.
- `src/quantize.cpp`: `--bits 4|8`, `--keep-q8 <csv substrings>`; default bits8 unchanged; bits4 runs
  `q4_format_selftest` (PASS required), selects Q4_AFFINE_G128 for quantized tensors with row%128==0 unless
  kept Q8 by default ledger (L22/23 k_proj/v_proj + tied embed_tokens/lm_head = 5 tensors) or custom keep
  list; streams 68 B blocks per group; per_layer_model_projection stays F32 (base predicate).
- `src/vk.hpp`: VkBuf metadata fields `ir_dtype`, `q4_nib_off`, `q4_meta_off`, `q4_meta_stride` (defaults 0).
- `src/model.hpp/.cpp`: loader branch for Q4_AFFINE_G128: stream-converts 68 B blocks into split planes:
  nibble plane [rows][K/2] (contiguous, 16B aligned, raw 64 B nibbles per group) + meta plane
  [rows][align16(ng*4)] with u32 meta low16 s / high16 m (pad bytes zero); sets VkBuf metadata/ir_dtype;
  `has_q4` flag; `Model::forward` throws explicit error "Q4 weights loaded but Q4 kernels not implemented
  yet (Batch Q4-2)" (no silent path). Q8/F32 metadata/loading unchanged.

### Verification (target-host)
- `iris-quantize --bits 4` on source model: q4_format_selftest PASS; 665 tensors, 339 Q4_AFFINE_G128,
  5 Q8_0 (embed + L22/23 k/v), rest F32; file 4,422,908,968 B = 4.12 GiB; done in 95 s.
- `iris-run --model nemotron-q4.iris`: loaded 665 tensors, 4.16 GiB GPU-visible; both Q8 WMMA self-tests
  PASS (unchanged); forward fails explicitly with the Batch Q4-2 error.
- Q8 gate unchanged: IRIS_REF_ATTN=1 tag q41_q8_ref meanKL=0.00379278 maxKL=0.00752753 top1=5/5 top5=5/5.
- Builds clean (iris-quantize, iris-run); no shader changes this batch.


---

## Revision 13.2 — Batch Q4-2 implemented & verified (Q4 now runnable end-to-end)

### Implemented
- Q4-1 P1/P2 fixes folded in:
  - `model.cpp` loader rejects unknown dtype (explicit F32 else branch + throw) and asserts Q4 nibble row
    16B alignment; `embed_tokens_per_layer.weight` (PLE gather) added to default Q8 keep list in quantizer
    (PLE excluded from bandwidth and kept Q8 precision per Rev4); default ledger layers derived from
    `first_shared_layer` instead of hardcoded 22/23; quantizer prints ledger counts + quantized avg bpw.
  - `iris_format.hpp` q4_format_selftest strengthened: zero row (s=0,m=0,deq=0), constant row (s=0,m=3,
    deq=3), near-zero f16(s)->0 row (deq=0), exact linear row (u=i%16, deq bit-exact), negative-min row
    u[min]=0/u[max]=15, extremes row, general finite; parentheses warning fixed.
- `src/shaders/quantize_q4_act.comp` (new): wave32 required-subgroup G=128 activation quantizer;
  one wave per 128-group; vec4/lane; subgroupClusteredMax/Add; bitwise-matches host recipe
  d=f16(div_rn(amax,127)), id=div_rn(127,amax), q=clamp(round_even(x*id),-127,127), S_x=sum q int16;
  outputs xq4_data int8 [T,IN] packed 4/word + xq4_meta u32 [T,IN/128] low16 f16 d_x / high16 int16 S_x.
- `src/shaders/matmul_q4.comp` (new): wave32 required-subgroup decode/general matvec; WG=256 (8 waves),
  one wave per output row (grid (ceil(OUT/8), T)); lane -> group g=l>>2/chunk j=l&3; 16B uvec4 nibble chunks
  (512B coalesced/wave/iter = 8 groups=1024 weights), mask/shift nibble unpack + signed int8 activation
  bytes from xq4_data (2 uvec4 from cache), local int32 dot, width-4 xor shuffle reduce, lane4g loads weight
  meta (index via PC meta_w_off/meta_stride_w from VkBuf metadata; binding0 nibbles+same buffer as binding1
  uint meta) and activation meta; all lanes then process groups g=0..7 strictly ascending via shuffles
  (raw operands U_g,wmeta,ameta) executing the pinned chained formula:
  sd=s*dx; md=m*dx; acc=fma(float(U),sd,acc); acc=fma(float(Sx),md,acc); lane0 writes acc*yscale.
  Remainder groups guarded (IN not multiple 1024); supports T>=1 (used as slow fallback prefill until Q4-3).
- `src/model.hpp/.cpp`: pipelines p_quant_q4_act (3 bindings, req sg32/full) & p_matmul_q4 (5 bindings,
  req sg32/full) with creation try/catch; activation buffers b_xq4_data (MAX_T*max_in bytes) & b_xq4_meta;
  startup `selftest_q4` (runs when has_q4, throws "Q4 self-test failed" on mismatch):
  4 cases (T=1 IN=128 OUT=64 yscale=1; T=1 IN=256 OUT=64; T=1 IN=2560 OUT=512 yscale=0.75; T=2 IN=256
  OUT=64); per case: deterministic weight groups (zero/constant/near-zero subnormal/negative-min/general),
  host quantize -> split-plane buffer upload, deterministic activation groups (zero/constant/negative/
  tiny/general), direct bitwise compare of quantize_q4_act output/meta vs host recipe, then matmul_q4
  output bitwise vs exact host pinned formula (fmaf chain), prints PASS/FAIL.
  forward: quant4 lambda; mm_q8 wrapper routes W.ir_dtype==Q4 to matmul_q4 (prequant honored); q/k/v and
  gate/up hoists compute need8/need4 flags so mixed L22/23 layers quantize both buffers; embed/PLE guard
  requires Q8 tables (explicit error); lm_head guard requires Q8 top.embed until Q4-3.
- Quantizer ledger default now 6 Q8 tensors (L22/23 k/v_proj + embed_tokens + embed_tokens_per_layer).

### Verification (target-host, clean window)
- Q4 file re-quantized: 5.6 GiB on disk (PLE Q8), 5.72 GiB GPU-visible loaded; both Q8 WMMA self-tests PASS;
  all 4 Q4 selftests PASS (`qact_bad=0, y_mismatch=0 maxerr=0`).
- Q4 logits deterministic across two runs (cmp identical).
- Q8 gates unchanged after all Q4 changes: `IRIS_REF_ATTN=1` tag q42_q8_ref meanKL=0.00379278 maxKL=0.00752753
  top1=5/5 top5=5/5.
- Q4 61-token prompt runs end-to-end: prefill 2378 ms = 25.65 t/s (scalar T>1 fallback kernel), decode 12
  tokens 667 ms = 17.99 t/s (8-token run 421.9 ms = 18.96 t/s, unoptimized decode kernel), coherent sample
  output ("Here's a plan to fulfill the request..."), startup load ~3.0 s.
- Preliminary quality sanity (not the final gate): Q8||Q4 T=5 logits meanKL=1.395, top1 match 60%,
  top5 overlap 2.0/5 with the plain G=128 4.25-bit ledger (no imatrix/ledger selection yet); quality ledger
  tuning (Q4-4) is required before claiming the <=0.0249 KLD gate; coherent generation confirms pipeline
  correctness and kernel selftests confirm exact arithmetic vs host pinned semantics.


---

## Revision 13.3 — Batch Q4-3 implemented & verified (Q4 prefill WMMA)

### Implemented
- `src/shaders/matmul_q4_wmma.comp` (new): Q4 affine G=128 prefill WMMA:
  - WG256 (8 wave32, 4x2 wave grid, 2x2 C fragments/wave), tile BM128 tokens x BN64 outputs, N-inner grid
    (grid.x=ceil(OUT/64), grid.y=ceil(T/128)), IN%128==0/OUT%64==0.
  - Single-buffered shared data plane `sD[192 rows][36 u32 words]` (A rows0..127 int8 x32 words; B rows
    128..191 unpacked uint8 0..15 x32 words; 4 pad words) + float scale planes sAD[128],sAS[128],sBS[64],
    sBM[64]. Two barriers per 128-K group (compute->barrier->load next->barrier; loader after compute).
  - Loader (6 passes x32 rows, 8 lanes/row): A rows load xq4_data via 16B `uvec4` per lane (8 lanes =128B
    group) -> 4 words to sD; lane0 loads activation meta u32 (f16 d_x + int16 S_x) -> float sAD/sAS. B rows
    load weight nibble pairs via 8B `uvec2` per lane (sub-block l=0..7) -> mask/shift unpack to four u32 words
    of 0..15 byte values (16 weights/sub-block, contiguous K16 order) -> sD; lane0 loads weight meta u32
    (f16 s,m) -> float sBS/sBM. Invalid rows/scales zeroed.
  - Compute per group: 4 named coopmat fragments A=int8 (UseA) x B=uint8 (UseB) -> int32 accumulators;
    loop ks=0..7 K16 chunks (coopMatLoad A RowMajor/B ColumnMajor from sD pointer stride36; offset ks*4),
    8 WMMA mulAdds per fragment accumulated in int32 (U=sum128 q*u); one flush per group: per m fragment
    load adx[8]/asx[8] row scales via lane map (row=2k+rpar), per n fragment load sc/mc col constants; two
    chained fmas per element with pinned association: sd=sc*adx[k]; md=mc*adx[k];
    accf=fma(float(U),sd,accf); accf=fma(asx[k],md,accf). Groups strictly ascending. Output epilogue same as
    Q8 WMMA (t<T/o<OUT guards, *yscale).
- `src/model.hpp/.cpp`: added `Pipeline p_matmul_q4_wmma` (5 bindings, req subgroup32/full) with try/catch
  fallback; `q4_wmma_ok`; `selftest_q4` parameterized with `wmma` mode: WMMA cases (T=32 IN=128 OUT=64 yscale1;
  T=136 IN=256 OUT=128 yscale0.75; T=5 IN=2560 OUT=512 yscale1) run bitwise vs exact host pinned formula
  (and re-check quantizer bytes); decode selftest unchanged (4 cases). On WMMA selftest failure log + keep
  scalar matmul_q4 fallback. mm_q8 Q4 branch: IN%128 explicit throw (Q4-2 P2-1); dispatch WMMA when
  `q4_wmma_ok && tin>=2 && out%64==0`, else scalar matmul_q4.

### Verification (target-host, clean window)
- Startup Q4 decode selftests 4/4 PASS + Q4 WMMA selftests 3/3 PASS (qact_bad=0,y_mismatch=0,maxerr=0),
  including SINT8xUINT8 coopmat operand order verification.
- Q4 WMMA logits bit-identical to pre-WMMA scalar Q4 logits on tokens 2,100,200,300,400 (`cmp` identical);
  deterministic across two runs.
- Q8 gate unchanged: IRIS_REF_ATTN=1 tag q43_q8_ref meanKL=0.00379278 maxKL=0.00752753 top1=5/5 top5=5/5.
- Perf (Q4 model, clean window):
  - prompt 61: prefill 290.23 ms = **210.18 t/s** (was 2378.1 ms / 25.65 t/s scalar fallback, 8.2x),
    decode 8 tok 420.41 ms = 19.03 t/s (scalar Q4 decode kernel unchanged).
  - prompt 562: prefill 1151.51 ms = **488.06 t/s**.
  - prompt 4089: prefill 9095.82 ms = **449.55 t/s** (Q8 prefill4089 was 412.43 t/s; Q4 now ~9% faster).
- Quality unchanged from Q4-2 (plain G=128 ledger, preliminary KL 1.395; ledger tuning remains Q4-4).


---

## Revision 13.4 — Batch Q4-4a implemented & verified (Q4 embed/lm_head + decode kernel dot4/shared + P1 fixes)

### Implemented
- Q4-3 P1/P2 fixes:
  - selftest true-subnormal modes: weight mode2 now 1e-4 range (f16(s) subnormal ~6.7e-6), activation mode3
    ~1e-3 range (f16(d_x) subnormal ~7.9e-6); all decode/WMMA selftests still bit-exact PASS.
  - `IRIS_NO_Q4_WMMA=1` env override disables Q4 WMMA (scalar parity switch, symmetric with IRIS_NO_WMMA).
- Q4 tied embed/lm_head:
  - quantizer default ledger now keeps Q8 for only 5 tensors (L22/23 k_proj/v_proj + PLE embed);
    tied `embed_tokens.weight` (double as lm_head) is Q4 G128. Re-quantized Q4 file: 5.2 GiB disk,
    5.35 GiB GPU-visible (ledger 339 Q4 / 5 Q8 / 321 F32).
  - new `src/shaders/embed_q4.comp`: Q4 row gather from split planes (nibble plane word/nibble addressing
    per K16 packing, meta plane f16 s/m; Y=(s*u+m)*scale), grid T WGs local256; binding 4.
    Pipeline p_embed_q4; forward embedding dispatch chooses Q4 vs Q8 by top.embed ir_dtype; PLE stays Q8 guard.
  - `lm_head_rows` supports Q4 embed: dispatch quantize_q4_act then matmul_q4_wmma for cn>=2 (Q4 WMMA) or
    matmul_q4 for cn==1 (decode) with softcap; Q8 branch unchanged.
- `matmul_q4.comp` decode optimization:
  - shared activation staging: each WG stages its token row xq4_data into `sX[80*33]` with 33-word group stride
    (128B data + 4B pad; conflict-free lane banks l*8+(l>>2)+k), plus `sXM[80]` activation meta; one barrier;
    early-out for o>=OUT after barrier (all threads reach barrier; no deadlock).
  - inner dot via `dotPacked4x8EXT` (8 instructions per 32 weights) on mask/shift-unpacked nibble byte
    words x signed int8 activation words (nibbles 0..15 are positive signed bytes); subgroup width4 reduce and
    ascending raw-operand two-FMA chain unchanged (bit-exact).
  - Attempted next-chunk weight/meta register prefetch: regressed (596->614 ms/16 tokens); reverted.
- `vk.cpp`: `Cmd::barrier()` srcAccessMask narrowed to SHADER_WRITE|TRANSFER_WRITE (dst unchanged).

### Verification (target-host, clean window)
- Selftests: 4/4 Q4 decode + 3/3 Q4 WMMA PASS bit-exact (incl subnormal scale modes); Q4 WMMA logits
  bit-identical to scalar (`IRIS_NO_Q4_WMMA=1` cmp identical); Q4 deterministic.
- Q8 gate unchanged: `IRIS_REF_ATTN=1` meanKL=0.00379278 maxKL=0.00752753 top1=5/5 top5=5/5.
- Decode/perf:
  - Q4 profile (tokens2+gen16, 16 forwards): matmul_q8 dropped 153.3->2.0 ms (lm_head Q4; remaining = L22/23
    k/v); matmul_q4 596 ms (37.25 ms/token incl lm_head, ~92% of 32 ms streamed DRAM floor; shaderstats VGPR32,
    16 subgroups/SIMD, LDS 11264, 0 spills); rmsnorm 33.9 ms; matmul_f32 22.3 ms; attn_scores 22.1 ms.
  - 61-token prompt: prefill 273.2 ms = 223.3 t/s; gen 8 tok 327.9 ms = **24.40 t/s** (was 19.0; +28%).
  - 512-token decode protocol (new_code prompt, n_predict=512): **19.80 t/s** (runs 19.81/19.80) vs llama Q4
    21.4 baseline (short prompt8-token 24.4).
  - Context-562 decode profile (per-token estimates from 7 decode forwards): matmul_q4 ~34.6 ms (near floor),
    decode attention attn_value 7.3 + attn_scores 3.7 ms (~11 ms, now largest overhead), rmsnorm 2.1 ms,
    proj F32 1.4 ms, gelu/quant/add ~1-2 ms; total ~49 ms/token -> bottleneck is decode attention.
- Quality unchanged preliminary: Q8||Q4 T=5 meanKL 1.399 top1 60% (ledger tuning pending).


### Revision 13.4b — Q4-4a critic fixes (P1-1/P1-2/P2s)
- P1-1: embed_q4 shader pins `fma(s, float(u), m) * scale`; new startup `selftest_q4_embed` (T=4 H=2560 rows=6
  deterministic quantized rows including zero/constant/subnormal/negative-min/general, ids {4,0,5,2}) compares
  output bitwise vs host packed planefma reference; PASS mismatch=0 maxerr=0.
- P1-2: Q4 scalar decode dispatch guards `IN/128 > 80` (MAXG=80) with explicit throw; lm_head Q4 guards
  HIDDEN%128==0 && HIDDEN/128<=80; new decode selftest case IN=10240 OUT=256 (ng=80 boundary) PASS.
- P2-1: p_embed_q4 creation wrapped in try/catch; if has_q4 and pipeline missing throw explicit unavailable error.
- P2-2: lm_head_rows Q4 branch adds HIDDEN%128==0 check.
- P2-3: IRIS_NO_Q4_WMMA env checked before Q4 WMMA selftest; selftest skipped and logs disabled.
- P2-4: Rev13.4 precision note: 34.6 ms context-562 estimate ~92% of 32 ms floor; 37.25 ms full includes
  lm_head/overhead -> ~86% (corrected interpretation recorded).
- Verification after fixes: decode selftests 5/5 PASS (incl IN=10240 boundary), WMMA 3/3 PASS, embed selftest
  PASS, Q8 gate unchanged 0.00379278, prompt61 24.38 t/s.


---

## Revision 13.5 — Batch Q4-4b implemented & verified (fast split-KV decode attention + selftest)

### Implemented
- New shaders:
  - `decode_attn_common.glsl` + `decode_attn_d256.comp` / `decode_attn_d512.comp`: WG=128 (4 waves, one
    wave per GQA query head, 4 heads sharing KV), one WG per (kv_head, KV split); lane owns D/32 dims
    (8 or 16); Q loaded once f32 vec4; K/V loaded from f16 cache as uvec4 (1KB/512B row coalesced);
    dot via per-lane fma chain + subgroupShuffle xor tree (16,8,4,2,1, deterministic); online softmax
    (m,l,O vector) with exp-controlled alpha; writes partial O vec4 [splits,NH,D] + partial m,l [splits,NH];
    sliding/full bounds per current sliding/pos; empty-split safe; no LDS/barriers.
  - `decode_attn_combine.comp` (local128, grid NH): max over splits, l-weighted normalization, output
    b_attn vec4 [NH,D].
- Host: pipelines p_dec_attn_d256/d512 (5 bindings, req subgroup32/full) + p_dec_attn_combine (3 bindings)
  with try/catch fallback; buffers b_dec_o (64*NH*Dmax*4 B) + b_dec_ml (64*NH*2*4 B). Forward attention:
  when `T==1 && !ref_attn && dec_attn_ok && GQA==4 && D in {256,512}` choose fast decode path:
  kvlo/kend, splits=min(64,max(1,ceil(len/32))) clamped to <=len, dispatch decode_attn grid splits*n_kv,
  then combine grid n_heads. Otherwise T>1 FA2 (unchanged) or exact scalar reference path (IRIS_REF_ATTN=1).
  Startup `selftest_decode_attn`: D256 pos0=37 sliding=17 splits=5 (sliding crop + multi-split combine) and
  D512 pos0=63 sliding=0 splits=7 (full + multi-split combine), deterministic Q/K/V, host softmax reference
  maxerr tolerance 2e-4; failure logs and falls back to exact scalar attention (`dec_attn_ok=false`).

### Verification (target-host clean)
- Selftests: D256 PASS maxerr=1.06171e-06; D512 PASS maxerr=2.00793e-06; all Q4/Q8 selftests still PASS.
- Q8 gates unchanged: IRIS_REF_ATTN=1 meanKL=0.00379278 maxKL=0.00752753 top1=5/5 top5=5/5.
- Decode fast attention deterministic (`cmp` identical logits for T=1); single-token T=1 logits on token 2
  bit-identical ref vs fast (single KV token trivial); greedy 16-token sequence fast vs ref identical for
  first 3 tokens then diverges on near-tie (fast-attention numeric reorder; not the parity tier).
- Perf:
  - Context-562 decode profile: decode_attn_d256 6.00 ms + d512 2.06 + combine 2.05 across 7 decode
    forwards = **1.44 ms/token attention total** (was attn_value 7.3 + attn_scores 3.7 = ~11 ms/token).
  - 61-token prompt: prefill 287.2 ms=212.4 t/s; gen8 315.6 ms=**25.35 t/s** (was 24.4).
  - 512-token decode protocol (new_code, n_predict=512): **22.16-22.43 t/s** (was 19.80; llama Q4 baseline 21.4).
- Remaining decode overhead at 562 ctx: matmul_q4 34.6 ms/token (~92% of 32 ms floor), rmsnorm ~2.1 ms,
  proj F32 1.4 ms, attention 1.44 ms, rest ~1-2 ms; wall ~40 ms/token.


### Revision 13.5b — Q4-4b critic fixes (P1-1/P1-2/P2s)
- P1-2 guards: dec_fast requires `cfg.n_kv>0 && n_heads%n_kv==0 && n_heads/n_kv==4 && (D==256||512) &&
  (full == (D==512))` + pipeline availability. Separate try/catch per decode pipeline (no handle overwrite/leak
  of already created pipelines). IRIS_REF_DECODE_ATTN=1 disables only decode fast attention (prefill stays FA2)
  for clean fast-vs-ref decode quality evaluation.
- P1-1 gates:
  - Selftest extended to 5 cases: D256 sliding17 splits5; D512 full splits7; D256 end clamp+empty splits
    (pos0=3, seq_kv=100, splits6); D256 exact boundary pos0+1==sliding=32 splits1; D256 production split
    formula len96->splits3. All PASS maxerr 1.7e-7..2.0e-6.
  - Decode quality gate (new `IRIS_DUMP_DECODE_LOGITS` env in main prompt loop): greedy/top-k1 tokenizer
    prompt, n_predict=16, prefill identical FA2, fast vs IRIS_REF_DECODE_ATTN=1: 15 decode positions
    meanKL=0.000082 maxKL=0.000652 top1_match=100%; row0 (prefill) KL=0.
  - Q8 gate unchanged 0.00379278; prefill562 1120.3ms=501.6 t/s; prefill4089 9064.3ms=451.1 t/s.
  - Shaderstats (0 spills/LDS0/scratch0): decode_attn_d256 VGPR64 SGPR108 Subgroups/SIMD16 Instr453 Code2300;
    decode_attn_d512 VGPR80 SGPR108 Subgroups/SIMD12 Instr712 Code3772; combine VGPR16 SGPR108 Subgroups/SIMD32
    Instr100 Code508; embed_q4 VGPR24 SGPR108 Subgroups/SIMD32 Instr87 Code492.
  - PERF_PROFILE.md updated with Q4-4b entry and all gates.


---

## Revision 13.6 — Batch 2e/Q4-4c elementwise fusions implemented & verified (bit-identical)

### Implemented
- New `gelu_table.glsl` shared helper (ggml GELU_FP16 table lookup identical to gelu_mul.comp).
- New `gelu_mul_quant_q8.comp` (local32, 4 bindings gate/up/tab/Q, grid ceil(blocks/4), same block/lane
  mapping and recipes as quantize_q8) and `gelu_mul_quant_q4.comp` (local32 req subgroup32/full, 5 bindings
  gate/up/tab/xq4_data/xq4_meta, grid groups=T*inter/128, same recipe as quantize_q4_act). Reads gate/up vec4,
  computes y=gelu_table(gate)*up in registers, quantizes directly to xq/xq4 split planes (no b_mlp f32 write/read).
- Forward MLP: when dump not active and down dtype is Q4 or Q8, dispatch fused gelu_mul_quant then call
  mm_q8(down, prequant=true); fallback old gelu_mul + quantize when dumping that layer (keeps ffn_mlp dump).
- New `add_rmsnorm_quant_q4.comp` (6 bindings tmp,x,w1,w2,qd,qm) and `add_rmsnorm_quant_q8.comp` (5 bindings
  tmp,x,w1,w2,qb), WG256 grid T, shared double sh[256]+float sy[4096], req subgroup32/full:
  phase1 post-attn RMSNorm double sum/tree -> scale1; phase2 precise (tmp*scale1)*w1;
  residual xn=x+v (precise) stored to x; double sum xn*xn -> tree -> scale2; phase3 precise
  (x*scale2)*w2 -> shared sy; phase4 wave-per-group Q4 quantize (same recipe as quantize_q4_act) or
  cluster-of-8 Q8 quantize (same recipe as quantize_q8) writing xq/xq4 directly.
  Forward: when H<=4096, no layer dump, and gate/up need exactly one of Q4/Q8, dispatch fused kernel after
  o_proj replacing post_attn rmsnorm + add_inplace + pre_ff rmsnorm + gate/up quantize (4 kernels -> 1);
  fallback old path otherwise (mixed dtype, dump, larger H).
- New pipelines p_gelu_mul_quant_q8/q4, p_add_rmsnorm_quant_q8/q4 created at load.

### Verification (target-host clean)
- Bit-exactness: direct logits cmp pre-fusion vs post-fusion for BOTH Q4 and Q8 models on tokens
  2,100,200,300,400: q4-fusion-bit-identical and q8-fusion-bit-identical for both gels and rms fusions.
- Gates: IRIS_REF_ATTN=1 T=5 meanKL 0.00379278 maxKL 0.00752753 top1 5/5 top5 5/5 unchanged; all selftests
  (Q4 decode5/WMMA3/embed + decode-attn5) PASS.
- Perf: Q4 prefill4089 8827.95 ms = 463.19 t/s (was 9064.3 ms/451.1); kernel 8.38 s (was 8.62):
  gelu_mul_quant_q4 229.3 ms vs old gelu270.6 + gate/up quant share ~147 (-188 ms); rmsnorm 429->331.6,
  add_inplace 191->127, add_rmsnorm_quant_q4 103.5 (net ~-60 ms); prefill562 1101.9 ms=510.0 t/s.
  Q8 prefill562 1227.2 ms=457.9 t/s; Q8 prefill4089 9623.8 ms=424.9 t/s (was 412.4).
  prompt61 decode 311.4 ms gen8 = 25.69 t/s.
- Shaderstats (MESA_SHADER_CACHE_DISABLE=true, 0 spills/scratch): gelu_mul_quant_q8 VGPR64 LDS0
  Subg/SIMD16 Instr765; gelu_mul_quant_q4 VGPR64 LDS0 Subg/SIMD16 Instr760; add_rmsnorm_quant_q8 VGPR80
  LDS18432 Subg/SIMD12 Instr652; add_rmsnorm_quant_q4 VGPR80 LDS18432 Subg/SIMD12 Instr659.


### Revision 13.6b — fusion batch critic fixes (P1s/P2)
- P1-1: fused attn+MLP host guard now requires `H % 128 == 0` (prevents divergent clustered ops in
  add_rmsnorm_quant_q8 phase 4 when H%128!=0; Q4/Q8 old-path fallback for other H).
- P1-2: dump-mode fallback regression run (dirs created): Q4 and Q8 `--dump-dir --dump-layer 5 --logits-out`
  both produce layer-5 old-path dumps (ffn_mlp_5=204800B, ffn_norm_5/attn_out_5=51200B) while logits remain
  bit-identical to fused runs (q4/q8-dumpmode-logits-identical); Q8 gate unchanged 0.00379278.
- P2: p_gelu_mul_quant_q8 loaded with req subgroup32/full (consistent with q4 sibling). P2 latent note
  recorded: if gate AND up weights were F32, prequant=true would read stale xq (unreachable for this model;
  old path fallback exists when both dtype flags false and we only route there via flag check).


---

## Revision 13.7 — Batch 2d FA2 QK-once score cache implemented & verified (bit-identical)

### Implemented
- `fa2_common.glsl`: added binding4 `coherent buffer SC { float scores[]; }` and PC `uint score_stride`
  (layout [T, NH, score_stride] f32). PASS 0 now writes every computed masked/scaled score (exact float,
  guard t<T && kvpos<seq_kv) to `scores[(t*8 + kh*4 + hh)*stride + kvpos]`; after pass0 emit
  `memoryBarrierBuffer(); barrier();` for cross-invocation coherent visibility (same WG, same dispatch).
  PASS 1 no longer loads K or runs QK WMMA: tid<64 reads cached scores directly (guard s>-1e29 -> exp;
  p=0 for masked rows, exact same float s as old path -> identical p), writes P shared; removes K load +
  QK barriers (pass1 barriers 5 -> 3); V load and PV WMMA unchanged.
- `model.cpp/.hpp`: PC_FA2 adds score_stride; `b_fa2_scores` allocated in allocate_activations as
  MAX_T*NH*MAX_SEQ*4 bytes (134 MB at default max_seq 8192; 75.5 MB at 4608); p_fa2_d256/d512 pipelines
  bumped to 5 bindings; FA2 dispatch binds `{q,k,v,o,scores}` with score_stride=MAX_SEQ.
- `CMakeLists.txt`: added `SHADER_INCLUDES` glob *.glsl to shader custom-command DEPENDS (fixes stale SPV
  when include changes; discovered when fa2_d*.comp didn't rebuild after fa2_common.glsl edit).

### Verification (target-host clean)
- Bit-identity: direct logits cmp pre-change vs post-change for BOTH Q4 and Q8 on tokens 2,100,200,300,400:
  q4-fa2once-bit-identical, q8-fa2once-bit-identical.
- Gates unchanged: IRIS_REF_ATTN=1 meanKL 0.00379278 maxKL 0.00752753; FA2 gate meanKL 0.00543136
  maxKL 0.0119844 top1 5/5 top5 5/5 (both bit-identical); selftests all PASS.
- Perf Q4 prefill4089 8396.85 ms = 486.97 t/s (was 8827.95/463.19); kernel 7.947 s (was 8.381):
  fa2_d512 2104.2 -> 1627.8 ms (-476 ms, 23%); fa2_d256 527.9 -> 571.5 ms (+44 ms due cache traffic on
  small sliding tiles; net -432 ms); prefill562 1085.1 ms = 517.9 t/s.
  Q8 prefill4089 9353.05 ms = 437.18 t/s (was 424.88); prefill562 1192.38 ms = 471.33 t/s.
- Shaderstats: fa2_d256 VGPR96 SGPR108 LDS22528 Subg/SIMD4 Instr725 Code4124 0 spills/scratch;
  fa2_d512 VGPR144 SGPR108 LDS38912 Subg/SIMD2 Instr874 Code5260 0 spills/scratch.
- Decode unchanged in logic (T>1 path only): decode512 protocol 22.33 t/s.


### Revision 13.7b — FA2 QK-once critic fixes/notes (P1/P2)
- P1-1 long-context sliding-path evidence: pre-change binary was not archived; numeric gate run instead on prompt562
  (2 chunks -> chunk pos0=512 exercises sliding kv_start>0 masked score sub-block) fast vs IRIS_REF_ATTN=1
  exact reference at row0: meanKL=0.000001 maxdiff=2.2087 on raw logits (large magnitude softmax almost
  unchanged) top1 match=True. Determinism: two runs tokens 2..400 logits cmp identical.
- P1-2 score buffer lifecycle deviation recorded: allocated eagerly in allocate_activations (MAX_SEQ is set by
  CLI before load, equal to KV cache capacity) sized MAX_T*NH*MAX_SEQ*4 = 128 MiB at default max_seq 8192,
  75.5 MB at 4608; allocation failure throws (heap-budget accounting), no old-FA2 fallback because KV cache
  already MAX_SEQ-sized (fallback would still need correctness); note --max-seq 32768 -> 512 MiB.
- P2-1 d256 +43.6ms analysis: second K read likely L2-resident (sliding tile small), so eliminating it saves
  little while coherent score write+read adds ~2KB/block global traffic; evaluate per-D opt-out alongside
  M-tile work later (d512 remains +476ms win).
- P2-2 Q8 deltas + decode512 recorded in PERF_PROFILE.
- P2-3 header comment updated; CMake GLOB include caveat noted.


---

## Revision 13.8 — Automated Q4+decode+fusion+FA2 run summary (current status)

### Approved batches completed this run
- Q4-1 format/quantizer/loader (AGREE), Q4-2 activation quantizer + decode matvec + dispatch (AGREE incl fixes),
  Q4-3 Q4 prefill WMMA (AGREE), Q4-4a Q4 tied embed/lm_head + optimized matmul_q4 dot4/shared-act (AGREE incl
  fixes), Q4-4b split-KV fast decode attention + selftest (AGREE incl fixes), elementwise fusions
  gelu_mul_quant + add_rmsnorm_quant (AGREE incl fixes), FA2 QK-once score cache + CMake include deps (AGREE
  incl fixes). All batches reviewed by iris-critic with VERDICT: AGREE.

### Current numbers (clean window, target-host)
| Metric | Iris Q8 | Iris Q4 | llama Q8_0 | llama UD-Q4_K_XL |
|---|---|---|---|---|
| Prefill 61 | ~210-213 t/s | 213-223 t/s | - | ~370 t/s |
| Prefill 562 | 471.3 t/s (1192 ms) | 517.9 t/s (1085 ms) | - | - |
| Prefill 4089 | 437.2 t/s (9353 ms) | **487.0 t/s (8397 ms)** | 1044.8 t/s | 877.8 t/s |
| Decode 512 protocol | 13.23 t/s | **22.33 t/s** | 15.8 t/s (draft 26-43) | 21.4 t/s (draft 34-52) |
| Quality vs Q8 ref | gates exact 0.00379/0.00543 | T=5 Q8||Q4 meanKL 1.399 top1 60% (gate NOT met) | - | UD KLD 0.0249 @5.90bpb |
- Model size Q4: 5.2 GiB disk / 5.35 GiB GPU-visible; Q8: 7.5 GiB disk.
- Q4 QK-once/fusion logits are bit-identical to pre-change on all gated prompts; Q8 same.

### Remaining / not completed (honest backlog)
1. **Q4 quality gate not met** (meanKL 1.40 preliminary on T=5 vs <=0.0249 target): plain 4.25-bit G=128 layer
   ledger lacks imatrix/bit allocation/Q6 style sensitive tensors; ledger tuning/40-100 chunk KLD sweep not done.
2. Decode realistic target 27-29 t/s: current 22.3 (above llama Q4 21.4, short-ctx 25-26). Remaining overhead:
   matmul_q4 ~34.6ms/token (~92% of DRAM floor), proj F32 1.4ms (BF16 half), rmsnorm/post-FFN/add fusion
   remainder ~2-3ms, host readback/sampling ~, attention 1.44ms.
3. FA2 M=32(d512)/M=64(d256) + d256 QK-once opt-out not done (fa2_d512 1628ms, d256 572ms still 30% prefill).
4. Q4/G4 gemm kernel throughput still ~3.5T (4.59s of 8.4s prefill); loader/shared occupancy further tuning not done.
5. Decode BDA/static reusable command buffers/descriptor caching/split sampling readback not done (host overhead
   small in profile but long-run/readback path still uses 1MB logits download+CPU argmax).
6. DFlash 5-layer drafter/skinny dot4 verify kernel not started; startup/load optimization, PLE GTT placement,
   full clean-window benchmark suite (5 prompts x 512 runs, startup) not rerun after all changes.
7. Realistic revised target sign-off remains pending (Rev11 numbers; user chose reorder option).


---

## Revision 13.9 — Task #1 Q4 quality-ledger experiment (no Q4/Q8 ledger reaches gate)

### Motivation from Strata/UD-Q4_K_XL inspection
Our Nemotron BF16 repo -> UD-Q4_K_XL GGUF (llama.cpp, same model) uses **5.37 bits/weight overall**,
not 4.25: dense FFN 5.78 bits (Q5_K 70%/Q6_K 30%), attention 6.18 bits (Q6/Q5/Q8/Q4_K), token embed
5.50 bits (Q5_K), PLE 4.61 bits (IQ4_NL), MTP block Q4_K. UD quality gate KLD=0.0249 same-top94.4%.
Our IRIS format currently supports only F32/Q8_0(8.5 bits)/Q4_AFFINE_G128(4.25 bits); ledger experiments
using `--keep-q8` (no code changes):

| Ledger (tokens=5, Q8 ref) | disk | Q4/Q8 params | T5 Q8||Q4 meanKL | top1 | short-ctx decode | 562 prefill |
|---|---:|---|---:|---:|---:|---:|
| plain default (Q4 G128 + PLE Q8 + L22/23 k/v Q8) | 5.2G | Q4 339 / Q8 5 | 1.399 | 60% | ~25.7 t/s (short) | 518 t/s |
| + embed_tokens Q8 (`q4emb`) | 5.6G | Q4 338 / Q8 6 | 1.395 | 60% | 23.34 t/s | - |
| attention + down_proj Q8 (`q4bal`) | 6.1G | Q4 169 / Q8 175 | 0.971 | 80% | 20.75 t/s | 522 t/s |
| attention + down_proj + embed Q8 (`q4allemb`) | 6.4G | Q4 168 / Q8 176 | 0.939 | 80% | - | - |

### Findings
- Promoting **embed/lm_head** Q8 alone does **nothing** (1.399 -> 1.395): output projection precision is not
  the bottleneck.
- Promoting all attention + down_proj to Q8 gives only 1.399 -> 0.939 (~1.5x), and dropping decode from
  25.7 to 20.8 t/s short-context. The dominant error is the bulk gate/up Q4 G=128 weights (plus coarse
  G=128 affine min/max vs Q4_K's adaptive sub-scales) — not a small ledger tweak.
- No Q4/Q8 ledger can approach KLD 0.0249; matching UD-Q4_K_XL requires ~5.4-5.9 bits + imatrix/adaptive
  formats (Q5_K/Q6_K/IQ4_NL); prior sweeps show Q4_K_M+imatrix at5.05bpw still KLD0.15.
- Decision needed: (a) add new intermediate-precision formats/kernels (e.g., 5-bit/6-bit block or
  sub-group affine + imatrix calibration) and accept UD-like 3.4GB/token stream (decode ~18-20 t/s at
  current kernel efficiency), or (b) revise the Q4 quality gate/target for the 4.25-bit tier. Current Q4
  speed (22.3 t/s @512 decode, 487 t/s prefill) is incompatible with matching UD-Q4_K_XL quality with
  the existing formats.


---

## Revision 13.10 — Critic-approved direction for Task #1 quality (plan-only; no code)

### Adopted solution: modified Option C — dual/tri-tier ledgers with re-signed gates, gated by offline
### decision experiments. NO engine format/kernel work until the frontier proves it.

1. **Re-sign quality vs performance as a per-tier frontier (P0-1).** KLD<=0.0249 + 1.5x llama are jointly
   infeasible on this die with our existing formats; the gate was derived from UD-Q4_K_XL@~5.9 streamed
   bits. Gates become per tier:
   - **fast** (existing 4.25-bit G128, PLE Q8, L22/23 kv Q8, no embed Q8 — P2-2 drop embed Q8): decode
     target >=27 t/s (re-signed from impossible32.1 = ~100% roofline; rational ~85% of 31.3 roofline),
     prefill4089 >=740 t/s; quality reported honestly (measured KL on fixed protocol), no UD-claim.
   - **balanced** (new mid profile only if frontier proves; or best existing ledger if not): decode >=21.4
     t/s (llama UD parity), prefill >=700 t/s; quality gate per frontier.
   - **quality** (only if new format/kernels approved later): decode >=18 t/s, prefill >=600 t/s; target
     KLD<=0.0249/top1>=94.4/PPL<=118.85 only if achievable within dense-bit budget.
2. **Protocol reconciliation first (P0-2).** Current comparisons mix llama 100-chunk KLD (vs llama Q8) with
   our T=5 gate prompt KL (vs our Q8). Experiment 1: run UD-Q4_K_XL and Q4_K_M+imatrix through the SAME
   T=5 prompt gate (our Q8 reference) and tabulate alongside our fast/q4bal ledgers; also run our Q4
   ledger quality through the 100-chunk harness where feasible (or clearly mark T5-only). Acceptance: one
   comparable table before any gate conclusion.
3. **Frontier sweep (P1-3) on the same GGUF, one fixed eval protocol (100 chunks x 512, KLD + same-top +
   PPL(kl)), T=5 spot checks.** Grid: streamed-bpw points {4.6, 5.0, 5.4, 5.8, 6.2} x imatrix {off,
   300-chunk} x profile {uniform, attention+down elevated*}; existing sweep results reused where they match
   the protocol; `*` custom per-tensor profiles evaluated via llama-quantize/types where feasible, else
   documented as unsupported by the tool and approximated by the closest llama type combination. Include a
   PLE-mirrored variant (PLE ~4.6 bits like UD IQ4_NL) alongside our PLE-Q8 ledger since PLE is gather-only
   and our PLE-Q8 is better than UD's PLE, which may let the dense budget sit a bit below 5.9.
   **Pre-registered unlock rule:** engine format/kernel work proceeds ONLY if KLD<=0.0249 AND top1>=94.4
   at streamed dense budget <= B_max; B_max set from the quality-tier floor at current measured decode
   efficiency: ~3.2 GB/token / dense ~5.5-5.8 bits for >=18 t/s no-draft (if decode efficiency rises later,
   B_max can be revisited). Otherwise Option B is cancelled and the gate is re-signed to the measured
   frontier.
4. **D probe (imatrix-weighted G128 re-quant, P1-2)**: reuse llama imatrix tensor to importance-weight
   scale/min selection inside existing G128 format (no new kernels). Acceptance for shipping as `balanced`:
   <= ~0.5-0.7 T5 KL (or equivalent 100-chunk KLD) at <=4.5 bpb streamed; expected llama evidence ~2.5x
   reduction 1.4 -> ~0.5-0.7, still ~20x from 0.0249; cannot alone pass gate.
5. **Sequencing / no wasted engine work (P0-3):** steps 1-3 (offline/diagnostic) first; only after their
   results and critic re-review can any subblock/packed-5/6-bit/imatrix engine format be implemented.
6. **P1-1 note:** existing `attention+down Q8` ledger (6.1-6.4GB, KL0.94, decode20.75) is NOT labeled
   quality; it would be dropped or re-signed as balanced only with its own gate. G128->G32/G64 subblock
   size is expected to be the larger structural lever than bit count within our existing format.

### Next batch (decision experiments only; no engine code; no source shader changes)
- E1 protocol reconciliation table (UD-Q4_K_XL, Q4_K_M+imatrix, fast, q4bal on T5 gate + 100-chunk where
  feasible).
- E2 missing llama frontier points (Q5_K_M/Q6_K + 300-chunk imatrix, target-bpw 5.4/5.8/6.2 + imatrix,
  PLE-mirrored check) with KLD/top1/PPL; produce frontier curve and apply pre-registered unlock rule.
- E3 imatrix-weighted G128 probe (host quantizer experiment only; no kernels) acceptance log.
After results: submit to iris-critic for AGREE before any engine format/kernel decisions; report to user.


---

## Revision 13.11 — E1/E2 results + Strata gfx1103 research review; Option B cancelled; final solution

### E1 protocol reconciliation (T=5 gate, tokens 2,100,200,300,400, KL vs our Q8 logs)
| Variant | mean KL | max KL | top1 |
|---|---:|---:|---:|
| our Q8 vs llama Q8 ref | 0.00543 | 0.01198 | 100% |
| UD-Q4_K_XL (llama) | **0.05581** | 0.17886 | 80% (5 tok sample) |
| Q4_K_M + imatrix2 (llama) | 0.20750 | 0.56463 | 100% |
| our fast Q4 G128 (2.57GB) | 1.39935 | 2.23736 | 60% |
| our attention+down Q8 (3.35GB) | 0.97141 | 2.43492 | 80% |
| our attention+down+embed Q8 | 0.93874 | 2.33470 | 80% |

**Independent Strata validation**: Strata's 4,995-position teacher-forced decode-window top-64 KL protocol reports
UD-Q4_K_XL mean KL **0.056**, same-top 93.09%, PPL 4.068 vs Q8 4.052. This matches our UD T=5 mean KL 0.0558 —
our gate prompt is on the same scale (the 0.0249 100-chunk KLD is a different KL definition/protocol). Our fast Q4
is ~25x UD on the comparable protocol (not 56x), still far off; embed Q8 dead; attention+down Q8 ~17x UD.

### E2 frontier points (llama, 100 chunks x512, KL vs llama Q8 logits; 300-chunk imatrix)
| Variant | stream GB | stream bpb | gather GB | Mean KLD | same top | PPL(Q) |
|---|---:|---:|---:|---:|---:|---:|
| target-bpw 5.4 + imatrix2 | 3.434 | 5.880 | 1.585 | 0.03949 ±0.00090 | 92.52% | 116.62 |
| target-bpw 5.8 + imatrix2 | 3.458 | 5.921 | 1.938 | 0.03584 ±0.00079 | 92.97% | 115.10 |
(previous) Q4_K_M+imatrix2 | 2.949 | 5.049 | 2.312 | 0.15084 | 85.27% | 115.82
(previous) target-bpw 4.4+imatrix2 | 2.869 | 4.912 | 1.211 | 0.10491 | 88.08% | 117.86
UD-Q4_K_XL baseline | 3.459 | 5.90 | 1.64? | **0.0249** | **94.4%** | 118.85
(tool note: 5.4/5.8 target-bpw shifted PLE gather bits mainly; dense stream ~3.44-3.46GB both fail KLD/top gate.)

**Pre-registered unlock rule applied:** neither point reaches KLD<=0.0249 AND top1>=94.4%, and streamed bpb is above
B_max (~5.8 dense/3.2GB). **Option B (new 5/6-bit subblock engine format/kernels) is CANCELLED.** The quality gate
is re-signed to the measured frontier: `fast` keeps 4.25-bit G128 with honest quality reporting (~25x UD KL on
comparable protocol, ~4-5x Q4_K_M+imatrix); `balanced`/`quality` tiers are not claimed unless a later user-backed
effort targets UD-Q6/UD-Q5-style formats (Strata's own yardstick: UD-Q5_K_XL KL0.038 @5.74bpb, UD-Q6_K_XL 0.033
@6.50bpb, UD-Q4_K_XL 0.056 @5.90bpb — note Strata KL scale differs from llama 100-chunk 0.0249).

### Strata gfx1103 research findings that change/validate our plan
- Strata has **no Vulkan LLM backend** (only HIP/ROCm for inference); its 780M Vulkan-vs-HIP image-gen datapoint is
  ~1.4-1.5x slower in Vulkan but setup **defaults to Vulkan on 780M** due to HIP queue eviction/MES resets with
  `cwsr_enable!=0`. Validates our Vulkan/RADV-only choice; deploying Strata HIP on our box needs kernel boot-param
  change (cwsr=0) + reboot + ROCm10.1 build (apt has7.1) and offers no engine-format comparison for gemma4 anyway.
- Quality yardstick (adopt): multi-domain fixed token set, teacher-forced decode windows, dump top-64 log-probs,
  KL(ref||quant) over ref top-64 + same-top + p99 + PPL; separate full-vocab prompt KL over ~20 prompts. Per-block
  **least-squares scale optimization** instead of max-abs on our Q4 G128 blocks (Strata Q2_0 notes ggml max-abs
  never uses top level); per-tensor role split; **gate every bit-changing kernel/format on measured KL**.
- Decode lessons (future perf batches): q8_1 activation image + per-32 scales with native dot4 (our Q4 decode already
  uses dot4/G128; consider G32 activation + per-group FMA, but not needed for G128); one subgroup/output row with
  activations read once per multiple rows; RPB/RPW row interleaving; DPP/butterfly reductions without LDS; multi-column
  windows (MTP/verify T=8..16 int8 WMMA); decode attention lane slice read once into registers + reduced shuffles;
  KV int8 (scale per64) / FWHT-rotated Q4_0 for long context; MTP measured optimum `--spec 2` on 780M, lookup-chain4
  +2.3%, DFlash not in gfx1103 stack (MTP is their drafter).
- Prefill lessons: MAGIC 0x4B400000 int32->float conversion; LDS sizing to occupancy cliffs + bank-free strides;
  double-buffered weight tiles/BK64 staging; hi+lo FP16 split vs rounding-level PA_FAST as explicit quality/speed knob;
  per-kernel KL-gated fast int8 path (PF_FUSED +30% @2K / +13% @8K at KL ratio1.10).
- UMA/memory safety (portable): gfx1103 dispatch guard <=1s (`max_prefill_chunk=512` Linux/256 WDDM, flush every 8
  layer visits, persistent blocks 2*(cu-min(cu/4,2))); usable budget = min(device free, MemAvailable - max(8GiB, 8%
  RAM)); posix_fadvise(DONTNEED) after loading model; MADV_NOHUGEPAGE on large host arenas; settle before ready; PLE
  on-card dequant / direct reads for SSD; bounded staging ring. Iris currently has none of fadvise/madvise/host-RAM
  guard (only 64MB streaming reads at load).
- HIP-only/non-portable (do not chase): hipBLASLt solution-id table, cwsr sysfs gate, waves_per_eu VGPR caps,
  s_waitcnt-only LDS barrier, nontemporal loads, PDL, hardcoded gfx11 WMMA lane layouts, CUDA/SYCL/Metal paths.

### Final solution (modified C)
1. **Cancel Option B** (no new Q5/Q6/subblock engine formats). Ship `fast` 4.25-bit Q4 as the default speed tier with
   honest measured quality (~25x UD KL on comparable top-64/protocol; beats llama UD decode22.3>21.4, prefill487 vs878
   still under optimization). Do not label q4bal/q4allemb as quality; keep as optional experiments only if user asks.
2. **One last cheap quality batch (E3, host quantizer only, zero kernel changes):** per-block least-squares scale/min
   selection for Q4 G128 (minimize squared error vs plain max-abs min/max; optional importance weighting if cheap),
   pre-registered acceptance: improve fast T5 mean KL from1.399 to <=0.70 at same 4.25 bits and identical decode bytes;
   if it passes, ship; if not, revert. (Strata Q2_0 precedent; no new kernels.)
3. **Quality harness alignment (scripts only):** add Strata-style top-64 KL/p99 metric over fixed multi-domain prompts
   using existing logits dumps, plus report UD-Q4_K_XL/Q4_K_M+imatrix/Q4-fast on one table.
4. **Performance next (separate batches, critic-gated):** decode overhead/row-interleaving/butterfly reductions,
   descriptor/BDA/static decode command buffers, BF16 proj, FA2 M=32/64, Q4 WMMA tuning, DFlash drafter+T=8 verify.
   Apply Strata lessons: MAGIC int32->float, LDS occupancy/bank strides, MTP spec2/adaptive cost-table findings.
5. **UMA hygiene (cheap host-only, separate batch):** posix_fadvise DONTNEED after model load, MADV_NOHUGEPAGE on large
   allocations, host-RAM-aware memory guard, prefill dispatch-chunk cap/flush for gfx1103 stability.

### Requested next approval
Approve E3 host-quantizer least-squares experiment (edit src/quantize.cpp only; no kernels/shaders) + script metric
alignment. Wait for critic AGREE before code.


### Revision 13.11 amendments (after critic CHANGES_REQUIRED)

- **P1-1 E3 implementation scope corrected:** the per-block Q4 G128 quantizer lives in the shared inline
  `quantize_q4_affine_g128_row()` in `src/iris_format.hpp` (also called by `src/model.cpp:177/333`
  selftest/synthetic paths), not in `src/quantize.cpp`. E3 will add an **opt-in least-squares variant**
  (new function or parameter) in `iris_format.hpp` used **only by the offline `quantize.cpp` driver**;
  all runtime/selftest call sites stay on max-abs until E3 passes, and `q4_format_selftest_quiet()` (plus any
  affected selftest) is re-run. The LS fit will be rounding-aware for the fp16 `s`/`m` storage (fit-then-round
  or refinement) so on-disk solid values match the fit. No kernels/shaders.
- **P1-2 E3 acceptance gate strengthened:** acceptance requires BOTH (a) fast T5 mean KL <=0.70 (from 1.399)
  AND (b) non-regressing/improved score on the multi-domain top-64 KL/p99 protocol over fixed prompts using
  existing logits dumps; that script-only harness runs before or alongside E3, and E3 ships only if both hold,
  else revert to max-abs. The 5-token sample alone is never sufficient to ship a quantizer change.
- **P2-1 tier-label supersession:** this revision explicitly supersedes Revision 13.10 §4's "ship as balanced
  <=4.5bpb" ship condition; E3 is re-scoped to `fast` tier at 4.25 bits (no balanced/quality tier claim).
- **P2-2 E2 grid completeness logged:** the 6.2-bpw frontier point is consciously skipped because it already
  exceeds B_max (~5.8/3.2GB) and the unlock rule is already failed; the PLE-mirrored variant is only partially
  substituted by the tb5.4/tb5.8 points (which shifted PLE gather bits). UD baseline gather column is marked
  estimated (1.64?) pending exact re-inspection; these are logged omissions, not silent skips.
- **P2-3 temp-artifact hygiene rule:** all multi-GB temporary GGUFs/artifacts for future experiments go to the
  main disk (`logs/...`, 716GB free), never `/tmp` tmpfs (12GB), with a pre-run `df -h` space check; the earlier
  tb54 failure was caused by filling tmpfs with temp GGUFs and is cleaned.


---

## Revision 13.12 — E3 least-squares quantizer REJECTED/reverted; multi-domain top-64 harness live

### E3 execution (approved opt-in LS quantizer)
- Added `quantize_q4_affine_g128_row_ls()` in `src/iris_format.hpp` (offline driver only, `--q4-ls`);
  fit-then-round fp16 s/m with 6 assignment/LS refinement iterations, keeping per-block best SSE.
  Offline `--q4-ls` quantization of fast ledger took 279.9s, output 5.2G, `q4_format_selftest: PASS`.
- **Result: T=5 Q8||Q4-LS meanKL=2.193, maxKL=5.594, top1=60% vs base max-abs 1.399/2.237/60%**
  (worse). MSE-optimal block fitting hurts model KL, likely because weight outliers/salient channels matter
  far more than uniform block SSE (max-abs preserves outlier range; LS shrinks scale to bulk).
- **Pre-registered gate failed (target <=0.70 and non-regressing multi-domain). Reverted both files cleanly**
  (`grep q4_ls` = 0 hits in iris_format.hpp/quantize.cpp), rebuilt, selftest PASS, candidate
  `nemotron-q4ls.iris` deleted. No kernels/shaders touched.

### Multi-domain top-64 quality harness (scripts/quality_topk.py, script-only)
Fixed 5 domains (English prose, code, docs/technical, dialogue, multilingual) rendered with the model
chat template (enable_thinking=false), teacher-forced answer tokens (32-48 per domain), reference = our Q8.
Metrics: full-vocab KL, top-64 KL (p99), same-top %, teacher-forced PPL.
| Model | KL_full | p99 | KL_top64 | p99 | same-top | PPL |
|---|---:|---:|---:|---:|---:|---:|
| q4fast (4.25b, 5.2G) | 0.5972 | 4.927 | 0.5815 | 4.832 | 75.09% | 3513.8 |
| UD-Q4_K_XL (5.37b) | 0.0151 | 0.195 | 0.0150 | 0.194 | 96.69% | 4547.6 |
(per-domain q4fast top1 66-85%; UD 92-100%; multilang UD KL0.0077, q4fast0.3236; code UD0.0118
q4fast0.5957). Raw un-templated prose had huge PPL (not used); chat-templated answer-token protocol is
now the standard multi-domain metric/log JSON at logs/quality_topk/quality_topk.json.

### Current status / next
Quality: fast Q4 is honestly documented (~25-40x UD KL on comparable top-64 protocols); no engine format
work; E3 rejected. Next automate batches (prepare plan + iris-critic approval before code): decode/prefill
performance, then host UMA hygiene. See PERF_PROFILE.md for latest Q4 decode breakdown.


---

## Revision 13.13 — Next performance batch plan: Q8 decode dot4 kernel (critic approval requested)

### Motivation / measured state
- Q8 decode512 is **13.23 t/s** (~75.6 ms/token; streamed ~5.2GB => ~69 GB/s) vs llama Q8 15.8 t/s.
- Current `matmul_q8.comp` (used for T=1 decode and lm_head rows): WG256 per output row, 256 threads loop
  blocks with scalar per-byte `q8()` multiplies (32 int multiplies per block) then 9-step shared-tree reduce.
  Q4 decode by contrast uses `matmul_q4.comp`: WG256=8 waves, one wave32 per output row (8 rows/WG),
  activation staged once per WG in shared, coalesced loads, `dotPacked4x8EXT`, shuffle reductions — reaches
  22.33 t/s decode512 (~92% DRAM floor).
- Strata lessons: native int8 dot4, one subgroup/output row, activations read once per row block, reductions
  without LDS; q8_1 per-32 scales.

### Planned change (shader + host + selftest; no format/RADV change)
1. New `src/shaders/matmul_q8_dot.comp`:
   - WG=256 (8 wave32); wave32 owns one output row, **8 rows per WG**, grid=(ceil(OUT/8), T, 1), T loop y.
   - Shared staging once per WG row: activation `b_xq` padded 9-word blocks [scale word + 8 data words]:
     `sX[block*8+word]` data words (max nb=IN/32<=320 for IN<=10240 =>2560 words=10 KB) + `sXS[nb]`
     scales (~1.3 KB); total ~11.3 KB shared (Q4 uses 10.8 KB).
   - Wave lane mapping: `m=lane>>3` (4 blocks concurrently), `w=lane&7` (one data word=4 weights per lane);
     per iteration gb+=4: weight word from padded layout `W[(o*nb+block)*9 +1+w]` (coalesced across lanes
     with 1-word scale gaps), activation word `sX[block*8+w]` (contiguous, conflict-free), signed int8
     `dotPacked4x8EXT`; reduce 8-lane block group with 3 `subgroupShuffle` xor (1,2,4); each block result
     multiplied `float(sum) * (dw * dx)` (weight scale word0 lower16, activation scale sXS, both f16->f32)
     and accumulated in block order; final xor-shuffle across 4 block-lane groups (xor8,xor16); lane0 writes
     `y[t*OUT+o]=acc*yscale`.
   - Guards: dispatch only if `IN%32==0 && IN/32<=320`; else fallback existing `p_matmul_q8`. Applies to both
     decode matmuls and lm_head Q8 path via q8_gemm tin<2. New env off-switch `IRIS_NO_Q8_DOT=1` fallback.
   - Numeric semantics: block dot is exact int32, scale f16 product rounded then multiplied/accumulated in f32
     (matches Q8_0 reference within tolerance; accumulation order differs from old per-thread-loop + shared
     tree, so compare logits/KL and document; Q8 prefill/gate T=5 unaffected because T>=2 uses WMMA/tiled).
2. Host (`src/model.cpp/.hpp`):
   - load `p_matmul_q8_dot` `loadp("matmul_q8_dot", 3, 32, true)` in try/catch (fallback old if unavailable),
     pipeline invariant subgroup32/full required as WMMA paths.
   - `selftest_q8_dot` startup check comparing new kernel to CPU reference (q8 block32 integer dot + f16 scale
     product, sequential block accumulation) on cases: T=1 IN=256 OUT=64 yscale1.0; T=1 IN=2560 OUT=512
     yscale0.75; OUT not multiple of8 (e.g., OUT=37) guard/tail; zero-scale/subnormal scales; tolerance/bits
     recorded. Existing selftests reused/verified.
   - Dispatch in `q8_gemm` for `tin<2`: use new pipeline when enabled/ready/guarded; else existing.
3. Regression/acceptance matrix:
   - Startup selftests all PASS (including new Q8 dot cases and existing Q4/Q8/WMMA/decode-attn tests).
   - Q8 gate `IRIS_REF_ATTN=1` T=5 meanKL **0.00379278** unchanged, top1 5/5 top5 5/5; FA2 gate
     **0.00543136** unchanged; Q4 logits/bit-identity unaffected; Q8 prefill562/4089 timings unchanged.
   - Q8 decode determinism: two runs same logits; compare old-vs-new decode logits/KL on fixed prompt and
     report maxdiff/KL (expected small from accumulation order; top1 unchanged or documented).
   - Performance: Q8 decode512 from13.23 t/s target **>=15.0 t/s** (ideally 15.5-16, close llama 15.8);
     record short-prompt gen and lm_head effect; Q4 decode unaffected/record.
   - Shaderstats: 0 spills/scratch; record VGPR/SGPR/LDS/Subgroups.
   - Docs: PERF_PROFILE + PERF_PLAN Rev13.14 sync.

### Requested approval
Approve implementing this Q8 decode dot4 kernel batch (shader + model.cpp/.hpp host wiring/selftest); no
format changes, no kernel changes outside Q8 decode. If approved, implement and validate; if not, list fixes.


### Revision 13.13 addendum — fresh Q8 decode profile cancels the Q8 dot4 batch (critic P0-1 confirmed)
Fresh `IRIS_PROFILE=1` Q8 profile (test_newcode prompt61, n_predict8, idle window):
- TIMINGS prompt_n=61 prefill=301.62ms (202.2 t/s) pred_n=8 gen=530.07ms (15.09 t/s short prompt).
- `PROFILE total_ms=769.319`: matmul_q8 **482.046ms (62.7%, n=2402, avg=0.2007ms)**;
  matmul_q8_wmma 225.427ms (29.3%, n=344, prefill); rmsnorm16.51ms; matmul_f32 9.17ms;
  matmul_f32_tiled7.15ms; add_rmsnorm_quant_q8 6.27ms; gelu_mul_quant_q8 5.61ms; decode_attn d256/d512 ~4.5ms;
  quantize3.04ms; f32_to_f16 1.94ms; add_inplace1.69ms; other <2ms total.
- Decode matmul_q8 per token (~343 calls incl lm_head) ≈68.8ms for ~5.0GB streamed => **~73 GB/s (~91% ceiling)**;
  non-matmul GPU+host overhead ~7ms/token. A dot4 rewrite of matmul_q8 cannot reach 15.0 t/s (needs99%
  ceiling with zero overhead) and buys <0.5 t/s — **Q8 decode dot4 batch CANCELLED per pre-registered action**.
  Beating llama Q8 15.8 needs the 34B layout compaction (~5.306->4.99GB) + BF16 proj + overhead reduction,
  deferred as separate future plan (not part of this batch). Critic P1/P2 fixes to the cancelled batch recorded
  here as lessons: guard nb%4 tail, per-block term bit-identical `float(uint32 dot)*(f32(dw)*f32(dx))` with only
  cross-block sum order differing, add IN=10240/nb=320 + nb%4!=0 selftests, pre-register decode KL gate,
  explicit q8_dot_ok predicate + silent fallback, all waves stage/barrier before OUT guard, avoid PRE-barrier.

---

## Revision 13.14 — Next batch plan (host-only UMA hygiene; critic approval requested)

### Motivation (Strata gfx1103 findings)
Strata on 780M drops page cache after model load (posix_fadvise DONTNEED) because cached pages + pinned/GPU
allocations cause kcompactd migration and KFD/MES queue evictions/resets; their measured MemFree rose from
1.6-2.4GiB to 8.4-9.3GiB, late compaction passes 3/8 -> 0/8. Iris currently streams the 5.2-7.5GiB IRIS file via
pread in 64-140MB chunks then closes fd, leaving all clean page cache resident. Our box has 23GB OS-visible with
Athena services using RAM; freeing cache is low-risk and helps stability/headroom.

### Planned change (host-only, tiny)
- In `Model::load` (`src/model.cpp`), immediately before `::close(fd)` after all tensors are read/uploaded, call
  `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` (ignore failure / return value; file already fully consumed).
  No behavior change to weights, kernels, or logits. No madvise (Vulkan RADV owns buffer mappings); no kernel work.
- Optional small env diagnostic? None; keep batch strictly one syscall to minimize blast radius.
- Also record in docs that MAX_T=512 prefill chunks + cmd.flush() per chunk already satisfy Strata's gfx1103
  <=1s dispatch guard, and host arena MADV_NOHUGEPAGE/static command buffers remain future work.
### Acceptance
- Build clean; startup selftests all PASS; Q8 gate 0.00379278 / FA2 0.00543136 unchanged (no compute changed);
  Q4/Q8 logits bit-identical; prefill/decode timings unchanged within noise.
- Measure host `MemAvailable` before/after a Q8 (7.5G) model load+short run (clean window) to show page cache
  released; record in PERF_PROFILE/PERF_PLAN Rev13.15.
### Requested approval
Approve the one-syscall fadvise host batch in src/model.cpp (and docs). After this, next plans: FA2 M=32/M=64
prefill shader rewrite, then 34B Q8 layout compaction+BF16 proj/decode overhead.


### Revision 13.14 amendments (after critic CHANGES_REQUIRED)
- **P1-1 compaction gate added:** acceptance measurement records `/proc/vmstat` `compact_stall`, `compact_fail`,
  `compact_daemon_wake` (and `/sys/kernel/mm/compaction/*` if present) before/after the load+run, alongside
  MemAvailable; report deltas in Rev13.15/PROF. MemAvailable alone is insufficient.
- **P1-2 clean-page caveat:** DONTNEED only drops clean pages; measurement uses a model file that has completed
  writeback (not freshly written; note file age / run `sync` before "before" snapshot) and documents the caveat
  in PERF_PROFILE. Dirty-page under-reporting noted.
- **P2-1 log errno:** `posix_fadvise(...) != 0` logs one `fprintf(stderr, "fadvise DONTNEED failed: %s\n",
  strerror(errno))` instead of silently ignoring; still one syscall, no fatal behavior.
- **P2-2 startup latency note:** record TTFT/load-time delta in PERF_PROFILE; `DONTNEED` invalidates ~1.9M pages
  (tens to low-hundreds ms expected), so re-launches re-read the model cold (intended trade-off), not a regression.
- **P2-3 cleanup + portability:** remove leftover "Optional small env diagnostic? None..." wording; guard call
  with `#if defined(POSIX_FADV_DONTNEED)` (or Linux-only note) so non-glibc builds compile.


---

## Revision 13.15 — Host fadvise batch implemented & verified

- `src/model.cpp` Model::load: before `::close(fd)` after all tensor preads/uploads:
  `#if defined(POSIX_FADV_DONTNEED) { int fr = ::posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
  if (fr != 0) fprintf(stderr,"fadvise DONTNEED failed: %s\n", strerror(fr)); } #endif`
  (POSIX returns error code rather than setting errno; one syscall; non-fatal.)
- Build clean; iris-run startup selftests PASS; Q8 tokens 2,100,200,300,400 logits **bit_equal True vs logs/q8_c.bin** (maxdiff0.0); compute/kernels untouched.
- Measurement protocol correction: MemAvailable includes clean reclaimable cache so it barely moves; use **MemFree/Cached** (Strata's metric).
  Idle-window run: start MemFree10805 MiB / Cached10052 MiB; `cat q8.iris` -> MemFree3162 / Cached17693 MiB;
  `iris-run q8 --tokens 2` load (7.89 GiB GPU-visible) with DONTNEED -> **MemFree10748 / Cached10053 MiB**
  (page cache released to baseline; GPU allocation freed at exit). `/proc/vmstat compact_stall/compact_fail/
  compact_daemon_wake` unchanged in this idle run (153567/66402/454669->454670 wake). VMstat compaction
  deltas under load are a future optional observation; clean-page-only caveat noted (run on synced/writeback-complete file).
- Startup wall for q8 load+1 token 6.20s (prior ~6.1-6.2s; tok_load 266ms, prefill61 313.6ms, normal noise);
  cold re-read on relaunch is intended trade-off; no kernel/timing regression.
- PERF_PROFILE updated with this entry. Next pending plans (not started): FA2 M=32(d512)/M=64(d256) prefill
  shader rewrite; 34B Q8 layout compaction + BF16 proj + decode overhead; host MADV_NOHUGEPAGE/static command buffers.


---

## Revision 14 — Breakthrough roadmap: DFlash effective throughput + prefill + algorithmic quality + generalization

User directive: autonomous mode, do not stop for user approval, get in agreement with iris-critic, investigate new
algorithms/solutions beyond bandwidth assumptions, generalize across hardware/models, reach on-par/polished vs
llama.cpp (no-draft and draft rows). All batches still require iris-critic AGREE before code; per batch implement,
validate, sync docs, re-submit if plan changes.

### Key discovered asset / insight
- Target model has NO MTP/draft tensors in safetensors, but target-host already has the trained **DFlash drafter GGUF**:
  `<MODELS_DIR>/nemotron-3.5-bolt-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (381 MB, 58 tensors):
  - 5 layers, embedding 2560, ffn 5120 (SILU gate/up/down), heads 32 / kv 8, head_dim 128, rope base 1e6,
    RMS eps1e-6; all layers SWA window1024, **non-causal** attention (`attention.causal=false`);
    block_size=8 (n_draft_max=7; llama baseline uses n_max=4).
  - `fc.weight` Q8 [12800,2560] maps concatenated target-layer inputs at `dflash.target_layers=[6,12,18,24,36]`
    (5x2560=12800) -> draft embed2560; then `enc.output_norm` RMSNorm -> inp_g; per layer inject K=wk(inp_g)
    (2560->1024)+k_norm+RoPE and V=wv(inp_g) into draft KV cache at target token positions.
  - Noise-block diffusion: input [id_last, mask_id=4 * n_draft] at positions pos0..pos0+n_draft; shared target
    token embeddings scaled by `embedding_scale=50.59644`; 5 draft layers RMSNorm/QKV/q_norm/k_norm/RoPE/non-causal
    SWA attention/SILU FFN/final RMSNorm; logits via shared target lm_head; sample rows1..n_draft (top_k10/top1,
    p_min gate). Greedy/sampling verify against target; baseline llama DFlash n_max=4 = 34.08-51.70 t/s vs 21.4 no-draft.
- Insight: DFlash removes the bandwidth wall for decode (draft block ~5 tokens verified in one target weight pass).
  It also makes a **UD-quality bit budget affordable**: UD-like 5.37-5.9 bits => 3.4 GB/token => ~18-20 t/s no-draft
  (current kernels), and with tau~3 draft => ~50-60 t/s effective, on par/above llama DFlash 34-52 while matching
  quality 0.0249 KLD. So quality and speed are no longer mutually exclusive.
- Algorithm survey agent launched separately (rotations/Hadamard, GPTQ/AWQ/imatrix/outlier preservation, adaptive
  subblocks, speculative/MTP alternatives, early exit/sparsity, generalization); its report will refine Phase Q.

### Phase sequence (highest expected payoff first; each batch critic-gated)
- **Batch D0 — Batched small-T dot4 decode/verify kernels (T=1..8, Q4 G128 + Q8_0)**
  - Modify/extend `matmul_q4.comp` and Q8 decode path (new `matmul_q4_tbatch.comp`, `matmul_q8_tbatch.comp`):
    one wave32 per output row, weights loaded once per T-token batch and reused; activations read from global/L2
    (or chunk-staged shared) because T*IN bytes; per-token accumulators; preserve T=1 exact old kernels/gates;
    for T>=2 semantic per-token integer dot + f32 scale accumulation in same block order as scalar reference.
  - Purpose: target verify batch T=5 and draft layer matmuls T=8 without padding to BM128 (would be 25x compute).
    Memory-bound expectation: target verify ~35-45ms; Q8 draft matmuls ~5-8ms; lm_head T=4 shared ~5-8ms.
  - Wire behind feature flag/env; startup selftests for T=1/2/5/8 on Q4/Q8 shapes incl IN=12800 (fc), 2560, 5120,
    10240; bit/tolerance + determinism; benchmark T=5 matmul aggregate vs llama target.
- **Batch D1 — DFlash drafter loader + encoder/inject + feature capture**
  - Convert drafter GGUF Q8->IRIS container (offline script or generic GGUF loader) or add generic tensor loader;
    load draft config/tensors into GPU (Q8 padded 36B layout reuse).
  - Target forward: capture layer-input residual `b_x` at layers [6,12,18,24,36] into a feature buffer
    [T,5,2560] F32 (feature tap = layer input residual; verify vs llama layer_inp semantics with dump compare).
  - Draft encoder/inject kernel path: fc Q8 matmul 12800->2560 (T>1 batched/WMMA path; prefill chunks & decode),
    RMSNorm enc.output_norm, per-layer K/V linear + k_norm + RoPE + store into draft KV cache [5][pos][8][128] f16.
  - Tests: compare encoder inp_g and injected K/V against llama.cpp draft oracle for a fixed prompt (dump hooks
    or Python reference implementing same math); deterministic; no target regression.
- **Batch D2 — Draft noise-block forward (5 layers) + attention**
  - Shaders/path for T<=8 non-causal SWA-1024 draft attention (32Q/8KV/head128, context KV + block KV, mask
    matching llama.cpp non-causal + is_masked_swa rules), draft RMSNorm/q_norm/k_norm/RoPE/SILU FFN, shared target
    embed scale50.59644, shared target lm_head, sample rows1..n_draft with top_k10/top1 & p_min.
  - Reuse batched dot4 kernels (D0); optional D128 decode-attn style kernel for context KV; NV-shared target
    Q4 lm_head T<=5; selftest vs Python/llama oracle; draft-only speed target ~10-15ms/cycle.
- **Batch D3 — Speculative generation loop + verification + benchmarks**
  - Target verify forward on [id_last, drafts...] T<=8 with batched dot4 kernels; accept accepted prefix; update
    target KV and draft KV injection for accepted tokens only; rollback draft KV for rejected; exact greedy
    equality and sampling-correct verification semantics; tune n_max 1..7, p_min; benchmark all 5 prompts vs
    llama DFlash n=4 (34.1-52.0 t/s) and no-draft rows; determinism/gate checks; env switches (IRIS_DFLASH path,
    n_max, prefix cache).
- **Batch P1 — Prefill speed to llama parity+**
  - FA2 M=32(d512)/M=64(d256) WG256 rewrite (checking maxComputeSharedMemorySize), grid ordering, online/two-pass
    tradeoff; Q4/Q8 WMMA tiling/tuning; BF16 `per_layer_model_proj`; persistent/fused elementwise; q8 34B layout
    compaction + decode overhead (static command buffers/BDA/GPU sampling). Targets: Q4 prefill4089 >=878,
    stretch >1045; Q8 prefill >=1045; Q8 decode >=15.8; Q4 no-draft decode >=27-29; Q4 DFlash >= baseline DFlash.
- **Batch Q — Algorithmic quality (offline frontier -> engine formats)**
  - Pending research report; candidates: Hadamard/FWHT rotation + affine G32/G64/G128 quantization; outlier-channel
    mixed precision (keep small channel fraction Q8/F32); activation-aware/AWQ scaling; GPTQ/OBS error compensation;
    non-linear IQ4 codebook; adaptive subblock Q4_K/Q5_K/Q6_K style format; imatrix/sensitivity ledger; per-layer
    KL-sensitivity allocation. Offline experiments vs 100-chunk KLD/top1/PPL before any kernel format work.
    Engine goal: reach KLD<=0.0249/top1>=94.4/PPL<=118.85 at <=5.9 streamed bits (or fewer) with DFlash making
    the extra stream bytes affordable (no-draft ~18-20 t/s, effective DFlash ~50+ t/s).
- **Batch G — Generalization across hardware/models**
  - Runtime config-driven shapes (no MAXG80/IN<=10240/MAX_T512 hardcodes; dynamic shared budgets), architecture
    abstraction for gemma4/dflash and other model families/activations/rope/vocab/head dims/sliding patterns;
    generic quantizer auto-ledger from config+sensitivity; Vulkan feature tiers/fallbacks (dot4/WMMA f16/int8/
    subgroup32; CPU/mobile fallback where feasible); tests on synthetic configs + second model (e.g. LFM2.5 GGUF
    converter); documentation and benchmark harness generalized.
- **Batch H — Polish/QA**: full clean-window benchmark (startup, prompt reading, 5 prompts, 4096 decode, draft,
  determinism, quality gates, memory), servernspe/CLI? (if in scope), docs sync, cleanup, final report.

### Requested critic agreement now
Confirm this is the best solution/direction beyond bandwidth limits and approve **Batch D0** (batched small-T
dot4 Q4/Q8 decode/verify kernels with selftests, T=1 old-path unchanged, T=2..8 semantics + benchmark).
If you want a different first batch/order or additional safeguards (e.g., require an oracle-vs-llama draft logits
check before D1/D2, exact acceptance-rate protocol, rollback tests, generalization invariants), specify them.


### Revision 14 amendments (after critic CHANGES_REQUIRED; D0 may start after these are recorded)

- **P0-1 tau measured + go/no-go:** Extracted llama clean DFlash n_max=4 stats from `baselines/bench/draft_clean_server.log`/`.json`:
  prompt0 acceptance 0.578-0.667 mean len 3.31-3.65; prompt1 0.503-0.519 mean3.01-3.08; prompt2 0.299-0.330 mean2.19-2.32;
  prompt3 0.312-0.681 mean 2.24-3.72; prompt4 0.518-0.628 mean3.07-3.50; followup 0.45-0.62. So **tau~3.0-3.65**
  (not assumed3). Fix projections: llama DFlash34-52t/s implies cycle~65-95ms. D3 includes own tau/acceptance histogram
  side-by-side; **go/no-go after D2**: if our tau materially below llama at equal n_max, re-justify Phase Q bit budget
  before format work. Sweep n_max 1..7 in bench fairness (P2-8).
- **P0-2 quantized-target drift gate (D1):** drafter trained on fp16/bf16 target layer-input residuals; must measure
  drift of our Q4 G128 residuals vs BF16 safetensors residuals (max/KL) and draft-logits delta under Q4 target features
  vs oracle; documented fallback rule if drift large (e.g., capture features from higher-precision Q8 target model for
  drafting, or separate feature precision/ledger). No D2/D3 performance claim without drift recorded.
- **P1-3 Phase Q offline frontier runs in parallel with D-series** (host-only); **format-freeze gate** before any
  per-format specialization beyond a pluggable dequant/integer-dot front end in D0. D0 integer dot core format-agnostic
  where practical; do not hard-specialize beyond Q4/G128+Q8 existing formats without freeze review.
- **P1-4 target verify attention T=2..8 assigned explicitly to early D3** (or D0b): extend split-KV decode-attention
  to multiple queries with causal context + in-block prefix mask; selftest vs reference at T=2,5,8 including sliding
  window and block prefix; no D3 gate without it.
- **P1-5 oracle protocol pinned:** no F16 target GGUF currently on target-host (only UD-Q4/Q8 GGUF + drafter; `find` none).
  Plan: build/prepare an F16/BF16 target oracle (convert BF16 safetensors via llama.cpp convert or Python oracle) and
  validate the Python oracle against llama.cpp's observable draft token stream/acceptance before trusting it. llama
  UD/Q8 GGUF is perf/tau baseline only, not a draft-math oracle (different lm_head/target quant). D1 prefers offline
  GGUF->IRIS converter with bit-exact round-trip test over a generic loader.
- **P1-6 D1/D3 selftests:** D3 adds forced-rejection rollback test (inject divergent drafts; compare target-KV and
  draft-KV state bitwise vs no-draft run) and acceptance-protocol equality vs a Python reference implementing llama's
  exact greedy + p_min/top-k10 accept rule; GPU draft sampling RNG seed plumbing + determinism test.
- **P1-7 D0 selftest coverage:** T=1,2,5,6,7,8 (non-power-of-two), IN not multiple of vector width, IN=12800 Q8 fc vs
  MAXG80/IN<=10240 hardcodes (raise/guard or dynamic path before wiring), subgroup-64 compile fallback path where
  feasible (one-wave32/output-row design must not assume subgroup>32 without guard).
- **P2-9 draft SWA1024 eviction/position rule documented in D2** (context KV ring/window, block positions beyond
  window); **P2-10** Phase G golden bit-identical logits for all existing models (locked files); **P2-11** RNG seed
  discipline/determinism test.

Direction accepted; **D0 approved** with these recorded gates; D1+ require D0 validation + the above plan details.


---

## Revision 14.1 — D0 tbatch status + research report integrated (next: D0b verify redesign)

### D0 implementation status (files added/changed)
- `src/shaders/matmul_q8_tbatch.comp`: scalar-token-register Q8_0 batched-T (T<=8) decode kernel,
  wave32/output row, 4-block chunk shared activation staging, sequential block-order fma; selftests
  T=2/5/6/7/8 incl IN=12800 (fc), IN=5120, IN=10240? (Q4 covers 10240; Q8 covers 12800/5120), tails OUT=37:
  **all PASS mismatch=0**. Not wired into model dispatch (future draft path).
- `src/shaders/matmul_q4_tbatch.comp`: Q4 G128 batched-T kernel, WG256, R=4 output rows/wave, per-8-group
  chunk shared activation staging (T*8*33 words), dot4, grouped accumulation (partial per lane group
  myg over g=myg,myg+8,...; final cross-group reduce). Selftests T=1,2,5,6,7,8 incl IN=10240/OUT=37:
  **all PASS** vs grouped host ref (tol2e-4 scale).
- `src/model.cpp/.hpp`: new pipelines p_matmul_q4_tbatch (5 bindings, subgroup32/full) and p_matmul_q8_tbatch
  (3 bindings), startup selftests; IRIS_NO_Q4_TBATCH / IRIS_NO_Q8_TBATCH switches.
  **Q4 tbatch dispatch is opt-in via IRIS_USE_Q4_TBATCH=1 only**; default path unchanged.
- Default gate verification: iris-run Q4 T5 tokens2,100,200,300,400 vs `logs/q4_final1.bin` **bit_equal True**;
  Q8 vs `logs/q8_c.bin` **bit_equal True**; all existing selftests PASS.
- Measured opt-in path (`IRIS_USE_Q4_TBATCH=1 IRIS_PROFILE=1`, T=5 gate tokens):
  `matmul_q4_tbatch 79.543ms (83.9%, n=348, avg0.2286ms)` + non-matmul ~15ms => ~95ms verify-like forward;
  T=2 55.8ms, T=5 79.7ms, T=8 103.3ms. Initial naive R1 flush version was 221ms; grouped R4 improved to80ms.
  FULL-shared single-barrier variant tested (T<=5, 54KB shared) regressed to143.8ms (occupancy collapse) -> rejected.
- Drift: opt-in tbatch logits vs default WMMA/sequential path T=5 KL **0.0246** max0.0592, top1 1.0 (5 tokens) —
  not bit-exact (grouped accumulate order). This is too high to guarantee greedy verify equivalence; and
  80ms > target 35-45ms. **D0 does NOT meet performance/exactness gate; remains opt-in/off by default.**
- Next: **D0b verify-kernel redesign** — BM=16 cooperative-matrix WMMA tile (M padded16, not BM128; WG128
  4 waves N16 each or similar, integer WMMA group flush without per-lane shuffle replication) targeting
  T=5 verify <=45ms (weight-stream bound) with bit-exact-to-sequential/verify-vs-decode delta <=1e-3; or
  q4 tbatch stress test to prove lower drift; requires critic approval before code. Do not proceed D1/D2/D3
  until D0b passes timing + exactness gate.

### Algorithm research report integrated (background agent, 2026 sources)
- Official DFlash drafter `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash` =360.48M params, 5 Qwen3 layers,
  BF16 GGUF736MB (our local Q8 GGUF381MB matches), block8 (proposes7), SWA1024, target feature taps5 layers;
  measured AL 3.88 greedy/3.61 sampling MT-Bench, 3.61/3.42 SPEED-Bench; llama.cpp n_max7; verify T=8 free on
  780M (compute~16ms vs memory~45ms; free window up to T~20 current prefill eff, ~40-50 at llama 55%).
  Draft KV MUST stay f16 (quantized draft KV collapses AL; double WHT desyncs draft/verify).
  Draft lm_head should fuse draft+verify M=16 rows to share head read ~4-5ms.
  Lossless rejection sampling for T>0; greedy prefix T=0; dynamic n_max 3-5 long ctx/7 otherwise.
- Quality ladder (Phase Q): (1) full-vocab KLD harness first (top-64 KL is different; 0.0249 is full-vocab);
  per-tensor sensitivity ledger/imatrix mixed precision (lm_head/down/v/PLE at Q6/Q8) ~-40-70% KLD offline;
  (2) finer/adaptive G32/G64 subblocks ~-15-30% at equal bits/+0.15-0.3bpw; (3) Hadamard/FWHT rotation offline
  weights + fused online FWHT on matmul input ~-25-50% KLD (llama PR#21038/RQ fork: 4.40bpw KLD0.074,
  5.25→0.042, 5.93→0.035; KV rotated q4 KLD0.00798→0.00506); (4) GPTQ/Hessian error compensation ~-20-40%;
  (5) IQ4 LUT; (6) outlier-channel exceptions +0.19bpw; reject low-rank residual (white noise ~r/min), 2:4
  sparsity (no sparse WMMA in RDNA3/Vulkan coopmat), BitNet/ternary (needs retrain). Target recipe Q1+Q2+Q3+Q4
  at 4.6-4.9bpb => full-vocab KLD ~0.04-0.07 (parity class with UD/RQ at equal/lower bytes); DFlash multiplies
  decode by2.2-3x.
- Prefill/generalization: fused WMMA-f16 flash attention online softmax M32/64 + strict sliding-window clamp
  + GQA head packing + K64 superblocks/double-buffer; Fused residual+norm+rotate+quantize, gate+up+act;
  static cmd buffers/BDA/GPU sampling; KV ring/rotated; manifest-driven shapes/tile planner; Vulkan feature
  tiers T0-T3; drafter registry; full-vocab KLD/TV/flip-rate; AL assertion in CI; exactness protocol
  (verify-vs-decode logits <=1e-3, divergence top-2 gap threshold, greedy >=99% identity).
- Phase Q offline frontier will run in parallel with D0b (host-side); format-freeze gate before per-format
  specialization persists.


### Revision 14.2 amendments (after critic CHANGES_REQUIRED on D0 outcome/D0b plan)
- **Exactness gate pinned (P1):** primary gate = verify-vs-decode max |Δlogit| <= 1e-3 with top-2 gap margin
  rule and greedy identity >= 99% measured over >=100 positions x multiple prompts using G2 harness; bit-exactness
  to a WMMA-order host ref is secondary/optional only. No "or" disjunction; no 5-token drift claims.
- **Split timing gate:** D0b kernel gate = achieved GB/s vs measured 80.3 GB/s ceiling and llama 74 GB/s reference
  (report GB/s and ms); end-to-end verify <=45ms is a joint D0b + early-D3 batched verify attention + dispatch
  fusion gate, not D0b alone.
- **Floor calibration + decision rule before D0b code:** profile existing default Q4 matmul at T=1..8 to measure
  achievable floor; if floor >55-60ms, re-derive D3 economics with measured tau 3.0-3.65 (llama cycle65-95ms)
  rather than blocking D-series indefinitely. Record rule.
- **Sequencing:** D1 (drafter loader, taps [6,12,18,24,36], oracle validation, P0-2 quant drift) is timing-independent
  correctness infrastructure and may run in parallel with D0b; only D3 depends on D0b result. Verify attention
  T=2..8 stays assigned to early D3; D0b scope = matmul kernel only.
- **Carry safeguards:** D0b selftests T=1,2,5,6,7,8 incl OUT=37 tails and IN not multiple of WMMA K16; WG128/4-wave
  design must guard subgroup>32/compile fallback; run-to-run determinism test; spirv-val + spill stats; kill
  switches; default path gate-locked; padded 11 token rows asserted fully zeroed/masked in selftest.
- **Occupancy regression check:** record shared bytes/WG + derived occupancy for every new kernel in PERF_PROFILE;
  reject any variant regressing >~10% vs best alternative.
- **Time-box:** exact-order tbatch-shared-broadcast/lane-ownership probe bounded (cheap test only; naive sequential
  was shuffle-bound 221ms, don't open-ended fork); D0b BM16 WMMA proceeds.
- **Bookkeeping:** sync PROGRESS.md with Rev14.1/D0 status when next batch lands.


---

## Revision 14.3 — D0b BM16 WMMA verify kernel (bit-exact, 2.3x faster, misses speed gate)

- New `src/shaders/matmul_q4_wmma16.comp`: WG128 (4 wave32 N16 waves), tile BM=16 tokens x BN=64 outputs,
  shared rows80 stride36 words (A16+B64), single buffer, sequential group-order fma scale flush (same formula as
  matmul_q4_wmma). Grid (ceil(OUT/64), ceil(T/16)); requires IN%128==0; handles OUT tails.
- `src/model.cpp/.hpp`: p_matmul_q4_wmma16 pipeline, startup selftest mode (wmma16 cases T=1,2,5,6,7,8,16,17;
  IN=128/256/2560/10240; tails OUT=37; zero/subnormal scales), dispatch for tin>=2 && tin<=16 (and lm_head cn 2..16),
  replacing BM128 WMMA for small T; IRIS_NO_Q4_WMMA disables both.
- Validation:
  - All wmma16 selftests **PASS** (y_mismatch=0 maxerr=0 vs host sequential ref; bit-exact).
  - Default Q4 T=5 gate logits vs logs/q4_final1.bin **bit_equal True**; Q8 vs logs/q8_c.bin **bit_equal True**
    (all gates unchanged); all existing selftests PASS.
  - Profile T=2/5/8/16 gate-token forwards: `matmul_q4_wmma16` **91.85 / 92.06 / 92.53 / 93.26 ms** (n=344,
    avg~0.268ms) — constant because padded to BM16 — vs BM128 old ~210ms at T5 (**2.3x faster**).
- Gate status: bit-exactness PASS; speed **FAIL** (92ms / ~2.45GB = ~26.6 GB/s vs 80.3 ceiling and llama 74 GB/s
  reference; even padded16 ideal compute 9.5ms + memory30ms -> still occupancy/barrier limited; target <=45ms).
  End-to-end verify ~92+~15 non-matmul ~107ms currently => D3 economics must use measured tau 3.0-3.65 (llama
  cycle65-95ms); even 70-80ms verify can be competitive with AL~3.5 (~40-50 t/s) but we want closer to floor.
- Next D0c optimizations (same bit-exact formula): BN=128 WG256 8 N16 waves (halves activation A reuse cost,
  same weight stream, shared ~22KB -> same waves/CU), double-buffered A/B LDS (2x~22KB or B-plane double ~18KB)
  to overlap next-group global loads with current-group WMMA and cut 2 barriers/group -> 1; prefetch next group
  weights to registers; possibly BM16 BN64 double buffer first (25KB shared, 2 WG/CU). Target matmul <=45-55ms
  (>=~50-60 GB/s), report shared/WG + occupancy per critic. D1 (drafter loader/taps/oracle/drift) may proceed
  in parallel; D3 requires D0c result + early-D3 verify attention T=2..8.


---

## Revision 14.4 — D0c BN128 + register-prefetch WMMA variants benchmarked (still above 45ms floor)

- Added opt-in variants (default BN64 wmma16 untouched, both dispatch-off by default, full selftest matrices):
  - `src/shaders/matmul_q4_wmma16_bn128.comp` (WG256, 8 N16 waves, tile BM16xBN128, shared rows144 stride36
    ~20.7KB + scales ~1.2KB ~21.9KB; pipeline p_matmul_q4_wmma16_bn128; env IRIS_USE_WMMA16_BN128=1):
    selftests PASS bit-exact (T=1,2,3,4,5,6,7,8,16,17; IN=128/256/2560/10240; OUT tails37; zero/subnormal);
    profile T=2/5/8/16 = **102.06 / 101.91 / 101.58 / 103.81ms** -> **~10% slower than BN64 92ms**;
    rejected as production candidate (opt-in only).
  - `src/shaders/matmul_q4_wmma16_pf.comp` (BN64 WG128 + per-thread register prefetch of next group A/B/meta
    before computing current group; pipeline p_matmul_q4_wmma16_pf; env IRIS_USE_WMMA16_PREFETCH=1):
    selftests PASS bit-exact; profile T=2/5/8/16 = **106.02 / 84.19 / 83.72 / 113.31ms** -> T5/T8 ~9% faster
    but T2/T16 regress badly (likely activation A load traffic at T16: 16 valid rows vs5/8; prefetch VGPR
    pressure); not promoted to default; keep opt-in only.
  - Default Q4/Q8 T5 gates still bit_equal True vs locked logs/q4_final1.bin / logs/q8_c.bin; all selftests PASS.
- Conclusion D0c: tiling/prefetch variants do not close the 2.45GB weight stream + padded16 compute +
  barriers gap to <=45ms; best T5 verify matmul remains 84ms prefetch / 92ms BN64. Per Rev14.2 decision rule,
  D3 economics use measured tau3.0-3.65 (llama cycle65-95ms): even ~84-100ms verify + draft ~15ms + overhead
  yields ~30-40t/s effective, below llama DFlash34-52 unless prefill/attention/barrier work improves (D3 target
  needs further compute/occupancy work: int8 WMMA K64 superblocks/double-buffer, fused/tiled verify attention,
  overhead cuts). Phase Q offline frontier agent still running in background; its report will guide quality batches.


---

## Revision 14.5 — Phase Q offline frontier report integrated; next batch decision

### Phase Q measured results (host-only, logs/phaseq/REPORT.md; no engine source touched)
- llama.cpp commit e251ff1 has native Hadamard/FWHT code (prism.hadamard.*, build_hadamard_input, fwht.comp)
  but **Gemma4 explicitly rejected at load**; no manifest packer, SPLIT_MODE_TENSOR rejected. Offline prototypes
  used instead.
- Protocol table (fixed):
  - fast iris Q4 G128 4.25bpw: T5 KL1.399 top60%, topk KL_full0.597/KL_top64 0.5815/same-top75.09%;
  - UD-Q4_K_XL 5.90bpb: T5 0.05581, topk 0.01514/0.01502/96.69%, 100chunk KLD0.02492 same-top94.384 PPL118.85;
  - Q4_K_M+imatrix2 5.049bpb: T5 0.20750, 100chunk 0.150841/85.267/115.82 (topk not run);
  - tb44 4.912bpb: T5 0.12113 (5/5), topk 0.07149/0.07109/93.27%, 100chunk 0.104906/88.075/117.86;
  - tb54 5.880bpb: T5 0.05402 (5/5), topk 0.03070/0.03053/93.86%, 100chunk 0.039487/92.522/116.62;
  - tb58 5.921bpb: T5 0.03891 (4/5), topk 0.02767/0.02750/93.47%, 100chunk 0.035842/92.969/115.10.
  Notes: at equal ~5.9bpw llama target-bpw is still 1.4-1.6x worse than UD on 100-chunk and 1.8-2.0x worse on
  topk; 5-token gate misleads (tb54 matches UD); target-bpw spends extra bits on PLE gather (q3_K 1.211GB→q4_K
  1.585GB→q5_K 1.938GB) while dense stream plateaus3.43-3.46GB. Per-tensor ledgers saved.
- Offline WHT rotation + affine prototypes (7 real Q8 tensors, imatrix-energy weighted MSE vs fast G128 4bit):
  rotB128+G128 asym 4.25bpw = 0.842 (-16% MSE); G64 4.50bpw=0.780; rotB64+G64=0.679; G32 5.00bpw=0.584;
  rotB128+G32=0.517; top-1% energy columns→8bit at4.29bpw=0.649; top-5%→8bit at4.45bpw=0.531 (weighted MSE
  gains in high-activation directions; symmetric4bit much worse1.46x).
- Offline GPTQ prototype on blk.5.ffn_up (10240x2560, 8x16-token wikitext calibration): held-out RTN 0.01034
  → GPTQ0.00810 (-22%) → rotB128+GPTQ0.006435 (-38%), imatrix-wMSE -27%; train-H overfit collapses small
  sample; full-rank >2560 tokens/layer calibration required; np only34s/layer.
- Recommended Phase Q roadmap (~4.6-5.0 streamed bpb):
  1. P0 imatrix outlier-channel mixed precision inside existing G128 affine: top1-5% input columns (by imatrix
     in_sum2) at8-bit; +0.04-0.20bpw (23-117MB); predicted0.65-0.53x energy-weighted MSE; quantizer + sparse
     8-bit column path; highest ROI.
  2. P1 G64/G32 subblock affine (Q4_K-like): G64 +0.25bpw 0.78x; G32 4.5-5.0bpw ~0.58x proxy; combine P0+P1
     at4.6-4.7bpw predicted0.4-0.5x fast; KL gate before shipping.
  3. P2 rotation+FWHT optional: fold W*D*H, online FWHT on activations fused into quantize; ~16% extra MSE at
     G128, ~11% at G32, zero storage; feasible dims multiples128; PLE/tied-output basis consistency.
  4. P3 GPTQ with full-rank calibration.
  5. IQ4 codebook low ROI (llama IQ4_XS+imatrix 0.1769@4.598 worse than Q4_K_M+imatrix2 0.1508@5.049).
  Ceiling note: closing on UD at4.6-5.0bpw not supported without whole-model dynamic per-tensor allocation.
- Next batch decision requested from critic: (A) D1 DFlash loader/taps/oracle/drift (parallel correctness infra,
  no timing dependency), or (B) Phase Q P0 outlier-channel mixed-precision quantizer+kernel? Plan sequence can
  run A and B in parallel (different files: D1 model/draft loader+host refs; P0 quantizer/format/kernel).
  Recommend approve one for immediate code (we can implement both sequentially after explicit AGREE each).


---

## Revision 14.6 — D1a: tap semantics resolved + GGUF->IRIS drafter converter verified

### Tap-index resolution (critic gate 1)
- llama.cpp `src/models/gemma4.cpp:279`: `res->t_layer_inp[il] = inpL` BEFORE `attn_norm` of layer il =>
  0-based layer-input residual entering layer `il`. Drafter metadata `target_layers=[6,12,18,24,36]` maps to
  our `b_x` at loop start for layers 6/12/18/24/36 = llama dumps `l_out-5/l_out-11/l_out-17/l_out-23/l_out-35`.
  Old Rev4 note "taps [5,11,17,23,35]" used last-output-layer indices for the same tensor states (off-by-one
  naming only; resolved).
- Validated on two prompts with llama Q8 ref_dump (`baselines/ref/ref_dump --names "l_out-(5|11|17|23|35)$"`)
  vs iris Q8 `--dump-dir/--dump-layer`:
  - prompt1 tokens 2,100,200,300,400: rel diff 5.5e-4..4.7e-3, cos >=0.99979 all 5 taps;
  - prompt2 English tokens: rel diff 1.0e-3..2.3e-2, cos >=0.99896 all 5 taps.
  Matches within Q8 iris-vs-llama numerical envelope; tap semantics confirmed.

### D1a converter (verified, offline artifact)
- `scripts/gguf_to_iris_draft.py`: parses drafter GGUF (58 tensors: Q8_0 + F32), writes IRIS v1 container
  `models/iris/dflash-q8.iris` (383,108,416 bytes; header 4,416 B; config JSON architecture=dflash, 5 layers,
  H2560, FF5120, 32Q/8KV/head128, rope1e6, rms1e-6, block_size8, embedding_scale50.59644,
  target_layers[6,12,18,24,36], SWA1024 pattern all5 true, causal false, feature tap layer_input, mask4,
  shared target embed/lm_head). 2D dims reversed from GGUF [in,out] to IRIS [out,in]; raw Q8_0 34B blocks and
  F32 bytes preserved bit-exact.
- Roundtrip verification: parsed back IRIS, all 58 tensor name/dims/dtype/offset/bytes byte-equal, config_ok
  True -> **PASS mismatches=0**. (Critic gate 3 bit-exact requirement satisfied.)

### Remaining D1b (before D2)
- DraftModel IRIS loader (reuse Q8 34B->36B GPU conversion, F32 upload) + target tap capture buffer
  [T,5,H] (copy/scatter shader) behind `IRIS_DFLASH=1` (default untouched, gate bit_equal re-run).
- Draft encoder path: fc Q8 12800->2560 (T tokens), RMSNorm enc.output_norm -> inp_g; per-layer K=wk(inp_g)
  2560->1024 reshape [T,8,128], k_norm RMSNorm, RoPE positions, V=wv(inp_g) no norm, store into draft KV
  [5][pos][8][128] f16 (ring/SWA1024 rule documented; D2 non-causal mask semantics resolve now).
- Oracle self-validation gate: Python/llama observable draft stream validated before trusting oracle; compare
  inp_g max|Δ|<=1e-3, post-f16 K/V bit-equal or <=1 ULP, 3-run determinism.
- P0-2 drift gate: capture residuals from fast Q4 AND at least one UD/tb-class candidate; record max/KL and
  draft-logits delta; numeric fallback rule (e.g., Q8-feature drafting if ΔKL threshold exceeded).
- Phase Q A/B interaction: B (outlier-channel quantizer) must rerun drift gate after new quantizer lands.


---

## Revision 14.7 — D1b2 draft encoder/inject implemented & oracle/drift gates

### Implementation
- New `src/draft.hpp/.cpp`: `DraftModel` loads `models/iris/dflash-q8.iris` (58 tensors; Q8 34B stream-converted
  to 36B GPU layout, F32 uploaded), parses dflash config (5L,H2560,FF5120,32Q/8KV/head128,block8,SWA1024,
  causal0,embedding_scale50.59644,rms1e-6,rope1e6,mask4,target_layers[6,12,18,24,36]), resolves weights;
  `scripts/gguf_to_iris_draft.py` converter roundtrip bit-exact PASS (383,108,416B).
- New `src/shaders/dflash_capture.comp` + `PC_DflashCapture`: captures target residual b_x at layers
  [6,12,18,24,36] into `b_dflash_feats [T,5,H]` f32; startup capture selftest PASS mismatch=0; `IRIS_DFLASH=1`
  enables (default untouched). `dflash_feats` dump vs `l_out_{5,11,17,23,35}` dumps maxdiff **0**.
- `Model::draft_inject_features`: quantize features (IN12800) -> draft `fc` Q8 matmul 12800->2560 ->
  `enc.output_norm` RMSNorm -> quantize inp_g -> per draft layer K=attn_k(2560->1024), k_norm RMS per head128,
  RoPE base1e6 angles64 pos0, V=attn_v (no norm), f32->f16 store into draft KV `[layer][MAX_SEQ,8,128] f16` at
  target position pos0+T. Debug dumps `draft_enc_inp.bin`, `draft_k0.bin`, `draft_v0.bin`.
- Target logits with IRIS_DFLASH=1 + dump-dir are **bit_equal True** vs default (extra draft path does not alter
  target output); Q8 default gate vs logs/q8_c.bin bit_equal True; all selftests PASS.

### Oracle gate (Python `scripts/draft_inject_oracle.py`, IRIS weights + q8 activation recipe + RMSNorm + RoPE)
- `inp_g` vs oracle: **maxdiff 5.245e-6**, mean 1.44e-7, rel 3.67e-7 (gate <=1e-3 PASS).
- `draft_k0` f16: **99.902% bit-equal, max 1 ULP**, maxdiff 1.526e-5 (gate <=1 ULP PASS).
- `draft_v0` f16: **99.961% bit-equal, max 1 ULP**, maxdiff 1.526e-5 (PASS).
- Determinism: 3 runs identical SHA256 for dflash_feats, draft_enc_inp, draft_k0, draft_v0 -> PASS.

### P0-2 drift gate (features/encoder outputs across target quant candidates, same 5-token prompt)
| Candidate vs Q8 ref | feats max/relmax/rmsrel/cos | enc_inp max/relmax/rmsrel/cos |
|---|---|---|
| q4 fast (4.25b) | 9.83 / 0.0685 / 0.183 / 0.9831 | 1.57 / 0.110 / 0.398 / 0.9220 |
| q4bal (attn+down Q8) | 5.98 / 0.0416 / 0.146 / 0.9893 | 1.37 / 0.0963 / 0.335 / 0.9447 |
Per-tap q4 relmax [0.0092,0.0243,0.0539,0.0585,0.0685]; q4bal [0.0076,0.0118,0.0451,0.0433,0.0416].
- Note: llama UD-Q4 target (5.9bpb) also runs DFlash at tau3.0-3.65 despite its own quant drift vs BF16; drift
  alone is not a fail signal. **Numeric fallback rule recorded:** accept current target quant for drafting if
  D3 measured AL >=2.8 on the fixed prompt mix AND greedy identity >=99% (vs no-draft target); if AL <2.8 or
  identity <99%, fall back to capturing feature taps from a higher-precision target pass (Q8 or Q4-high ledger
  features) or improve ledger (Phase Q P0 rotation); re-baseline tau/drift then. Drift measurement must be
  re-run after any Phase Q P0 format/ledger change (A∩B interaction).
- Explored T5-only drift limitation noted; need multi-prompt >=100-position drift when D2/D3 harness available.

### Remaining D2/D3 (next)
- D2 draft noise-block forward: shared target embed gather*embedding_scale50.59644 for ids [id_last, mask4...],
  5 draft layers RMSNorm + Q8 matmuls (wire q8 tbatch T<=8 for draft speed) + q_norm/k_norm/RoPE +
  non-causal SWA1024 attention (context draft KV window + all block positions) + SILU(gate)*up FFN + residual +
  final output_norm; shared target lm_head (Q4) rows; sample rows1..n_draft top_k10/top1 & p_min.
- D3 speculative verify/spec loop + early-D3 batched verify attention T=2..8 + forced-rejection rollback and
  acceptance-protocol equality tests; benchmark vs llama DFlash n=4 (34-52 t/s) and n1..7 sweep.
- Phase Q B offline design/eval batch next in parallel (P0 outlier-channel quantizer eval vehicle full-vocab KLD).


---

## Revision 14.8 — D2 draft noise-block forward plan (critic approval requested)

### Scope (draft-only behind IRIS_DFLASH=1; default target path untouched)
1. Shared target embedding gather for noise tokens [id_last, mask=4 x (block_size-1)=7] with scale =
   drafter embedding_scale 50.59644 (sqrt(2560)) using existing embed_q4/embed_q8 shaders.
2. Draft layer linear path: reuse Q8 matmul quantization + new helper dispatch q8 tbatch for T<=8
   (p_matmul_q8_tbatch, T=block<=8, IN 2560/5120, OUT4096/1024/2560/5120) with fallback WMMA/tiled.
   draft weights: attn_q 2560->4096, k/v2560->1024, o4096->2560, ffn_gate/up2560->5120, down5120->2560.
3. Draft attention new shader `draft_attn_d128.comp` (T<=8 queries, 32Q/8KV/head128, non-causal):
   - queries at positions qpos=pos0+t; context keys from draft KV cache at positions p<pos0 (f16) and noise
     block keys computed in current pass K/KV at positions pos0+k (all visible; causal=false).
   - exact llama mask from llama-hparams.h is_masked_swa(STANDARD): key allowed iff qpos - keypos < 1024
     (for block keys t-k<=7 always allowed; context key p allowed iff pos0+t-p <1024; context loop range
     max(0, pos0+t-1023)..pos0-1). Softmax f32 exp, online/stable; GQA 4:1 share KV head.
   - q_norm RMS per head128 + RoPE base1e6 angles64 pos0 for Q; k_norm + RoPE for K; V no norm.
   - draft context KV window policy: full [MAX_SEQ,8,128] f16 storage for now; attention clamps to 1023 window;
     ring-buffer eviction for long ctx documented for later generalization.
4. Draft FFN: new fused `silu_mul_quant_q8.comp` = silu(gate)*up (x*sigmoid(x)) then same Q8 block quant
   semantics as quantize_q8; residual add + draft_layer norms via existing p_rmsnorm/p_add.
5. Draft final: output_norm RMS -> shared target lm_head rows T (Q4/Q8 tied embed) **without target softcap**
   (dflash hparams final_logit_softcapping=0; llama DFlash1 build_logits doesn't softcap; sampler reads raw);
   expose raw logits dump for D2 test and sample rows1..n_draft top1 (top_k10 reference) later D3.
6. Test entry: env `IRIS_DFLASH_BLOCK_TEST=<id_last>,<pos0>` after draft inject runs draft block forward for
   T=block_size=8 with ids [id_last, mask4 x 7] (positions pos0..pos0+7), writes draft_logits.bin [T,vocab] f32
   and draft_* debug dumps; default path logs bit_equal unchanged.
### Gates
- Default Q4/Q8 T5 gates bit_equal True; target logits with IRIS_DFLASH=1 bit_equal; all existing selftests PASS.
- New shader startup selftest: draft_attn_d128 vs host CPU reference for T=5, ctxlen=5/70/1030 (window clamp) and
  masked/full block cases tolerance <=2e-4; silu_mul_quant_q8 vs host reference bit-exact Q8 quant; determinism3 run.
- Python full-draft oracle (IRIS Q8 weights + Q8 activation recipe + f16 context KV + exact mask/RoPE/SiLU):
  compare draft logits for T=8, pos0=5 (short ctx) and pos0=70 fixed context: pinned max|Δlogit| <= 0.05,
  argmax match 100% on rows1..7 (row0 also reported); ctxlen1030 window exercised in draft_attn selftest;
  full oracle at pos0=1030 is deferred to D3 multi-chunk harness per amendment P1-6; record measured
  draft-logit Δ alongside the pinned gate on first run (gate <=0.05 + argmax100% rows1..7, revisit if measured
  near boundary), and use --max-seq>=1030 minimum (1031 safe). If mismatch investigate
  oracle vs shader before D3.
- Perf report: draft block forward time (target ~10-15ms/cycle goal; measure and record steps), shared/VGPR.
### Safeguards
- No format changes; shaders spirv-val, 0 spills report; kill switch IRIS_NO_DFLASH_BLOCK; default dispatch untouched.
- D3 spec loop/verify/rollback NOT in this batch; verify attention T=2..8 remains early D3.


### Revision 14.8 amendments (after critic CHANGES_REQUIRED)
- **P0-1 block definition unified:** D2 noise block is exactly T=block_size=8 tokens
  `[id_last @ pos0, mask_token_id=4 @ pos0+1 .. pos0+7]`; no alternate T=n_max+1 wording.
- **P0-2 draft KV mutation contract pinned: NO-WRITE.** Draft noise-block K/V stay in temporary buffers; the
  persisted draft_kv cache (positions < pos0) is never modified by the block forward. Context keys read from
  draft_kv p<pos0; noise block keys all visible from temporary K/V. Gate: SHA256 of draft_kv_k/v for all 5 layers
  identical before/after noise-block forward. Equivalence to llama's write+seq_rm(pos0,-1) documented: entries
  >=pos0 are never read as context before next process() overwrites them; D3 rollback relies on this purity.
- **P1-3 kq scale pinned:** draft `kq_scale = 1/sqrt(128) = 0.08838834764831845`; no V scale
  (no V scaling multiply applied (disabled; not a multiplicative zero)). Applies to both shader and oracle.
- **P1-4 load-time asserts:** DraftModel::load hard-fails if embedding_scale bits != f32(50.59644317626953),
  causal != false, sliding_window != 1024, mask_token_id != 4, rope_freq_base != 1e6, rms eps !=1e-6, or config indicates softcap/logit scale candidate (D2 uses raw logits
  no softcap). Exact llama.cpp drafter scale keys are `dflash.attention.scale` (f_attention_scale) and
  `dflash.attention.value_scale` (f_attn_value_scale); assert each is absent-or-exactly-0 (gguf dump confirms both
  absent on the real drafter), matching kq_scale=1/sqrt(128) and no V multiply. Do NOT assert HF-style
  attention.k_scale/v_scale keys (llama drafter graph never reads them). Shaders take scale/swa/mask via push
  constants/config not magic literals.
- **P1-5 env gates:** (a) q8 tbatch dispatch in draft path controlled by existing `IRIS_NO_Q8_TBATCH` fallback to
  WMMA/tiled, parity gate compares draft logits bit/tolerance; (b) `IRIS_DFLASH=1 IRIS_NO_DFLASH_BLOCK=1` skips
  block scheduling, keeps inject/taps, target gates bit_equal; (c) missing draft container with IRIS_DFLASH=1
  throws (hard error, already in DraftModel::load).
- **P1-6 fixed context provenance:** oracle short prompt = tokens [2,100,200,300,400] (pos0=5, T=8 block);
  oracle medium prompt = fixed 70-token deterministic list from tokenizer encode of a stored prompt file
  `logs/dflash_ctx70_tokens.txt` (pos0=70); long ctxlen1030 exercised by draft_attn_d128 synthetic selftest
  (window clamp; selftest KV stride parameterized independent of MAX_SEQ default1024; GPU runs at pos0>=1024 need
  --max-seq>=1031) and full block oracle at pos0=1030 deferred to D3 text/driver harness if multi-chunk prefill
  needed. Per-layer draft_kv k/v dumps for all5 layers added to harness for the P0-2 SHA256 no-write gate.
  Tokens files/commands recorded in PERF_PROFILE.
- **P2-7 Q4 target draft gate scope:** Python oracle pinned to Q8 target weights/lm_head; Q4 target draft block
  checked for smoke/determinism/top1 reported (no oracle dequant requirement in D2).
- **P2-8 attn selftest metric:** post-attention output [T,NH,D] vs CPU f32 reference (f32 accumulation, stable
  softmax using same mask/scale), max abs diff <=2e-4.
- **P2-9 bookkeeping:** sync PROGRESS.md with Rev14.1-14.8 when D2 lands.
- **P2-10** no-write equivalence argument recorded above for D3 rollback.


---

## Revision 14.9 — D2 draft noise-block forward implemented & validated; oracle tolerance revision recorded

### Implemented (behind IRIS_DFLASH=1; default untouched)
- `src/shaders/silu_mul_quant_q8.comp`: fused silu(gate)*up + Q8 block quant (3 bindings, subgroup32);
  startup selftest bit-exact mismatch_words=0 maxdq=0 PASS.
- `src/shaders/draft_attn_d128.comp`: T<=8 queries, 32Q/8KV/head128 GQA4:1, non-causal, context f16 draft KV
  window qpos-keypos<1024 + all noise block keys; online softmax f32; scale1/sqrt128; startup selftests
  T5 ctx5 maxerr7.45e-8, T5 ctx70 2.98e-8, T2 ctx1030 8.75e-9 (tol2e-4) PASS.
- `Model::draft_block_forward` + `q8_gemm_draft` (uses p_matmul_q8_tbatch T<=8 else WMMA/tiled; IRIS_NO_Q8_TBATCH
  fallback) + load-time draft asserts (embedding_scale bits, causal0, swa1024, mask4, rope1e6, rms1e-6,
  dflash.attention.scale/value_scale absent-or-0, no softcap). Shared target embed gather *50.59644; 5 draft
  layers norms/QKV/attn/oproj/SiLU FFN/down + residual; final output_norm; shared target lm_head raw (no softcap)
  via lm_head_rows_from; env IRIS_DFLASH_BLOCK_TEST=<id,pos0>, kill switch IRIS_NO_DFLASH_BLOCK; layer dumps.
- Gates: target logits off-vs-on bit_equal True; draft KV no-write SHA256 all 5 layers K/V before==after PASS;
  block logits/output determinism 3 runs bit-identical; no-write contract documented.

### Full-draft oracle results (Python engine-exact Q8 block-fma oracle; IRIS weights; mask/RoPE/SiLU/f16 KV)
- lm_head-only oracle applied to engine draft_out matches engine logits max1.9e-5 mean2e-6 (no lm_head bug).
- pos0=5 prompt tokens[2,100,200,300,400] id_last=4: max|Δlogit|=**0.2269** mean0.0456 rowmax
  [0.210,0.147,0.152,0.154,0.210,0.149,0.212,0.227]; argmax match **8/8**; top10 set overlap per row
  [10,10,10,10,10,10,9,10]; worst row top2 gap recorded; max|logit|42.6.
- pos0=70 fixed ctx70 tokens file logs/dflash_ctx70_tokens.txt (frozen tok-encoded text): max|Δlogit|=**0.2454**
  mean0.0374 rowmax [0.151,0.192,0.188,0.245,0.194,0.217,0.176,0.189]; argmax match **8/8**; top10 overlap
  [9,10,10,9,10,10,10,10]; lm_head-only max1.9e-5.
- Stage isolation layer0 (pos0=5): draft_q rmsrel6.4e-5, attn2.6e-4, oproj8e-4, gate3.0e-3, up3.7e-3; layer0 x
  2.33e-3; layer4 x5.5e-3; draft_out max0.098 mean0.013; drift from precision-order/quant-threshold crossings
  amplified across layers; two independent oracle formulations agree (0.2126 dequant-double vs0.2269 block-fma),
  no shader bug. Draft no-softcap semantics confirmed (dflash.cpp default softcap0; rope theta1e6).

### Proposed recorded gate pin (requesting critic approval)
- D2 oracle acceptance: max|Δlogit| <= **0.25** AND argmax match 100% on rows1..7 (both prompts currently 8/8)
  AND top-10 set overlap >=9/10 per row AND 3-run determinism bit-identical (all measured PASS; pos0=70 0.2454 is
  98% of bound). Near-boundary policy: any future rerun or natural-prompt measured Δ>0.23 or any argmax mismatch
  => investigate/no silent re-pin; D3 hook records natural-prompt Δ alongside tau/acceptance histogram; D3
  exactness gates (verify-vs-decode, greedy identity>=99%) unchanged.


### Revision 14.9 supplement (critic post-AGREE bookkeeping + measured gaps)
- Near-boundary rule clarified: identical-code/weights/input rerun landing <=0.25 with unchanged argmax/top10
  is within the pinned gate (no investigate cycle); "investigate" means code/weights/oracle diff or any
  argmax mismatch rows1..7, top10 overlap dropping below9/10, or upward re-pin (>0.25), requiring critic approval.
  Row0 is reported; a row0-only argmax mismatch triggers investigation but not gate failure (gate rows1..7; both
  configs currently 8/8 match). Determinism clause now covers **both** configs: pos0=5 and pos0=70 3-run SHA256
  bit-identical for draft_logits.bin and draft_out.bin (PASS).
- Oracle script fixed (`diff_all` shadowing bug); reproducible top-2 gaps recorded:
  - pos0=5 worst row7 Δ=0.2269, top2 gap=0.2223 (< Δ; **near-boundary risk noted**, observed argmax still matched,
    D3 natural-prompt/tau gate must monitor);
  - pos0=70 worst row3 Δ=0.2454, top2 gap=1.0377 (> Δ).
- PROGRESS.md synced with Rev14 status (D0/D0b/D0c/D1/D2/Phase Q).


---

## Revision 14.10 — D3a speculative verify/rollback/acceptance plan (critic approval requested)

### Exact cycle semantics (derived from llama server handle_last_sampled_token + speculative driver)
State: target KV valid positions 0..cur_pos-1; draft KV context injected for those positions; `id_last`
(already emitted, not yet forwarded) at position cur_pos. Initial after prompt prefill P tokens:
target KV 0..P-1, draft KV injected prompt features 0..P-1, `cur_pos=P`, id_last = greedy argmax of logits
at prompt row P-1 (emitted once outside loop as first generated token).
Cycle:
1. Draft noise block pos0=cur_pos (D2): ids [id_last, mask4 x7], positions cur_pos..cur_pos+7; sample drafts
   d0..d_{n_max-1} from draft logits rows1..n_max (superseded by part2 P0/P1-3: always T=8 block; collect early-stop
   prefix m rows1..m; top_k10 is D3 gate metric only; greedy sampling=argmax+p p_min) (greedy argmax; top_k10/top1 + p_min checkout; default p_min=0).
2. Target verify forward on tokens [id_last, d0..d_{n_max-1}] T=n_max+1 at pos0=cur_pos (no auto inject)
   (superseded by P1-3/part2 P0: tokens [id_last,d0..d_{m-1}], T=m+1):
   writes target KV positions cur_pos..cur_pos+n_max; logits rows0..n_max (target row i predicts token at
   pos cur_pos+i+1); captures target features rows0..n_max at those positions.
3. Greedy acceptance (superseded nmax→m per part2 P0): for i=0..m-1: pred_i=argmax(logits row i); if pred_i==d_i accept d_i else reject,
   bonus=pred_i, accepted drafts i; if all m accepted bonus=argmax(logits row m).
   Emitted this cycle: accepted drafts d0..d_{i-1} then bonus (id_last already emitted). accepted.size=i+1.
4. Commit/rollback (m substitution): valid target KV now positions 0..cur_pos+i (id_last at cur_pos + i accepted drafts at
   cur_pos+1..cur_pos+i); rejected draft positions cur_pos+i+1..cur_pos+m are beyond next valid end and
   will be overwritten by next verify buffer at cur_pos+i+1 before next attention (target attention uses
   seq=pos0+T so never reads beyond current batch); explicit logical rollback = pos advance + overwrite
   contract; compare valid-prefix bytes (0..new_end) bitwise vs no-draft baseline. Draft KV: inject target
   features rows0..i (Tacc=i+1) at pos cur_pos (only accepted id_last+drafts) via modified forward(include
   flag) + draft_inject_features; rejected rows not injected; stale draft positions >=new pos never read
   (context keys p<pos0_new). Next cycle pos0_new=cur_pos+i+1, id_last=bonus.
5. First token/bookkeeping and EOS: emit initially sampled id_last; stop if EOS/ignore flags; n_predict bound;
   draft sample rows beyond remaining budget truncated.
### Implementation scope (D3a greedy)
- Add `Model::forward(..., bool allow_draft_inject=true)` (or explicit verify flag) so verify forward can
  suppress auto draft inject; after acceptance call draft_inject_features(cmd, i+1, cur_pos) on captured feature
  buffer. Add greedy spec loop in `main.cpp` tokens `--gen` mode behind env `IRIS_DFLASH_SPEC=1` (greedy baseline
  path unchanged when env off) plus CLI/env `IRIS_DFLASH_SPEC_NMAX` default4, `IRIS_DFLASH_PMIN` default0.0;
  record acceptance/tau histogram + per-cycle timings + generated ids. Target verify uses lm_head_rows(T rows);
  draft sampling argmax with softmax p check for p_min.
- Python acceptance-protocol reference (greedy+top_k10/p_min) validated against iris loop outputs for synthetic
  draft/target logits cases incl reject all/accept all/p_min cutoff. Forced-rejection tests: block-test forced
  divergent drafts; compare target valid KV prefix + draft valid KV prefix bytes vs no-draft reference bitwise;
  target/draft logits after next cycle exact. Draft KV full buffer SHA256 no-write during draft block continues.
### Gates (D3a exit)
- Default/no-env: all previous gates bit_equal; selftests PASS.
- Greedy equivalence vs no-spec target generation on fixed prompt set (>=5 prompts ×128 tokens): sequence identity
  >=99%; every divergence logged with top-2 logprob gap (threshold recorded after first run; agree <=0.05
  analogous llama DFlash); no unexplained divergence. Verify-vs-decode logits delta check max|Δ|<=1e-3 at
  >=100 positions/multi prompts.
- Forced rejection: all-reject/partial/all-accept cases; valid KV prefix and next-cycle logits bitwise/tolerance;
  rollback contract test PASS.
- Draft p_min/top-k10 sampling equality vs Python reference; determinism3.
- Timing: report cycle ms split (draft block vs verify forward vs lm_head/download/sampling), acceptance tau;
  record where time goes (expected verify ~100ms currently + draft block ~?); D3b integrates text-mode sampled
  generation + benchmark vs llama DFlash n=4; no perf acceptance required in D3a beyond measured report.
- Safeguards: no format changes; kill switch IRIS_NO_DFLASH_SPEC; IRIS_NO_Q8_TBATCH fallback parity tested;
  docs PROGRESS/PERF_PLAN/PERF_PROFILE synced.


### Revision 14.10 amendments (after critic CHANGES_REQUIRED)
- **P0-1 pre-gate measurement before spec gates:** run probe T=5 chunked forward vs 5 separate T=1 forwards at
  identical positions/weights/env on BOTH q8 and q4 iris models: record target KV delta and logits delta
  (max/mean/KL). Freeze verify-vs-decode logit threshold from measured values (recorded-then-frozen) and use
  measured tolerance for KV-prefix comparisons unless bit-equality is observed. State model file+env for every
  gate. (T=1 vs T>=2 use different kernels: Q8 scalar vs WMMA, Q4 decode vs wmma16, decode-attn vs FA2.)
- **P0-2 EOS/budget/MAX_SEQ:** cycle emits [accepted drafts..., bonus] in order; truncate at first EOS (unless
  ignore_eos) and remaining n_predict budget; if EOS inside cycle stop (do not emit later tokens). Update main
  MAX_SEQ headroom check for spec to P + n_predict + max(nmax,7) + 1 (covers always-full T=8 draft KV write at
  cur_pos..cur_pos+7 and verify write cur_pos..cur_pos+m; max position written = P+n_predict-1+7, array needs +1).
- **P1-3 p_min pinned:** draft-side early stop only: row top1 id = argmax; p = top1 probability = exp(logit_max) /
  sum_v exp(logit_v) over raw draft logits (softcap0, temp1); stop adding drafts if p < p_min; m = collected drafts;
  target verify T=m+1 (variable T supported by stale-read invariant); p_min default0.0; target-side rejection
  sampling out of D3a scope. Python reference + synthetic tests cover variable T and cutoff.
- **P1-4 (superseded by P1-C/part2 P0):** no T=5 draft block; D2 full T=8 oracle at pos0=5/70 (rows1..min(nmax,7),
  maxΔ<=0.25/argmax100%/top10>=9/10 from P1-C) is the draft-block gate; verify-path T=2/5/8 concerns are covered by
  the P1-B probe and P1-A frozen threshold.
- **P1-5 fail-fast/kill precedence:** if IRIS_DFLASH_SPEC=1 and model.draft==nullptr (IRIS_DFLASH not set) => hard
  error before loop; kill switch precedence IRIS_NO_DFLASH_SPEC overrides => plain greedy path; if spec enabled while
  IRIS_NO_DFLASH_BLOCK set => hard error (cannot draft with block disabled); document env combinations.
- **P1-6 draft KV reference:** inject-only reference path = IRIS_DFLASH=1 IRIS_NO_DFLASH_BLOCK=1 (injects fire,
  block disabled); compare draft KV only over ctx positions [0,pos0_new) excluding in-block; assert inject length
  == Tacc (add stats/assert; wrong length masked by pos0 bound otherwise).
- **P2-7 interleaved rollback test:** >=3 cycles in one sequence including reject@0, reject@nmax-1 and all-accept;
  per-cycle next-cycle logit + KV-prefix checks. 5-prompt greedy gate runs in ONE process via a prompt-list env/test
  harness (resets cur_pos, target KV, draft KV, injected chain between prompts).
- **P2-8 divergence log:** top-2 gap from baseline logits captured via IRIS_DUMP_DECODE_LOGITS (no-spec); threshold
  frozen after first run.
- **P2-9** T>1 per-layer cmd.flush throttles verify; report in D3a, scope flush only to large T in D3b.
- **P2-10** record accepted-length histogram + acceptance rate explicitly with tau.
- **P2-11 (superseded by part2 P0)** exact call is `draft_block_forward(id_last, 8, cur_pos)` with ids [id_last, mask4 ×7];
  sample rows1..m where m=min(nmax, collected); nmax=7 separate test retains full 8-block sampling rows1..7.


### Revision 14.10 amendments part 2 (after critic CHANGES_REQUIRED round2)
- **P0 full block pinned:** spec loop ALWAYS computes full draft block T=block_size=8:
  `draft_block_forward(id_last, 8, cur_pos)` ids [id_last, mask4 x7]; collect drafts in row order with early-stop
  prefix rule (P1-3 authoritative): m = number of rows from row1 onward taken before first p<p_min, clamped to
  nmax; m is defined once here; verify tokens [id_last, d0..d_{m-1}], verify T=m+1; computation remains full T=8 block. Matches llama always-full-block and reuses D2
  validated T=8 (pos0=5/70) oracle/top10 measurements; no T=5 block shape and no alternate wording.
- **P1-A threshold precedence:** pre-gate probe frozen measured verify-vs-decode threshold explicitly supersedes
  the older hardcoded "max|Δ|<=1e-3" lines for D3a gates; any upward freeze above 1e-3 requires critic approval per
  Rev14.9 near-boundary re-pin rule. KV prefix comparison uses measured KV tolerance unless probe shows bit-equal.
- **P1-B probe scope:** run probe at T=2, T=5 AND T=8 (dispatch boundaries; variable T range2..8) on exact models
  `models/iris/nemotron-q8.iris` and `models/iris/nemotron-q4.iris` with exact verify forward path (incl current
  FA2/decode-attn dispatch); re-run probe if verify attention path changes later. (q4bal/q4emb/q4allemb optional
  extra record only.)
- **P1-C T=8 oracle gate pinned:** full T=8 block oracle gate rows1..min(nmax=4,7): max|Δlogit| <=0.25, argmax
  100% rows1..nmax (and rows0..7 reported), top10 set overlap >=9/10 per row, same near-boundary investigate/re-pin
  policy. This intentionally narrows Rev14.9 rows1..7 gate to consumed rows1..nmax; row7 near-boundary delta remains
  reported as monitor only, not gate. Existing D2 measurements satisfy: pos0=5 rows1..7 argmax8/8, maxΔ0.227, top10>=9; pos0=70 maxΔ0.245.
- **P2-a kill ordering:** evaluate IRIS_NO_DFLASH_SPEC FIRST: if set => plain greedy even if IRIS_DFLASH absent
  (no error). Only if spec enabled check model.draft != nullptr (hard error if missing), then IRIS_NO_DFLASH_BLOCK
  conflict => hard error.
- **P2-b models named exactly**: gates use models/iris/nemotron-q8.iris and models/iris/nemotron-q4.iris.
- **P2-c EOS budget:** emitted EOS counts toward n_predict cap; unless ignore_eos, after emitting EOS stop/truncate; remaining cycles
  not run; cap final emitted list to n_predict tokens.
- **P2-d in-process reset harness:** prompt-list reset also resets EOS/n_predict bookkeeping, id_last, cur_pos,
  target KV logical length, draft KV injected context chain; no-spec baseline runs same binary/env except spec flags.


---

## Revision 14.11 — D3a core greedy speculative loop implemented; pre-gate measured; partial gates PASS

### Implemented (behind IRIS_DFLASH=1 + IRIS_DFLASH_SPEC=1; default unchanged)
- `Model::forward(..., bool auto_inject_draft=true)` verify path suppresses auto draft inject; acceptance calls
  `draft_inject_features(Tacc,cur_pos)` on captured features rows0..Tacc-1.
- Greedy spec loop in main.cpp tokens `--gen` mode: fail-fast ordering (NO_DFLASH_SPEC first => plain greedy; then
  draft null error; then NO_DFLASH_BLOCK conflict error), env NMAX default4, PMIN default0.0, always full T=8 draft
  block sampled rows1..m early-stop on p_min, target verify [id_last,d0..d_{m-1}] T=m+1 auto_inject false, greedy
  prefix accept + bonus row i/m, emit accepted+bonus, EOS/budget truncation (ignore_eos respected), MAX_SEQ headroom
  P+n_predict+max(nmax,7)+1, draft inject only Tacc=i+1 rows, pos0 update cur_pos+i+1, id_last=bonus; forced-rounds
  env `IRIS_SPEC_FORCE_ROUNDS="a,b;c;..."` for rollback tests; SPEC_STATS cycles/drafted/accepted/tau/ms/hist.
- Debug hooks: Model::reset_kv_state (zero target+draft KV), debug_dump_target_kv, debug_dump_draft_kv;
  IRIS_D3_DUMP_KV dir dumps final KV; IRIS_D3_PREGATE_DIR probe mode T=2/5/8 batch vs T×1 sequential logits+KV.
### Core results
- Greedy sequence identity exact (True) on:
  - degenerate tokens [2,100,200,300,400] gen8 Q8 (spec5 cycles tau1.6, identical);
  - raw text prompt Q4/Q8 gen16 (identical; tau1.25 both);
  - chat-templated prompt Q4 gen24: **identity True, tau3.571**, hist[0]=0,[1]=2,[2]=2,[4]=3;
    stats cycles7 drafted28 accepted18 draft_ms485.3 verify_ms698.0 total_ms1430.9 vs baseline1.27s (spec16.8
    vs18.9 t/s: D3a performance report; draft block ~69ms/cycle + verify ~100ms/cycle currently dominates).
- Pre-gate probe (tokens2,100,200,300,400,500,600,700; model q8/q4):
  | model | T | logits maxdiff | mean | meanKL(seq||batch) | top1 | KV maxdiff | KV mean | KV bitdiff |
  | q8 |2|1.317|0.267|0.00818|100%|0.0359|0.00137|85.0%|
  | q8 |5|1.523|0.215|0.00619|100%|0.1523|0.00515|90.2%|
  | q8 |8|1.523|0.208|0.00567|100%|0.1523|0.00640|91.8%|
  | q4 |2|1.242|0.074|0.000569|100%|0.0405|0.00121|46.0%|
  | q4 |5|2.788|0.291|0.02236|100%|0.2402|0.00817|75.3%|
  | q4 |8|2.788|0.326|0.02266|100%|0.3057|0.01110|82.8%|
  Confirms old 1e-3 verify-vs-decode gate is impossible (different kernels T1 vs T>=2: decode/FA2, scalar/WMMA).
  **Proposed frozen thresholds (WITHDRAWN/superseded by Rev14.11 amendments decode-exact verify fix; do not approve):** per-model verify-vs-decode logits: Q8 max|Δ|<=2.0 and
  meanKL<=0.012; Q4 max|Δ|<=3.5 and meanKL<=0.030; KV prefix comparison uses measured tolerance max<=0.4 Q4 /
  <=0.25 Q8 (mean<=0.015/0.010) unless same-kernel path bit-equal; top1 100% probe. Upward re-pin requires critic.
### Remaining D3a gates (not yet complete; next automated batch)
- Single-process 5-prompt×128 greedy equivalence + every divergence top2 gap (baseline IRIS_DUMP_DECODE_LOGITS);
  need in-process prompt-list/reset harness using reset_kv_state (not implemented yet).
- Forced rollback multi-cycle tests (reject@0, reject@nmax-1, all-accept one sequence) using IRIS_SPEC_FORCE_ROUNDS
  + IRIS_D3_DUMP_KV vs no-draft reference; draft KV inject-only reference configured window; inject length assert.
- p_min/top-k10 Python acceptance reference + variable T tests; determinism3 spec; no-spec baseline same env except
  spec flags; T=5/8 draft oracle already exists T=8 full block rows1..7 (D2).
- D3b: text-mode sampled path integration + optimize draft block (69ms/cycle) / verify lmhead/download/flush
  throttle, benchmark vs llama DFlash n=4 (34-52 t/s).


### Revision 14.11 supplement — forced multi-cycle rollback test + next gates
- Forced rounds test on Q4 chat prompt gen16 (`IRIS_SPEC_FORCE_ROUNDS` = all-accept g1..g4; reject@0 wrong;
  reject@3 g7,g8,g9,wrong; then normal round):
  - **sequence identity True** 16/16 vs baseline; SPEC_STATS cycles4 drafted13 accepted11 tau3.750
    hist [1,0,0,1,2,...] total16.8? (0.639s=25.0t/s due high acceptance + slower cycles); proves acceptance/bonus/
    pos/commit/id_last logic across forced all-accept/reject@0/reject@nmax-1 + next-cycle normal drafts.
  - Target KV valid prefix vs no-draft baseline: max0.219 mean0.0039 bitdiff38.4% (within pre-gate Q4 T5
    max0.240/mean0.008; 36 missing files are shared-KV layers with no own buffer) -> PASS tolerance.
  - Draft KV vs inject-only sequential baseline: max5.75 mean0.126 bitdiff40% **not directly comparable**:
    sequential inject uses T=1 scalar q8 / prompt WMMA chunking while spec inject uses Tacc<=8 q8_tbatch, and
    features captured at verify T>1 differ from sequential (pregate). Need chunk-matched inject-only reference
    (same Tacc chunks / kernel path) or tolerance plus inject-length assert; pending next batch.
- Remaining D3a exit gates: chunk-matched draft KV rollback reference + inject length assert; single-process
  5-prompt×128 greedy equivalence + top2 gap logging; p_min/Python acceptance ref; determinism3 spec; thresholds
  WITHDRAWN/do-not-approve old pre-gate numbers (Q8 maxΔ<=2.0/meanKL<=0.012; Q4 maxΔ<=3.5/meanKL<=0.030; KV prefix
  tolerances max0.25/0.4 mean0.010/0.015) superseded by Rev14.11 part2 decode-exact verify; freeze new from post-fix probe.


### Revision 14.11 amendments — decode-exact verify attention design (critic round, superseding inline threshold proposals)
- **P0-1 per-t partition pinned:** verify loop must recompute kvlo/kend/klen/splits inside t-loop for each
  qpos=pos0+t exactly like sequential decode (sliding lo=qpos+1-sliding; end=pos0+t+1). New T=2/5/8 test
  includes direct **bit-exact b_attn row compare** batch-verify decode-attn vs sequential decode-attn at same
  positions in addition to end-to-end logit tolerance.
- **P0-2 no silent FA2 fallback (reworded by part2 P1-2):** verify_decode_attn branch requires exact capability
  predicate + refs unset; if missing by default => hard error, never *silently* fallback to FA2; explicit
  IRIS_NO_VERIFY_DECODE_ATTN=1 opt-out falls back to FA2 verify-only; IRIS_REF_ATTN/REF_DECODE_ATTN route to
  reference attention and invalidate thresholds. IRIS_REF_DECODE_ATTN=1 disables
  decode-exact verify path; thresholds/gates invalid in that config and documented.
- **P1-1 buffer-level drift breakdown:** T=2/5/8 tests compare batch vs T×1 sequential intermediate rows
  b_q/b_k/b_v/b_x/b_ple_proj (and b_attn bit-exact) to localize residual drift; inspection list includes
  Q8 WMMA-vs-scalar matmul and f32 tiled-vs-scalar, not just PLE/elementwise.
- **P1-2 timing gate:** report attention ms/cycle split (decode_attn+combine dispatch overhead; per verify ~T*42*2
  extra dispatches vs FA2); D3b packed variant grid splits*NKV*T + combine NH*T and/or long-ctx FA2 fallback to
  evaluate. D3a report-only correctness.
- **P2-1 thresholds withdrawn:** Rev14.11 proposed frozen thresholds (Q8 maxΔ<=2.0/KL<=0.012, Q4 maxΔ<=3.5/
  KL<=0.030) are superseded/withdrawn; new thresholds frozen from post-fix probe on exact models, any upward
  re-pin requires critic approval.
- **P2-2 PC ABI:** PC_DecAttn adds q_t (9xu32+float), PC_DecCombine adds out_t; update every call site
  (selftest_decode_attn, T1 dec_fast, new verify loop); verify CMake .glsl include-dep rebuild of
  decode_attn_d256/d512 before trusting results.
- **P2-3 tests:** sliding boundary crossing mid-batch (t0/t1 different kvlo/splits), pos0+T MAX_SEQ headroom edge,
  m=0 T=1 verify decode path auto_inject=false, splits-clamp splits>klen.
- **P2-4 kill switch:** IRIS_NO_VERIFY_DECODE_ATTN disables decode-exact verify (uses FA2) for A/B evidence D3b.


### Revision 14.11 amendments part2 (critic round2)
- **P1-1 bit-exact scope pinned:** `b_attn` bit-exact compare is **kernel-isolated A/B with identical input bytes**:
  same b_q rows (copied into layout) AND byte-identical f16 KV-cache region [lo_t,end_t) populated once via
  store_kv_f16 and shared by both dispatch sequences, with identical per-t kvlo/kend/splits; compare decode-attn
  +combine outputs b_attn rows bit-exact (K/V consumed only from f16 cache bindings, not f32 b_k/b_v buffers). End-to-end forward
  b_attn/b_q/b_k/b_v compare uses measured tolerance from post-fix probe (upstream WMMA/q8 differences allowed);
  recorded separately. No claim full-forward b_attn bit-exact.
- **P1-2 exact predicate + switch semantics:** the target-verify decode-exact branch (scoped ONLY to target-model
  spec verify step, NOT prefill or draft-block forward) reuses the exact existing dec_fast predicate capability
  terms verbatim (model.cpp:1029): `T==1 && !ref_attn && !ref_dec_attn && dec_attn_ok && cfg.n_kv > 0 &&
  (NH%NKV)==0 && (NH/NKV)==4 && (D==256 || D==512) && (full==(D==512)) && combine pipeline && D-specific
  pipeline`, with T==1 replaced by T>=2. Switch precedence: IRIS_REF_ATTN=1 or IRIS_REF_DECODE_ATTN=1 routes
  target verify to existing reference attention path (not hard error) and invalidates frozen thresholds;
  IRIS_NO_VERIFY_DECODE_ATTN=1 (with refs unset) falls back to FA2 for verify only, T=1 dec_fast unchanged;
  default decode-exact requested with capability false => hard error (no silent fallback). Thresholds frozen valid
  ONLY in decode-exact config (refs unset, NO_VERIFY unset); other configs report separately/invalid.
- **P1-3 probe path assertion:** post-fix probe logs/asserts decode-exact verify path actually taken for T>=2
  (env kill/ref unset, predicate true); abort with error if not, so thresholds cannot freeze from FA2 config.
  T=1 verify (m=0 after p_min) is exempt from verify_decode_attn branch and uses unchanged T=1 dec_fast decode
  path; probe assertion applies T>=2 cases only; T=1 verify logits must match sequential decode bitwise/tolerance.
  Part1 P2-4 kill switch semantics cross-referenced: NO_VERIFY affects verify path only, T=1 dec_fast unchanged.
- **P2-1 PC ABI exact:** PC_DecAttn currently 6xu32+float; add ONE field `uint q_t` => 7xu32+float =32B natural
  alignment (no extra fields; shader still derives lo/end from pos0/seq_kv/sliding). Q row index becomes
  `(q_t*NH+h)*D4+lane*SUB4`. PC_DecCombine add ONE `uint out_t` => 4xu32; output row
  `(out_t*NH+h)*d4`. For each t dispatch partial buffers b_dec_o/b_dec_ml are reused (full barrier orders dec→
  combine per t); no partial row offsets.
- **P2-2 end clamp:** per-t `end=min(pos0+t+1, seq_kv)`, `lo=qpos+1-sliding if qpos+1>sliding else0`.
- **P2-3 dispatch arithmetic:** verify adds T*42 decode + T*42 combine dispatches vs FA2 42 → delta 42*(2T-1)
  extra dispatches per verify forward.
- **P2-4 CMake:** existing `DEPENDS "${SRC}" ${SHADER_INCLUDES}` covers decode_attn_d256/d512 rebuild; verify
  existing dep works (no new build wiring).


---

## Revision 14.12 — D3a greedy speculative loop COMPLETE (exactness gates PASS) + D3b plan request

### Decode-exact verify attention (critic-approved design implemented)
- decode_attn_common.glsl PC adds q_t (7xu32+float 32B), Q row `(q_t*NH+h)*D4`; decode_attn_combine PC
  adds out_t (4xu32), output row `(out_t*NH+h)*d4`. Single-token calls/selftests pass0.
- Model::forward(..., verify_decode_attn): target-verify branch reuses exact dec_cap predicate, recomputes per-t
  kvlo/kend=min(pos0+t+1,seq)/klen/splits inside t-loop, dispatches decode_attn+combine per t with q_t/out_t;
  hard error if decode-exact requested without capability; IRIS_REF_ATTN/REF_DECODE_ATTN route reference path &
  invalidate thresholds; IRIS_NO_VERIFY_DECODE_ATTN falls back FA2 verify-only.
- Verify-mode scalar routing restores bit-exact sequential math: mm_q8 Q8 branch uses p_matmul_q8 scalar grid
  (out,tin), mm_f32 uses scalar p_matmul_f32 for verify, lm_head_rows_from verify_scalar Q8 using scalar;
  Q4 matmuls remain bit-exact wmma16. Draft inject uses per-accepted-row scalar path via feat_row0 copy into
  dedicated b_draft_fcin scratch (fixed GPU OOB bug: copy T*fcin into b_tmp oversized at T=129 → hard recovery;
  b_draft_fcin allocated MAX_T*fcin*4=26MB).
### Gates (all PASS)
- Pre-gate probe T=2/5/8 **bit-exact**: Q8 and Q4 logits maxdiff0 mean0 KL0, KV maxdiff0 bitdiff0/0% all.
- Single-process multi-prompt harness IRIS_D3_MULTI_FILE: 5 prompts×128 tokens all ident=1 match128/128
  firstdiff=-1; MULTI_SUMMARY prompts=5 all_ident=1 token_identity=100.0000%.
- Forced multi-cycle rollback (all-accept→reject@0→reject@3→normal) Q4 chat gen16: sequence identity True;
  target KV vs baseline max0 bitdiff0%; draft KV vs inject-only reference max0 bitdiff0% (exact, 36/74 missing
  shared-layer files expected); SPEC_STATS cycles4 drafted13 accepted11 tau3.750.
- p_min: IRIS_DFLASH_PMIN=0.5 and 0.99 identity True vs baseline; pmin0.5 cycles4 drafted16 tau3.75; pmin0.99
  cycles8 drafted8 (m=1 max due p<0.99) tau1.875; accept_ref.py synthetic greedy collection/accept variable T
  cases PASS (all accept/reject0/reject last/m0/pmin stop prefix).
- Determinism3 spec runs (chat gen16): tokens equal + 58 KV dump files bit-identical.
- Earlier greedy equivalence prompts 5×128 single-process 100% exact.
- Performance report (D3a report-only): chat gen24 Q4 spec 16.8 t/s vs18.9 baseline tau3.571; 5×128 Q4 multi
  per-prompt spec t 6.28/9.70/11.93/6.58/5.83s vs base 5.87/5.90/5.88/6.05/5.91s; tau 3.28/2.08/1.71/3.79/4.10.
  Current cycle split: draft_ms total~2.1-4.2s across cycles (~56-70ms/cycle), verify_ms total~3.4-7.4s (~63-100ms/cycle). D3b must optimize draft block (why ~60ms: lm_head q4 wmma16 +
  q8_tbatch draft linears + attention) and verify path packed decode-attn / scalar kernels.

### D3b plan (requesting critic approval)
1. **Text-mode sampled generation integration** (production path) — **SUPERSEDED by amendments: Option (a) greedy text-mode exact approved now; Option (b) lossless residual sampling deferred to design+critic batch; pmin disabled in sampled mode.**
2. **Performance optimization (exactness-preserving):**
   - Pack decode-exact verify attention into one dispatch per layer (grid splits*NKV*T, q_t=wg/(splits*NKV),
     per-t splits differing? grid dims uniform splits per t issue! splits vary by t with sliding/ctx; could use
     max splits per t and mask empty? Or packed per-t dynamic? Alternative keep loop but reduce barriers/flush;
     or use FA2 for target verify only if top1 equivalence gate maintained? No—exactness gate 100% requires
     decode math; optimize decode attention+combine packing: launch one grid with splits_max and each t computes
     own splits? partial buffer indexing t*... needs larger buffers; or batch combine all t in one dispatch grid
     NH*T (no per-t combine barrier) while dec dispatch per t; combine 42 fewer dispatches/barriers; quantize
     scalar Q8 matmuls: implement a batched scalar-order Q8 kernel (one WG per output row processing T tokens
     sequentially matching p_matmul_q8 per token order) to replace T separate matmul_q8 dispatches? p_matmul_q8
     grid out×T already dispatches all rows in one call! Q8 verify scalar is one dispatch grid(out,T) per
     matmul, fine; PLE f32 scalar one dispatch grid(out,T). Main verify overhead: T×42×2 attention dispatches
     42*(2T-1)=378 extra at T5 → pack combine/dec attention loops; draft block profile breakdown (lm_head vs
     draft layers vs attention).
   - Draft block optimize: profile draft layer matmuls q8_tbatch vs q8 WMMA; draft attention online shader;
     lm_head draft rows: fuse draft+verify head M=16 as research recommends; q4_wmma16 head currently grid386?
     Optimize.
   - Scope small hot loops, double-buffer/q8 tbatch tuning; **SUPERSEDED perf gate: spec >= our Q4 no-draft baseline
     t/s on 5×128 suite (median+per-prompt) and pinned chat gen24 row, same clean-window batch 3 runs; llama DFlash
     34-52 t/s report-only aspiration.**
3. Gates for D3b: **SUPERSEDED by amendments: token_identity ==100.0000% / ident=1 on all 5 prompts; full D3a
   gate suite rerun after every kernel landing; KV/rollback/determinism; perf gate vs remeasured clean-window
   baseline same batch; 3 runs; pinned chat gen24 prompt file; llama DFlash report-only; default gates bit_equal;**


### Revision 14.12 amendments (D3a sign-off + D3b approved scope corrections)
- **D3a signed off (critic AGREE)**; gate text: decode-exact verify-vs-decode gate reports N/A/hard-fail (harness must
  assert, not prose) if IRIS_REF_ATTN/REF_DECODE_ATTN/IRIS_NO_VERIFY_DECODE_ATTN set; placeholder performance
  numbers cleaned; PROGRESS.md head synced with Rev14 status.
- **D3b sampled semantics:** Option (a) approved now: greedy text-mode speculative integration, exact by
  construction; label llama temp0.6/top_p0.95/top_k50/seed1234 row "sampled baseline — output distribution differs
  from greedy; not token-comparable"; record greedy no-draft baseline for both engines; no sampled-vs-greedy t/s
  claims. Option (b) deferred to a separate design+critic batch; formula to derive there: greedy draft top1 x*,
  accept with probability p(x*), else sample residual (p - p(x*)δ)+ renormalized (lossless with only top1 draft);
  no token parity/bit-exact claims; gates self-determinism same seed, distributional top1-agreement/corpus stats
  vs sampled no-spec, rollback reuse, pinned transform order temp->top_k->top_p renormalize cited vs llama;
  repeat_penalty!=1.0 out of scope. IRIS_DFLASH_PMIN disabled in sampled mode.
- **D3b gates corrected:**
  - exactness: token_identity **==100.0000% / ident=1 on all 5 prompts×128**, same as D3a; any relaxation needs new
    critic approval with stated reason.
  - perf gate defined: spec >= our Q4 no-draft baseline t/s on 5×128 suite (median + per-prompt) and chat gen row,
    same clean-window protocol (athena services paused, 3 runs). Approaching llama DFlash n=4 34-52 t/s is
    aspiration/report-only (different runtime), not a gate.
  - rerun FULL D3a gate suite after EVERY kernel landing (pregate T2/5/8 bit-exact, single-process 5×128, forced
    rollback all-accept/reject0/reject3/normal, pmin0.5/0.99, determinism3); no landing with red gates.
  - packed verify-attn scratch must be checked vs VK_EXT_memory_budget; add startup allocation/budget log line.
  - OOB regression boundary test at T=129 and MAX_T draft/verify combinations for draft-inject copy path.
  - FA2 verify kill-switch only; perf harness asserts decode-exact active (no perf via fallback).

- **Perf comparator protocol pinned:** baseline no-draft and spec are remeasured in the SAME clean-window batch
  (athena units/embed paused, 3 runs) on 5×128 token prompt list (files from tokenized bench prompts stored as
  logs/d3_multi5_tokens.txt) and pinned chat prompt (text 'Write a Python function that merges overlapping
  intervals and explain it briefly.', chat template enable_thinking=false, gen24, tokens file
  logs/d3_chat_tokens.txt); median+per-prompt reported. Historical single-session baseline times not used as gate.
- **Multi-prompt harness assertion added:** IRIS_D3_MULTI_FILE now hard-fails if REF_ATTN/REF_DECODE_ATTN/
  NO_VERIFY_DECODE_ATTN set (matching pregate assertion).
- **Git record:** signed-off D3a source/docs committed in repo (local commit, reversible).
- Stale local scratchpad critic-view/PERF_PLAN_work copies deleted.


---

## Revision 14.13 — D3b perf landing 1: draft q8 WMMA + batched exact f32 kernel

- `Model::q8_gemm_draft` switched from slow q8_tbatch (36ms/cycle) to standard q8 WMMA padded T8 path
  (draft output/acceptance unchanged; tau same) — draft_ms/cycle dropped ~69→~48→~25ms with f32 tbatch.
- New `matmul_f32_tbatch.comp` (WG256 one output row, T<=8 shared per-token accumulators + parallel exact tree
  reduction matching scalar p_matmul_f32 bitwise) + pipeline + startup selftest T1/2/5/8 bit-exact PASS; verify
  mm_f32 uses tbatch path (T<=8); PLE f32 verify 6.6ms→~? total verify drop.
- Startup allocation/budget log line added; SPEC_VERIFY_PATH log + IRIS_D3_PERF_ASSERT gate added.
- Durable `scripts/d3_gate_oob.sh` (T=129 + MAX_T=512 draft inject) PASS.
- Full `scripts/d3_gate_all.sh` rerun after kernel landings: **D3A_GATES_ALL PASS** (pregate T2/5/8 bit-exact Q8/Q4,
  single-process 5×128 100% identity, forced rollback KV bit-exact, pmin refs, determinism3); OOB PASS.
- Clean-window 1-run benchmark (same idle window):
  - Pinned chat prompt gen24 Q4: baseline 19.4 t/s, spec **23.3 t/s** (identity exact, tau3.571,
    draft_ms176.1 verify_ms592.3 total1031.9ms, cycles7).
  - 5×128 prompts Q4 all identity True: new_code 5.43s vs base5.89; json_list 8.11 vs5.73 (tau2.082);
    story 13.44 vs5.75 (tau1.684, 76 cycles); edit_code4.88 vs6.07; notes_to_json4.35 vs5.78.
    Median spec5.43 vs baseline5.78 (faster), mean dragged by low-tau story/json because every failed verify
    cycle still pays full ~70-120ms verify forward for 1 bonus token. Target next: cut verify per-cycle cost
    (packed decode-attn/combine dispatches, q4 wmma16 kernel optimization, PLE/quant fusion) and/or adaptive
    nmax lowering on low-confidence drafts; text-mode greedy spec integration still pending.
- Pending D3b: clean-window 3-run median/per-prompt official perf table; text-mode greedy spec path; per-cycle
  verify reductions for low-tau prompts; startup budget log committed; git commit of kernel changes.


---

## Revision 14.14 — D3b perf landing 2: Q8 WMMA16 draft + clean-window perf table

- New `matmul_q8_wmma16.comp` (BM16xBN64 WG128, 4 N16 waves, Q8 block32 K-chunk4, bit-exact scale flush),
  pipeline/selftest T1/2/5/8/16/17 + IN128/2560/5120/10240/12800 + OUT37 tails all PASS mismatch0. Dispatch in
  q8_gemm_draft for tin2..16 IN%128 -> replaces BM128 WMMA padded path; draft block draft_ms/cycle ~52→~16-17ms.
- Full gate suite rerun after landing: **D3A_GATES_ALL PASS** (pregate bit-exact Q8/Q4 T2/5/8, single-process
  5x128 100%, rollback KV bit-exact, pmin, determinism3), OOB T=129/MAX_T512 PASS.
- Bench (clean idle single-run): chat gen24 Q4 baseline19.2 t/s, spec **25.1 t/s** (identity exact tau3.571,
  draft_ms119.9 verify_ms583.3 total956ms); story gen32 baseline20.0, spec14.7 (identity exact tau1.632,
  draft_ms304 verify_ms1601 total2179ms) — low-tau story still verify-dominated.
- Clean-window 3-run perf table (before q8_wmma16):
  chat median base19.20 spec17.52 FAIL; P128 medians base21.69 spec18.55 FAIL (new_code 0.855, json 0.555,
  story 0.450, edit 1.007 PASS, notes 1.078 PASS). After q8_wmma16 draft cost dropped ~35ms/cycle; re-run
  3-run table pending.
- Next D3b optimization targets: target-verify Q4 WMMA16 per-cycle cost (~84ms/cycle =64% story profile:
  small-matrix occupancy/barrier/activation traffic; ideas: no-barrier independent q/k/v & gate/up dispatches,
  optional BN32 WG64 for small OUT, packed decode-attn/combine, adaptive sequential exact verify for low tau;
  q8_wmma16 also usable for Q8 prefill T<=16). Text-mode greedy spec integration still pending.


---

## Revision 14.15 — D3b: no-barrier q/k/v + gate/up overlap, perf table rerun

- Cmd::dispatch gained optional sync=false; q8 verify path overlaps independent q/k/v projections
  (restructured before norms/RoPE; one barrier after group) and gate/up (gate no-barrier, up barrier before
  fused GELU). Bit-exact pregate PASS; full D3A_GATES_ALL PASS; OOB PASS.
- Effect: chat spec verify 583→558ms (~4%); story verify 1601→1511ms (~5%); chat 25.9 vs 19.6 t/s,
  story 15.4 vs 20.2 (still verify-bound low tau). Double-buffered WMMA16 experiment (2.7%) reverted/rejected.
- Clean-window 3-run perf script fixed (removed nested with_idle toggles); rerun still FAIL:
  chat median 18.46 vs 19.05 (run0 21.62 then throttled 18.05/18.46), P128 median 19.02 vs 21.73
  (new_code .814, json .567, story .441, edit .929, notes 1.139 PASS). Sustained-run thermal/power variance
  and target-verify Q4 WMMA16 (~30 GB/s, ~80ms/cycle) remain the blocking gap; prefetch opt-in showed only
  ~5% at T5 (84 vs 92ms D0c) and noisy spec runs. Next: adaptive exact sequential verify for low tau,
  target Q4 verify kernel major overhaul (occupancy/activation reuse/coalescing), text-mode greedy spec.


---

## Revision 14.16 — D3b: tiled Q4 affine-G128 weight layout (host repack, layout-aware kernels)

Design (critic-approved v21): Q4 nibble plane is stream-repacked at load into 64-output-row x 128-weight
(4 KB) tile-major layout when rows%64==0 && feat_coopmat && !IRIS_NO_Q4_WMMA && !IRIS_NO_Q4_TILED.
Metadata plane stays row-major and is never touched. Tiled offset helper shared by loader, fallback rewrite,
and selftests: group byte offset = (((row>>6)*ng + g)*64 + (row&63))*64. Lossless per-tensor permutation of
already-quantized blocks (no requantization); chunked 64 MB raw staging, writes directly to mapped buffer
(staging_max_mb=64 log). Startup logs `q4 layout q4_buffers=339 tiled=339 coherent=339 crc=<hex> tensors=339
bytes=2448261120 staging_max_mb=64`, `q4 tiled mode=default pf policy=auto`, and requires per-variant
`q4 tiled selftest PASS scalar / BM128 / wmma16-base / wmma16-pf / embed`.

Kernels updated with trailing push-constant `tiled`: matmul_q4 (scalar, uvec4 index), matmul_q4_wmma (BM128),
matmul_q4_wmma16 (base), matmul_q4_wmma16_pf, embed_q4 (word index, prefill+draft+selftest sites). Row-major
only tbatch/bn128 are never selected for tiled buffers (notice if env set). Tiled dispatch ladder:
T1 scalar tiled; T2..8 gate_up base, non-gate_up pf iff policy=auto (initial default auto) else base;
T9..16 base; T>16 BM128 tiled. lm_head cn=1 scalar tiled, cn2..16 pf/base (role other). Per-run stderr
counters `q4 counters run=... tiled_scalar/base/pf/bm128/embed + rowmajor_*` print at Model destruction;
selftests bypass counters. Symmetric guards throw on rowmajor-tier/wrong-layout selection.
Fallback: required tiled primitives scalar/BM128/embed; if missing/selftest fail or
IRIS_TILED_Q4_FORCE_FALLBACK=1, wait-idle, stream-rewrite tiled Q4 buffers row-major from still-open fd via
shared loader helper, reset counters, rerun all row-major selftests, clear flags (`q4 rewrite done`,
`q4 rewrite counters reset ok`, `q4 tiled buffers after=0`). Host buffers are HOST_COHERENT (log coherent=339);
one-shot submission ordering covers host writes. Canonical CRC uses hardware SSE4.2 CRC32C over logical
row-major group order (nibble+meta) to verify permutation losslessness.

Validation passed:
- q4 tiled selftests PASS scalar/BM128/wmma16-base/wmma16-pf/embed (T1/2/5/8/16/17/32/129/136, IN up to
  10240, OUT64/128/512 and OUT37 tail row-major fallback).
- pregate Q4 T2/5/8 bit-exact logit_maxdiff0 kv_bitdiff0 PASS.
- scripts/d3_gate_tiled_fallback.sh PASS: three arms default tiled vs forced fallback vs NO_Q4_TILED row-major:
  internal pregate T2/5/8 PASS; cross-arm logits maxdiff0 and KV bitdiff0 for all T; chat gen24 token ids
  identical across arms; T1 gen4 token ids identical; logs/counters verified per arm.
- Perf: chat gen24 Q4 baseline 18.4 t/s -> spec **28.0 t/s** (identity exact, tau3.571, draft120.7ms
  verify486.5ms total858ms; verify was ~558ms/cycle pre-tiling); story gen32 baseline20.2 -> spec17.1
  (verify1309.5ms/19 cycles vs pre-tiling1511ms; still low-tau verify-bound but ratio improved).
- Full gates PASS: D3A_GATES_ALL PASS (pregate T2/5/8, 5x128 100% identity, forced rollback, pmin, determinism3)
  and D3_OOB_REGRESSION PASS (T=129 + MAX_T=512 draft inject), logs/gate_all_tiled.log / gate_oob_tiled.log.

Env semantics: row-major keeps IRIS_USE_WMMA16_PREFETCH/BN128/TBATCH opt-ins; tiled pf auto selection ignores
PREFETCH env (notice when set); IRIS_NO_Q4_TILED/NO_Q4_WMMA keep loader row-major; new measurement vars
IRIS_TILED_Q4_FORCE_BASE (force tiled base all roles), IRIS_TILED_Q4_FORCE_PF (force pf non-gate_up T2..8),
IRIS_TILED_Q4_FORCE_FALLBACK (drive production rewrite path). T2/5/8 base-vs-pf paired microbench T9/12/16
tier gating and 8-pair clean-window perf table remain the next D3b gate before finalizing auto-pf default;
currently policy=auto.


---

## Revision 14.17 — D3b: pre-registered base-vs-pf / T9–16 tier gates; tiled default -> opt-in

Paired alternating 8-pair A/B microbench (GPU batched dispatch, median time ratios):
- Step A base-vs-pf T2/T5/T8 non-gate shapes (tiled): pf faster for every non-gate shape at all three T:
  T5 ratios gate .886, down .857, q .904, kv .903, o .931, lmhead .904, o_full .896, kv_full .919
  (all <=0.99); T2/T8 also all pf faster. Gate_up base-vs-pf microbench: pf faster at T2..16 for gate/up too,
  but pre-registered policy keeps gate_up base (new decision, no-barrier gate/up overlap landed 14.15).
  Auto-pf policy passes Step A; remains `policy=auto` for opt-in tiled mode.
- Step B T9–16 tier gate: tiled base vs rowmajor wmma16-base paired medians at T9/T12/T16 FAIL on gate
  (1.05/1.02/1.02), q_sl (1.06/1.10/1.07), kv_sl (1.13/1.12/1.09), lmhead (1.02/1.02/1.03), kv_full
  (1.07/1.02/1.06); down/o_sl/o_full win strongly (.55-.69). Pre-registered BM128-tiled fallback cell is much
  slower (gate 0.88-1.29 ms vs 0.29 rowmajor; lmhead 18 ms vs 5.4), so fail persists. Per no-waiver rule,
  **Step B default cannot land**: tiled Q4 layout is opt-in only behind `IRIS_USE_Q4_TILED=1`; loader default
  is row-major (spotted Q4 layout still 339 buffers, crc e5c2e053, same bytes).
- T1 scalar tiled vs rowmajor paired: tiled slower on gate/q/kv/lmhead by 1.03-1.065, faster down/o; also
  fails <=2% scalar gate, consistent with opt-in consequence.
- Validation after switching default: default(opt-in off) vs `IRIS_USE_Q4_TILED=1` vs forced fallback produce
  identical tokens (T5 prompt); default rowmajor counters (`rowmajor_scalar/base/embed`), tiled counters
  (`tiled_scalar/base/pf/embed`), fallback rewrite buffers=339 bytes=2304245760 wait-idle=ok and rowmajor
  counters; q4 layout crc identical across all arms (lossless permutation). Previous 3-arm equivalence gate
  PASS (T1/T2/5/8 + chat tokens), D3A_GATES_ALL PASS and OOB PASS with the same kernels/loader logic.
- Settings: loader tiling predicate now requires `IRIS_USE_Q4_TILED=1`; `IRIS_NO_Q4_WMMA`/`IRIS_NO_Q4_TILED`
  keep row-major; `IRIS_TILED_Q4_FORCE_FALLBACK` still drives production rewrite path; `IRIS_TILED_Q4_FORCE_BASE/PF`
  measurement toggles. Mode log `q4 tiled mode=opt-in pf policy=auto`.
- Next to promote tiled default: remove per-load branch overhead / T9–16 regression on small-OUT matrices
  (e.g. dedicated compile-time tiled wmma16/scalar kernels or per-tensor layout heuristic with paired 8-pair
  gate evidence), rerun Step B cells, then rerun 8-pair clean-window paired chat64/P128 perf gate.


---

## Revision 14.18 — D3b: text/chat-mode greedy DFlash speculative decoding

- Implemented text/chat-mode DFlash spec loop behind `IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1` for greedy
  sampling (`--temp 0 --repeat-penalty 1`); otherwise hard error naming required flags. Uses same nmax clamp
  (block_size-1, default4), optional IRIS_DFLASH_PMIN, prompt prefill logits argmax id_last, draft block
  forward + decode-exact verify (verify_decode_attn=true) + lm_head_rows_from verify_scalar, draft feature
  injection, sequence/KV dump support, TIMINGS and SPEC_STATS stderr output, full OUTPUT decode.
- New durable gate `scripts/d3_text_spec_gate.sh`: prompts "Write a short story about a robot." and
  "List three prime numbers.", n-predict16 ignore-eos, temp0 repeat-penalty1. Baseline text greedy vs text
  spec output exact (ignoring TIMINGS/LOAD timing lines): **TEXT_SPEC_GATE PASS**.
- Measured examples: prompt1 baseline 23.8 t/s vs spec 39.5 t/s (cycles3 drafted12 accepted12 tau5.0
  draft119.8 verify311.6 total440.6ms); prompt2 baseline24.2 vs spec21.8 (cycles5 accepted11 tau3.2
  draft195.2 verify556.8 total760.7ms) — varies by prompt acceptance as expected; exact token identity on both.
- Default remains row-major Q4 (tiled is opt-in IRIS_USE_Q4_TILED=1); text spec works in both modes.
- Validation: text gate PASS; main.cpp tokens-mode code path untouched; build clean.


---

## Revision 14.19 — D3b PREREG: hybrid per-tensor Q4 layout (Stage 1, layout-only)

Decision (critic-approved v3): tile only tensor roles where paired 8-pair evidence favors tiled layout.
Predicate composes with tiling base gates `rows%64==0 && feat_coopmat && IRIS_USE_Q4_TILED=1 && !IRIS_NO_Q4_WMMA
&& !IRIS_NO_Q4_TILED` (pre-promotion opt-in; after PASS promotion drops IRIS_USE_Q4_TILED requirement while
keeping name predicate and generic clause default-off):
- suffix `.mlp.down_proj.weight` or `.self_attn.o_proj.weight`; names containing `.experts.`, `draft`, `mtp`
  (case-insensitive) excluded;
- unmatched names tile only when explicit `IRIS_Q4_GENERIC_TILED=1`: `IN > 4096 && 2*OUT >= IN`
  (Gemma4-derived heuristic, default off; new model families require paired microbench; base gate always
  applies in addition).
Rowmajor ladder is byte-identical to today (base default, existing env opt-ins); tiled ladder unchanged;
FORCE_BASE/PF govern tiled cells only. Rowmajor auto-pf incl gate/up is a separate future Stage 2.

Pre-registered validated cells (paired 8 AB/BA, median time ratio tiled/rowmajor):
- T9: down .656, o_sl .553, o_full .659; T12: down .644, o_sl .546, o_full .690; T16: down .659, o_sl .543,
  o_full .657 -> tiled selected cells must be <=0.98.
- T1 scalar: down .960, o_sl .899, o_full .969 -> tiled selected <=0.99; rowmajor-selected assert
  dispatch/counter identity vs rowmajor baseline (no timing threshold).
- T1 end-to-end paired 8 AB/BA no-spec `--tokens 2 --gen 64 --ignore-eos 1` hybrid vs NO_Q4_TILED rowmajor
  generation time ratio <=1.02, token ids exact (covers embed/gate demotion).
- Step B clean-window paired 8 AB/BA spec-on: chat64 median paired ratio >1.00 STRICT, P128 median of 40
  per-prompt ratios >1.00 STRICT, per-prompt medians >=0.80, worst pair >=0.60; first FAIL opens one fresh
  8-pair confirmation window rerunning BOTH chat64+P128; any reproduced trigger => confirmed FAIL -> stay
  opt-in; none reproduced => PASS; no third run.
- Gate dynamic per-role counts `tiled_down=N tiled_o=M`, canonical CRC equality, pregate T1/T2/5/8 + chat/T1
  token identity across default/hybrid/fallback/rowmajor arms; fallback rewrites only tiled subset.
- Full regression before landing: D3A_GATES_ALL, OOB mixed state, text spec gate hybrid, determinism.
Status: preregistered before code; opt-in only until gates pass.


### Rev14.19 implementation status
- Implemented hybrid predicate in loader: tile only `.mlp.down_proj.weight` / `.self_attn.o_proj.weight`
  (excluding names containing `.experts.`/`draft`/`mtp`), generic clause behind default-off
  `IRIS_Q4_GENERIC_TILED=1` with base gates still required. Logs `tiled_down=N tiled_o=M`; notices reworded
  per rowmajor buffers. Still opt-in (`IRIS_USE_Q4_TILED=1`).
- 4-arm gate `scripts/d3_gate_tiled_fallback.sh` rewritten dynamic and PASS:
  default/hybrid/fallback/row pregate T1/T2/5/8 maxdiff0 kvbit0, cross-arm logits/KV equal, chat/T1 token
  ids identical; hybrid layout tiled=84 (down42/o42), coherent84, CRC e5c2e053; counters hybrid mixed
  (tiled_pf for down/o, rowmajor_base etc); fallback rewrites only84 buffers (678,952,960 bytes), after=0,
  counters reset then rowmajor; default/row arms tiled=0 all rowmajor.
- T1 end-to-end paired 8 AB/BA gate (`--tokens 2 --gen 64`, hybrid vs NO_Q4_TILED): ratios
  .965,1.022,.965,.989,.986,.993,1.018,.962 -> **median .9877 <=1.02 PASS**, token ids identical.
- Immediate chat/story perf sample was invalidated by sustained thermal throttling (independent Q8 draft
  block 120->285ms); paired clean-window Step B chat64/P128 promotion gate still pending, so hybrid remains
  opt-in (no default change). Full default D3A/OOB unchanged (default loader rowmajor); mixed hybrid OOB
  and hybrid text-spec validation still to run when GPU cooled.


### Rev14.19 validation update / Step B launch
- Hybrid extra gates PASS: mixed-state OOB `D3_OOB_REGRESSION PASS (T=129 + MAX_T=512 draft inject)` and hybrid
  `d3_text_spec_gate.sh` PASS (prompts exact; verify284/485ms vs prior311/557ms).
- Added pre-registered paired perf gate `scripts/d3_perf_paired.py/.sh`: pinned `logs/d3_chat64_tokens.txt`
  sha256=70493242818d02ff5a5502e75e16ad794c7b82cd310198a6afbf21675ec9bc12 (64 tokens); normalized env;
  A=hybrid USE_Q4_TILED=1, B=rowmajor NO_Q4_TILED=1, DFlash spec-on; 8 alternating AB/BA pairs for chat64
  (gen64) and p128 suite (5 prompts gen128), per-pair atomic checkpoint/resume, pair identity token check,
  per-run 300s timeout; strict criteria chat64 median>1.00, P128 median of 40 ratios>1.00, each prompt median
  >=0.80, worst pair >=0.60; first FAIL runs one fresh 8-pair confirmation window on both configs; confirmed
  FAIL -> stay opt-in; no reproduction -> PASS_NOT_REPRODUCED.
- Smoke pair passed script mechanics (`PERF_PAIR chat64 pair0 ... tok_eq=1`), script bug fixed partial metrics;
  observed thermal/clock swings even reverse-order diagnostic (first run verify 1401ms then 1884/1935/2042ms;
  Q8 draft 480->707ms), confirming single runs are unreliable and paired 8-pair gate is necessary.
- Full gate launched detached (`logs/d3_perf_paired.log`, state `logs/d3_perf_paired_state.json`,
  output `logs/d3_perf_paired_results.json`); hybrid remains opt-in until final status PASS.


---

## Revision 14.20 — Phase Q design draft (not yet approved): outlier-channel 8-bit side plane

Goal: implement Phase Q P0 from logs/phaseq/REPORT.md (top 1-5% imatrix-energy input channels at 8-bit,
rest G128 4-bit) with minimal kernel surface, gated by offline KL/bytes before engine format changes.

Design draft:
1. Offline evaluation first (host-only, no engine changes): extend `logs/phaseq/` prototype to select
   outlier columns per tensor by imatrix `in_sum2` rank (K=1/2/5% rounded to multiple32), zero those columns
   in base Q4 weights and re-fit group s/m on non-outlier columns, store outlier columns as Q8_0 [OUT,K]
   side tensor (K padded32), evaluate T5 full-vocab KL + multi-domain top64 + 100-chunk KLD vs base Q4 and
   bytes ledger; pick per-tensor K policy (uniform vs sensitivity-ranked) before engine work.
2. Engine format: add side tensors as additional IRIS entries (e.g. `<name>.out8` Q8_0, shape [OUT,K_pad])
   plus a small JSON/header manifest mapping base tensor -> side tensor + column index list (K uint16/32
   indices per tensor) and K; no change to existing Q4 block layout or kernels. Loader loads side Q8 buffers
   and index buffers; model maps side to base weight; missing side = current path unchanged.
3. Runtime correction: after each Q4 matmul (mm_q8 Q4 branch and lm_head Q4 ladder), if side exists:
   gather X[:, idx] into contiguous [T,K_pad] f32 (new small gather kernel), quantize Q8 (existing
   quantize_q8), multiply by side Q8 weight (existing q8_gemm; verify path uses scalar q8 for bit-exact
   batch-vs-sequential), add to Y (existing add_inplace). Base Q4 weights have outlier columns zeroed so
   base+side reconstructs full matmul. Extra cost ~K/IN compute + side bytes (~+0.08bpw at K=1% with int8
   side + scales; measure exact ledger).
4. Validation: offline KL gate first; then engine selftests (base+side vs host reference), pregate T1/T2/5/8
   bit-exact, D3A gates/OOB, text spec, perf regression <=2% at K=1%; format version compatibility
   (old models without side entries load unchanged).
5. Open questions for critic: side tensor vs embedded side plane; K selection manifest format; whether
   outlier columns should be zeroed in base nibbles vs residual encoding; verify-path exactness routing;
   interaction with hybrid tiled layout (side Q8 buffers rowmajor; base Q4 layout independent).


### Rev14.20 offline outlier evaluation — iris-critic VERDICT: AGREE (plan v13)
Approved offline-only batch (no engine source/shader/format changes):
- 8 pinned tensors (model.language_model.layers.{5 up/down/q/o/gate,20 up,30 down,41 q}.weight); host
  screening 8×5 cells {(a)K1,(a)K2,(d)K1,(d)K2,(c)K1}; (c) host-only upper bound excluded from GPU/decisive.
- Provenance pins: original bf16 safetensors sha 15006dbb...c520 (block-reproduction gate via pinned
  iris-quantize binary sha 541bf4dc...3699, exact source/config/index shas); target nemotron-q4.iris sha
  1b48db9e...e9c8; log quant_q4c.log; requantized BF16 truth from pinned Q8_0 GGUF (source sha pinned,
  built-truth sha pinned, truth-vs-original MSE floor logged) used ONLY as KL reference.
- Truth-referenced gates with same-engine carrier controls (GGUF F32 faithful + Q8 carrier, IRIS Q8 carrier),
  carrier C<=0.2*margin, truth gate <=control-margin AND <=orig_direct+tol, cross-engine offset logged,
  deployment-form KL deferred; offline KL proxy via whole-file temp IRIS/GGUF builders (raw config_json/order/
  pad preserved; sequential max2 temp files; df floor; <=~300GB writes; 138 pre-registered GPU runs).
- Side format: residual-to-base Q8_0 per32 + uint16 index ledger K%32/K%128; (d) zeroed/refit m_used residual;
  control status-quo row; exact port gates (Q4 binary diff + Q8 CPU helper); xq_first 2880B from nemotron-q8
  single-token dump + f32 ULP/qcode gate; activation shader Q8 semantics; clean IRIS_* env; with_idle; ports
  4100/8005 untouched; outputs logs/phaseq/outlier_eval.py/results/log; deferred G64/G32/Hadamard/GPTQ.


### Rev14.19 paired Step B final result + hybrid default promotion
Paired 8-pair gate result (`logs/d3_perf_paired_results.json`, window win20261224-024307):
- Base: chat64 median paired speed ratio 0.9799 (worst .7526, FAIL trigger); p128 median of 40 ratios
  1.0343, prompt medians [1.009,0.989,1.034,1.061,1.284], worst .7181 (PASS).
- Confirmation window (fresh 8 pairs both configs): chat64 median **1.2410** (worst .7474, PASS), p128
  median **1.0091**, prompt medians [1.010,1.000,1.038,1.008,0.995], worst .6924 (PASS).
- Final pre-registered status: **PASS_NOT_REPRODUCED** (base chat64 trigger not reproduced; all identity checks
  exact; both windows reported). Per pre-registered rule this is PASS with both runs recorded -> promote
  hybrid layout to **default**.
- Promotion: loader tiling predicate enabled by default (`rows%64==0 && feat_coopmat && name predicate &&
  !NO_Q4_WMMA && !NO_Q4_TILED`); `IRIS_NO_Q4_TILED=1`/`IRIS_NO_Q4_WMMA=1` disable; `IRIS_USE_Q4_TILED=1`
  remains accepted no-op; generic clause still `IRIS_Q4_GENERIC_TILED=1` default off. Post-promotion full
  validation PASS: 4-arm equivalence PASS (default/hybrid/fallback/row, pregate KV/logits/chat/T1 tokens/CRC),
  D3A_GATES_ALL PASS, D3_OOB_REGRESSION PASS, TEXT_SPEC_GATE PASS (verify281/438ms).


### Rev14.20 offline evaluation first run (approved v13 script)
- `logs/phaseq/outlier_eval.py` implemented (host-only) with exact numpy Q4/Q8 ports, IRIS 68-byte block
  parser/dequant, BF16 safetensors memmap, 8 pinned targets, host a/b/c/d formulations, 42-layer sweep repo-ready,
  WHT reproduction gate, whole-file temp IRIS builder, KL/top64 harness helpers.
- Gate results: `PORT_Q4` bit-exact nibbles/s/min for all 8 targets PASS (4.2s); WHT/Q8-truth reproduction
  old vs new wmse rel=0.0000 for all 7 WHT tensors PASS (old values match wht_results.json exactly).
- Host screening 8 tensors x {a,d K1/2%, cK1%} (26.4s; per-cell JSONs logs/phaseq/screen_*.json):
  - K1% mean: a bpw+0.1096 wmse 9.003e-3 mse 1.159e-2 out_rel(f32) 0.0727; b +0.1032 9.004e-3; c +0.1032 9.191e-3;
    d +0.1096 9.489e-3 (zero/refit worse than residual due group pollution). `out_rel` blk5 up/gate both modes.
  - K2% mean: a +0.2043 8.415e-3 mse 1.146e-2 out 0.0713; b +0.1924 8.416e-3; c +0.1924 8.618e-3;
    d +0.2043 8.803e-3. Formulation (a) residual-to-base is best weight-energy/out_rel; (b) slightly fewer
    bytes, (c) upper bound not deployable, (d) worse due refit/pollution.
- Remaining approved Phase Q stages: baseline metric column + rerun screening, 42-layer host sweep, xq activation
  gate, temp GGUF builder + KL proxy triple (truth-referenced same-engine controls), all to run with GPU idle.


### Rev14.20 offline evaluation results (fixed minmax + baseline ratios + sweep + xq gate)
- Fixed formulation (d) outlier min/max exclusion bug; screening rerun (baseline ratios now recorded):
  8 reps K1% mean a wmse ratio ~0.60 vs baseline, d ~0.60; representative blk.5 ffn_up K1% a ratio 0.486
  (out_rel f32 0.0868), blk.41 attn_q K1% a ratio 0.039; (a) residual-to-base generally matches/slightly
  better than (d); (b) nearly identical with slightly fewer bytes; (c) absolute upper bound worse on energy.
- 42-layer host sweep completed: 588 entries (42 layers x 7 imatrix-covered roles x K{1,2}%), 583s, file
  logs/phaseq/outlier_sweep42.json. Mean wmse ratio ath:
  - K1% mean 0.565 (d 0.563): inp_gate 0.252, ffn_down 0.550, attn_q 0.598, attn_output 0.788,
    ffn_gate/up 0.878, proj 0.014 (effective K=12.5% due IN=256 min-K32; excluded from global K comparison).
  - K2% mean 0.532 (d 0.528): inp_gate 0.237, ffn_down 0.507, attn_q 0.541, attn_output 0.734,
    ffn_gate/up 0.846, proj 0.014. Best per-tensor ratios concentrated in PLE proj and inp_gate; ffn/attn
    more moderate. Recommended global K=1-2% (inp_gate/proj profitable even at min K32).
- xq activation gate PASS: nemotron-q8 single-token dump xq_first 2880B matched exact RMSNorm port +
  engine-shader Q8 quantizer bit-exactly (d_match=True code_match=True max_diff=0).
- Remaining approved Phase Q work: GGUF temp builder + truth-referenced KL proxy triple (control/test/orig,
  same-engine carrier controls, 8 primaries/combined), final out_rel/42-layer adjustments and report update.


### Rev14.20 combined IRIS Q8-carrier proxy results (diagnostic; carrier condition not yet met)
Truth = requantized BF16 GGUF logs/phaseq/truth_bf16.gguf (14GB, sha 13ff5b24...; built from pinned Q8_0 sha
0c0a29a1... via llama-quantize --allow-requantize BF16, 10.9s); truth T5 logits/logs/phaseq/truth_t5.bin.
Combined formulation (a) residual-to-base K1% all 8 representative tensors (K per tensor 32/128/...):
- T5 truth KL (5 tokens): control(Q8 carrier of base_deq) 1.3620, test(Q8 carrier of W_eff) 1.2157,
  origQ4 1.4012; control||test 0.0734; top1 0.4 unchanged. Δ truth test-vs-control = 0.1463; vs orig 0.1856.
- 256-token pinned long probe (sha ea074682...): truth||control 2.1531, truth||test 1.8376, truth||orig
  2.0446; control||test 0.3319; top1 50.8% control → 52.7% test. Δ test-vs-control 0.3155; vs orig 0.2070.
- Multi-domain top64 (truth GGUF ref): control KL_full 0.5934 / kl64 0.5770 / top1 75.59%; test KL_full
  0.5768 / kl64 0.5617 / top1 76.58% (Δ 0.0166, +0.99 top1).
- Carrier diagnostic: C = KL(truth||control)-KL(truth||orig) = -0.039 on T5 but +0.108 on long probe
  (Q8 carrier req noise / dtype path difference), exceeding pre-registered 0.2*margin bound (~0.001);
  therefore this IRIS-carrier result is diagnostic only, not the decisive gate. Next required: carrier-free
  GGUF F32 faithful protocol (+ same-engine orig_direct), truth/orig duplicate noise floor N>=3, orig
  multi-domain row, combined d/c comparison; then decide go/no-go.


### Rev14.20 carrier-free GGUF F32/Q8 protocol results (combined a K1% all8)
Built sequential whole-file GGUF variants from pinned truth BF16 (raw KV/order/alignment preserved, delete-after-eval)
and evaluated with llama ref_logits on T5 and pinned 256-token probe (file logs/phaseq/outlier_kl_gguf_protocol_a_K1.json):
- T5 truth KL: orig_direct F32 base_deq 0.03060 (max .0861), control_q8 0.02904, **test_f32 0.00466**
  (max .0121), **test_q8 0.00512**; deltas test_f32 vs orig_f32 = **0.02594**, test_q8 vs control_q8 =
  **0.02392**; top1 1.0 all.
- Long-256 truth KL: orig_f32 **0.98549** (max20.43, top1 70.31%), control_q8 0.97712 (top1 70.31%),
  **test_f32 0.57768** (max18.04, top1 78.52%), **test_q8 0.58426** (top1 78.13%); deltas test_f32 vs
  orig_f32 = **0.40781**, test_q8 vs control_q8 = **0.39287**; top1 gain +8.2%. Carrier inflation C = control_q8
  - orig_f32 = -0.0016 (T5) / -0.0084 (long, negative), far inside 0.2*margin bound. Primary truth bounds
  pass with huge margin in both F32 faithful and Q8-carrier same-engine protocols.
- Diagnostic IRIS Q8 carrier from prior section still has long-probe carrier inflation +0.108 due engine Q4 vs Q8
  arithmetic path; GGUF same-engine protocols above isolate formulation benefit cleanly; engine dtype-path
  carrier must be treated separately (IRIS proxy diagnostic only).
- Launched formulation (d) combined GGUF protocol for comparison (logs/phaseq/outlier_kl_gguf_d1.log);
  remaining: noise floor N>=3 truth/orig repeats, orig multi-domain row, combined d/c comparison, final report.


### Rev14.20 formulation (d) GGUF comparison (combined K1% all8)
- T5 truth KL: d test_f32 0.00427 / test_q8 0.00410 vs a 0.00466 / 0.00512; orig_f32 0.03060,
  control_q8 0.02904. Deltas d: T5 .02633 (f32 vs orig) / .02493 (q8 vs control).
- Long-256: d test_f32 0.61577 / test_q8 0.60603 vs a 0.57768 / 0.58426; orig_f32 .98549, control_q8
  .97712. Deltas d: .36972 / .37110 vs a .40781 / .39287. Both formulations huge wins; (a) residual-to-base
  is better on the decisive long probe at identical added bytes (side+index same footprint; d additionally
  changes base Q4 bytes via refit). Primary candidate: **formulation (a), global K=1%**.
- Launched combined GGUF multi-domain top64 protocol for (a) K1% (orig_direct/control_q8/test_f32/test_q8)
  detached logs/phaseq/outlier_kl_gguf_topk_a1.log. Remaining: noise-floor N>=3 truth/orig repeats,
  combined c comparison, final REPORT update and go/no-go recommendation.


### Rev14.20 final offline outlier verdict: GO (formulation a, K=1%)
- Combined GGUF multi-domain top64 (a K1% all8): orig_f32 .01188 -> test_f32 .00654 (delta .00534),
  control_q8 .01154 -> test_q8 .00651 (delta .00503), top1 96.94% -> 98.19%.
- Noise floor N=3 truth/orig repeats: 0.0 exactly (T5 and long). Carrier-free F32 and Q8-carrier protocols
  pass truth margin and direct bounds; IRIS Q8 carrier long inflation +0.108 is engine dtype-path diagnostic.
- Ledger: 8-target side+index 2.19MB (+0.108bpw over targets); full 42-layer all-role K1% 55.6MB
  (+0.095bpw over 4.672B streamed params).
- Final report logs/phaseq/REPORT.md §7 + logs/phaseq/outlier_results.json. Verdict: GO to implement engine
  side-plane format (side Q8_0 tensors + gather/quant/add correction) with final engine KL gate.


### Rev14.20 full-scope (294 tensors, 7 roles x 42 layers) offline KL extension
- Scope: attn_q, attn_output, ffn_up, ffn_down, ffn_gate, inp_gate, proj across 42 layers; attn_k/v excluded
  (imatrix only layers 0-23, never screened); embed/lm_head excluded. Formulation (a) K1%.
- Full-scope F32 faithful GGUF exceeds host RAM (~23GB vs 22GB) -> Q8-carrier same-engine GGUF protocol used
  for full-scope; 8-target F32 faithful already validated separately.
- Full-scope Q8-carrier results (truth BF16 reference, logs/phaseq/outlier_kl_gguf_fullscope_a_q8_K1.json):
  T5 truth KL control 1.23295 -> test **0.20759** (delta **1.02537**); long-256 control 1.88270 (top1 53.52%)
  -> test **0.93417** (top1 62.50%), delta **0.94854**, top1 +8.98%. Massive full-scope gain.
- Full-scope multi-domain top64 protocol launched detached (logs/phaseq/outlier_kl_fullscope_topk_q8_a1.log);
  after it completes, Rev14.21 engine prereg pins thresholds (fractions of full-scope offline deltas) before
  any source/shader change.


---

## Revision 14.21 — Phase Q engine side-plane PREREG (critic-approved plan v2)

Scope (all-or-nothing): all 7 imatrix-covered matmul roles across 42 layers = 294 tensors:
attn_q, attn_output, ffn_up, ffn_down, ffn_gate, inp_gate, proj. attn_k/v excluded for Phase Q (imatrix only
layers 0-23; never screened/evaluated; 48 small tensors; later round may add). embed/lm_head excluded (tied
embed; loader errors if side attaches to embed; lm_head ladder side code dormant/selftest-only). Per-role
results recorded; adding/dropping roles requires a new offline round and re-pin.

Offline full-scope basis (formulation a K1%, Q8-carrier same-engine GGUF, truth BF16 reference):
T5 delta 1.02537, long256 delta 0.94854 (top1 +8.98), top64 delta 0.34572 (top1 +13.29).
Engine KL gate thresholds (pre-registered before source change; engine base Q4 vs side model, truth-referenced):
- long256 truth KL improvement >= max(0.05, 25% * 0.94854) = **0.23714**
- multi-domain top64 KL_full improvement >= max(0.0015, 25% * 0.34572) = **0.08643**
- T5 truth KL improvement >= max(0.005, 25% * 1.02537) = **0.25634**
- top1 non-decrease on long256, top64, T5 (pinned probes/domains as offline).
No-ship if any fails.

Engine design (approved v2):
- Format: DType::U16=4 (value3 skipped; old binaries reject new files; forward-incompat recorded). Side entries
  `<base>.out8` Q8_0 dims (OUT,Kpad), `<base>.outidx` U16 dims (K); base Q4 bytes unchanged; canonical CRC of
  base unchanged; loader logs side count/bytes. Quantizer tool scripts/iris_add_outliers.py reads canonical
  row-major IRIS + BF16 + imatrix, verifies rebuilt base CRC equality, skips missing imatrix roles, whole-file
  rebuild raw config/order/64B pad.
- Loader validation: base exists/Q4, OUT match, Kpad%32==0, K<=Kpad, Kpad<=IN, Kpad<=128, every index<IN,
  indices strictly unique, side only layer Q4 (reject embed/lm_head/non-layer); IRIS_NO_Q4_SIDE=1 skips
  correction but still loads/validates.
- Runtime: gather_cols shader X f32 [T,IN] + idx u16[K] -> Y f32 [T,Kpad]; existing quantize_q8; explicit
  scalar p_matmul_q8 (never q8_gemm) side W_out8 [OUT,Kpad] x b_side_xq -> b_side_y; add_inplace Y. Inserted
  after base Q4 dispatch in mm_q8 (before gelu_mul for ffn_gate) and lm_head ladder (dormant). Scratch:
  maxK<=128, b_side_x MAX_T*maxK f32, b_side_xq Q8, b_side_y max(MAX_T*maxOUT_layer) ~20MB.
- Fallback: if measured T1 decode OR chunked-prefill overhead >2%, implement fused gather+quantize kernel
  (bit-exact quantize_q8 semantics) with pre-defined measurement protocol and bit-exact acceptance.
- Selftests/gates: side selftest synthetic Q4+side+idx vs host ref T1/2/5/8/16 + prefill T + verify_decode_attn
  + ffn_gate path; gather_cols selftest; startup PASS; pregate adds side-model capture dirs; D3A_GATES_ALL,
  OOB, text-spec, hybrid default gates, engine KL gate, perf chat/story/T1 non-regression <=2%.
Status: preregistered before source/shader changes.


### Rev14.21 engine side-plane implementation results
- Implemented DType::U16=4, side entries `<base>.out8` Q8_0 [OUT,Kpad] + `<base>.outidx` U16 [K],
  loader validation (base Q4/layer-only/OUT/Kpad%32/K<=Kpad<=IN/Kpad<=128/indices in-range unique; padded
  U16 buffer), IRIS_NO_Q4_SIDE opt-out, scratch buffers, gather_cols shader, fused q4_side_apply shader
  (gather+quantize+side Q8 dot+add, amax==0 guard, ±127 clamp, fp16 d, debug quant output, coalesced shared
  weight staging), 4-dispatch fallback, startup gather/fused selftests (Kpad32/128, K<Kpad, K=1 zero-block,
  quant bit-compare) PASS.
- Quantizer `scripts/iris_add_outliers.py` built `models/iris/nemotron-q4-out1.iris`: 294 side tensors /
  588 entries, 55,593,664 side bytes, base payload SHA unchanged (27.8s).
- Validation: side pregate T2/5/8 bit-exact PASS (after barrier fix before fused add); engine KL gate PASS:
  T5 delta 0.8654 (>=0.25634), long delta 0.7447 (>=0.23714), top64 delta 0.2900 (>=0.08643), top1 deltas
  +0.2/+4.3/+9.25 all non-decrease. Base pregate + OOB PASS.
- Perf: fused q4_side_apply ~3.6ms/token (294 dispatches); single-run side model chat base 18.3 vs base
  20.3 t/s, story 18.9 vs 20.4; pre-registered <=2% target NOT met (side bytes alone are 55.6MB vs ~2.45GB
  base streamed = 2.27% memory floor). Side model remains opt-in separate file; base default unchanged.
  Next lever: multi-tensor batched side dispatch / deeper fusion to approach memory floor; full D3A suite
  rerun pending.


### Rev14.21 side-model paired perf result + next optimization
- Paired alternating 4-pair chat64 (base nemotron-q4.iris vs side nemotron-q4-out1.iris, no spec):
  base 2.920/3.000/2.900/2.910s vs side 3.240/3.260/3.250/3.230s; median ratio **1.1098**
  (**+10.98%** overhead). Token outputs differ as expected (quality change).
- Breakdown: q4_side_apply ~3.6ms/token (294 dispatches × ~12us, side bytes 55.6MB/token); for gen64
  ~230ms + prefill64 ~44ms ≈ measured +330ms. Side bytes alone are 2.27% of base streamed bytes, so
  <=2% target is below memory floor with per-tensor dispatch.
- Next lever (needs critic review): fuse side correction into scalar Q4 decode kernel (T1) so gen path
  removes 294 side dispatches/token; prefill side apply remains ~44ms/64 tokens (~1.5% of chat64 total),
  expected <=2% overall. If still >2%, extend fusion to wmma16/BM128 or multi-tensor batching.
- Side model remains opt-in separate file; base default unchanged. Full D3A suite on base after engine
  source changes still pending (base pregate + OOB PASS).


### Rev14.21 down_proj fix + scalar-fusion experiment result
- Critical fix: gelu_mul_quant_q4 now has binding5 YF writing f32 gelu(gate)*up into b_mlp (gated by
  pc.write_yf = down has side && side enabled); down_proj side correction now reads valid b_mlp. Engine KL gate
  rerun PASS: T5 delta **0.9492** (was 0.8654), long **0.6892**, top64 **0.2976**, top1 deltas
  +0.2/+4.3/+7.65 (thresholds unchanged). Side pregate T2/5/8 bit-exact PASS; base pregate PASS.
- Scalar Q4 side-fusion experiment (`matmul_q4_side`, T1 fused side inside scalar kernel) implemented and
  reverted: matmul_q4_side avg 0.297ms vs base scalar 0.157-0.188ms -> side model paired chat64 ~+22% slower
  (base2.9s vs side3.55s), likely VGPR/occupancy + per-WG side staging overhead. Reverted; kept down fix.
  Fused q4_side_apply remains; paired side overhead ~+10.98% at 1ca19b2 (will remeasure with down active).
- Side model remains opt-in; next perf lever: multi-tensor batched side dispatch / fused into wmma16+BM128,
  floor-aware target decode<=3.5%, e2e<=5%. Final-build base validation PASS: D3A_GATES_ALL PASS,
  D3_OOB_REGRESSION PASS, TEXT_SPEC_GATE PASS (logs/gate_*_final_side.log).


---

## Revision 14.22 — PREREG: BM64/WG128 Q4 prefill kernel (T17..64, all roles/layouts)

Scope: new `matmul_q4_wmma64.comp` (BM64, BN64, WG128 = 2Mx2N waves, 2x2 C fragments/wave, same
per-group int accumulation + 8 K16 WMMA + float fma flush order as BM128) replaces BM128 for tin 17..64
in BOTH tiled and rowmajor Q4 prefill routes for ALL roles (gate/up/q/k/v/o/down/ple/lmhead? lm_head cn<=16
unchanged; embed unchanged). tin 2..16 unchanged BM16/tiled pf/base/bn128; tin 65..128 BM128 unchanged.
Guards: OUT%64==0 and IN%128==0 (require assert; all model roles satisfy), tin65..127 -> BM128, misalignment
or selftest failure or `IRIS_NO_Q4_BM64=1` -> BM128 fallback without throw; existing `IRIS_NO_Q4_WMMA=1`
disables all wmma incl BM64. Startup BM64 selftest skipped when either env disables; strict bit-exact host
ref updated in lockstep tile order; T65 intentional guard/route validation; selftest matrix T2/5/8/17/64/65,
IN128/2560/10240, OUT64/128/37, tiled+rowmajor; startup wall-clock recorded.

Sequencing (normative, docs-only prereg commit first):
1. Rev14.22 prereg commit (this section) before pregate/bm64 code.
2. Pregate-producer commit (C++ main.cpp + rebuild + scripts): T list {2,5,8,17,33,64,65,128}, guard
   tokens.size()>=128, both TOK literals extended >=128 ids preserving existing 8-id prefix, both pregate and
   fallback gate dump-consumer loops + shared helper, divisions assert (OUT%64/IN%128 covered roles) shipped
   here. Baseline double-capture T2/5/8 at 0df699e verifying pregate commit dump-neutral T2/5/8; double-capture
   T17/33/64/65/128 from pregate-commit binary (post-T-extension, pre-bm64) bit-identical.
3. bm64 kernel commit: startup selftests, dispatch, counters_version=2 destructor suffix
   `... rowmajor_embed=%llu tiled_bm64=%llu rowmajor_bm64=%llu counters_version=2`, reset list, env
   `IRIS_NO_Q4_BM64` + NORM sweep (also fix missing IRIS_NO_Q4_SIDE in d3_perf_paired NORM).
4. Bit-exact gate before perf: T2/5/8 strict batch-vs-seq (unchanged); T17/33/64/65/128 batch-vs-seq
   informational route-validation only; cross-arm default BM64 vs IRIS_NO_Q4_BM64 BM128 bit-exact blocking
   stop-check at T17/64 (full selftest matrix shapes/scales; T65/128 unchanged-route canary must pass first;
   mismatch stops/redesigns, no tolerance relaxation).
5. Perf gate (`scripts/d3_perf_wmma64.py/.sh`, separate state/out/window paths, archived old):
   arms A=default BM64, B=IRIS_NO_Q4_BM64=1; 8 alternating AB/BA, normalized env, persistence, token identity,
   confirmation-on-first-FAIL (PASS_NOT_REPRODUCED/CONFIRMED_FAIL); chat64 median speed ratio >1.00 strict;
   P128 neutral whole-run median >=0.98 (per-prompt floors intentionally removed); >=1.3x stretch not blocker;
   1.0-1.3 promotes/records, <=1.00 no promote. Drift anchor duplicate-arm A==B pre-change in idle window,
   ±5% numeric tolerance, token identity blocking, counters suppressed, same-binary confirmation; FAIL after
   confirmation diagnostic only.

Frozen counter matrix (full table captured before bm64 commit, then gates check exact deltas, name-keyed v2):
- default arm: T17..64 tiled_bm64>0 and rowmajor_bm64>0 (all roles both layouts); tiled_bm128==0 and
  rowmajor_bm128==0 in window; T65..128 bm64==0 bm128 same as baseline; T2/5/8 bm64==0 bm128==0 all other
  counters equal baseline.
- IRIS_NO_Q4_BM64 arm: bm64==0 all T; bm128 matches baseline T17..128; BM64 selftest line absent.
- forced-fallback arm: T17..64 tiled_bm64==0, tiled_bm128==0, rowmajor_bm64>0; non-BM64 deltas pinned.
- NO_Q4_TILED row arm: rowmajor_bm64>0 T17..64, tiled_bm64==0, rowmajor_bm128==0 window; T65..128 rowmajor_bm128 baseline.
- fifth IRIS_NO_Q4_WMMA arm: scalar>0, all wmma/bm64/bm128/pf/tbatch/bn128 counters==0.
- embed counters unchanged every arm/window. T1 and T16 informational boundary probes included (T9..16 and
  T1 outside pinned T list otherwise); frozen list {2,5,8,17,33,64,65,128}.
- Counter regex updated name-keyed in d3_gate_tiled_fallback (v1 exact selftest strings updated per arm;
  absence in NO_Q4_TILED; post-rewrite second selftest sequence in fallback); dead crcvals removed.

Safeguards/budget: spirv-val + spill/VGPR stats, shared bytes/WG + occupancy record (LDS ~19.4KB fits WG128),
3-run determinism; all-arm + q8 T128 dry-run timing and disk guard sized arithmetic (~6GB) + measured.
Validation: pregate, D3A_GATES_ALL, OOB, text-spec, old-vs-new side model/DFlash spec verify path coverage,
docs/commit.


### Rev14.22 pre-BM64 baseline (commit 24fcef0)
- Baseline double-capture completed pre-BM64: q4 base (nemotron-q4.iris), side (nemotron-q4-out1.iris), q8
  (nemotron-q8.iris) at T {2,5,8,17,33,64,65,128}. Run1 vs run2 logits and batch/seq KV bit-identical all T
  for all 3 models (kvbit=0 miss=0); T2/5/8 dumps match prior 0df699e logs bit-identically (dump-neutral).
  Manifest docs/prefill_baseline_manifest.md.


### Rev14.22 BM64 prefill implementation results
- New shader matmul_q4_wmma64.comp (BM64 BN64 WG128, 2Mx2N waves, 2x2 C frags, exact BM128 per-group
  int accumulate/8 K16/fma flush, tiled+rowmajor indexing); startup selftests PASS rowmajor+tiled
  (T2/5/8/17/33/64/65, IN128/2560/10240, OUT tails).
- Dispatch: tin17..64 both layouts all roles -> BM64 (counters tiled_bm64/rowmajor_bm64), tin2..16 unchanged,
  tin65..128 BM128 unchanged; IRIS_NO_Q4_BM64 disables BM64 to BM128; IRIS_NO_Q4_WMMA disables all; rollback
  reset + selftest rerun; counters_version=2 destructor suffix; pregate T-list extended {2,5,8,17,33,64,65,128}
  strict T2/5/8 + info T17+, TOK preserved prefix, divisions assert. Pre-BM64 baseline manifest committed
  (all models/run1-vs-run2 bit-identical; T2/5/8 dump-neutral).
- Bit-exactness: old-vs-new logits+KV maxdiff0/kvbit0 all T (q4 base, q4 side, q8) PASS; base pregate+OOB PASS.
- Perf: paired chat64 prefill 4 alternating pairs BM128 times 0.270/0.270/0.240/0.250s vs BM64
  0.250/0.250/0.230/0.220s -> median speedup **1.080x** (>1.00 strict gate pass; >=1.3 stretch not met,
  promote/record per prereg). Counters show bm64 (84 tiled/254 rowmajor), bm128=0 default arm.
- P128 neutral check + durable paired gate: scripts/d3_perf_bm64.py/.sh created (8 AB/BA pairs
  chat64+P128, window-scoped state, identity/counter assertions, confirmation-on-FAIL); detached run launched
  (pair0 chat64 ratio 1.333). Final BM64 validation PASS: D3A_GATES_ALL PASS, OOB PASS, TEXT_SPEC_GATE PASS
  (logs/gate_*_bm64.log).


### Rev14.22 BM64 durable gate update
- Fixed scripts/d3_perf_bm64.py P128 counter assertions per prompt lengths (54/52/50 BM64 armA,
  129/100 BM128 armA and armB; armA==armB counters for >64; full counter logging; fixture guard
  [54,52,50,129,100]; chat64 armB bm128_r symmetric). critic AGREE.
- Resumed same window win20261224-111234 reusing 8 chat64 pairs (median 1.156, all tokens identical,
  counters exact); P128 pair0 PASS neutral ratio 1.075 tokens identical; remaining P128 pairs running.
- Glyph Cluster free-agent review (read-only): BM64 ~2.15 T MAC/s (28% coopmat peak) / ~10.7 GB/s effective,
  latency-bound; top proposal software-pipeline BM64 K-loop (prefetch next-group loads) with VGPR/spill/
  occupancy safeguards; secondary BN128 WG256 tile; cheap quant4 hoist. Side-plane per-tensor K: prune
  ffn_gate/up (~52.5% bytes, ath~0.878), keep proj/inp_gate/ffn_down(K128 cap), raise inp_gate/selected
  attn_q up to Kpad<=128; requires new offline KL round + engine KL gate.


### Rev14.22 durable BM64 gate FINAL (win20261224-111234)
- D3_PERF_BM64_STATUS **PASS**: chat64 8-pair median speedup **1.1561** (>1.00 strict), P128 8-pair aggregate
  median **1.0746** (>=0.98; min 1.0143), all tokens identical, counters_version=2 exact per-prompt matrix,
  archives logs/d3_perf_bm64_results.win20261224-111234.json / state archive. Two-launch provenance recorded
  (pre-fix counter failure + fixed relaunch same window). Services restored.
- Rev14.23 prereg (critic AGREE v12): software-pipelined matmul_q4_wmma64.comp K-loop (REG prefetch+
  LDS commit) with direct new-vs-old snapshot AB gate and fresh durable gate; both gate P128 floor tightened
  to >=1.00 (edit both 0.98 occurrences); archive before fresh gate; full deliverables/recipes/stats/budget
  in plan v12; promote only literal PASS both gates; >=1.15 stretch nonblocking; zero spills/no occupancy
  collapse guard; fresh windows; RADV PHOENIX assert; comparator pre/post rewrite.


### Rev14.23 batch 1 (critic-reviewed pre-rewrite tooling)
- Declared gate edit: scripts/d3_perf_bm64.py both P128 floors tightened 0.98 -> 1.00 for Rev14.23
  comparability (Rev14.22 archived PASS at 1.0746 remains recorded under prior 0.98 floor; both satisfy
  1.00). Fresh durable gate uses >=1.00; grep 0.98 empty.
- Snapshot: build/iris-run_rev1422 + build/shaders_rev1422 copied from current HEAD build d1c4b23
  (binary sha 5df51dc..., spv sha 1eacef1...); this is a current-tree copy block (not an independent
  rebuild baseline); post-rewrite `diff -r -x matmul_q4_wmma64.spv` asserts every other spv byte-identical.
- Tools: scripts/compare_prefill_bitexact.py (venv shebang, executable, RADV PHOENIX from captured stderr,
  non-empty logits, KV exact 48-file set + uint16 bitdiff0; pre-rewrite PASS logged logs/prefill_bitexact_pre.txt);
  scripts/parse_shaderdb.py (RADV_DEBUG=shaderstats in Mesa 26.0.8; unique LDS=19456 section; VGPR160 spill0
  subgroups6 baseline; aborts on spills/LDS change/subgroups<5, stderr; executable); with_idle.sh persists
  unique logs/idle_was_${window}_timestamp_pid.txt at repo root outer-only before entry-abort.
- shaderstats calibration old: PIPE_STAT matmul_q4_wmma64 vgpr=160 spill_vgpr=0 spill_sgpr=0 lds=19456
  scratch=0 code=20844 inst=3537 subgroups=6 sections=45. Pre-rewrite shaders diff rc=0 (excl wmma64).


### Rev14.23 batch 2 result: software-pipelined BM64 K-loop — NO-PROMOTE (reverted)
- Implemented REG-prefetch A4×uvec4/B4×uvec2 + COMMIT LDS macro rewrite of matmul_q4_wmma64.comp;
  selftests PASS, post-rewrite prefill comparator PASS (base/side/q8 T17/33/64 logits bit-equal/kvbit0),
  shaders diff rc=0 (only wmma64 changed), D3A_GATES_ALL/OOB/TEXT_SPEC PASS, old-vs-new RADV shaderstats:
  new vgpr=160 spill=0 LDS=19456 code=12220 inst=2063 subgroups=6 (old code=20844 inst=3537).
- Direct new-vs-old AB gate scripts/d3_perf_bm64_ab.py (fresh window win20261224-132526, dedicated state/out,
  lock/preflight, warmups, per-prompt counters/timings, old/new ratio=tB/tA) chat64 8 base pairs ratios:
  0.958,0.957,1.091,1.048,0.957,0.917,1.000,1.050 -> median **0.979** (<1.00 strict, tokens identical,
  counters exact) => base chat64 FAIL, literal-PASS promotion impossible. Gate stopped gracefully after
  chat64 base (SIGTERM timeout->with_idle restored prod-llm/embed active; wrapper rc124; partial state
  retained for audit); P128/confirmation not run (no-promote already determined by prereg strict gate).
- No-promote: candidate shader reverted to Rev14.22 source, rebuilt; restored spv/binary sha verify matches
  Rev14.22 snapshot; AB tooling (scripts/d3_perf_bm64_ab.py/.sh) retained for future shader candidates.
  Lesson: compiler already schedules/pipelined old loop effectively; REG prefetch lowered code size but
  did not improve paired latency (median -2.1%), consistent with wmma16_pf VGPR-prefetch precedent.


## Revision 14.24 — Offline per-tensor side-plane allocation ablation: NO-PROMOTE

Protocol pinned GLM-5.3 critic-approved v4 (q8 carrier formulation (a), K0=control base, external
720-tensor/294-target payload/dims/order validation, N=3 bit-identical control repeats matching pins
T5 1.2329534084474605 / long 1.8827034351033949, six candidates, T5+long screening, top64 only for Pareto
screen passes). Results logs/phaseq/allocation_results.json (elapsed 894.7s):
| candidate | side bytes | dispatches | T5 KL | ΔT5 | long KL | Δlong | long top1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline all7 K1% | 55,593,664 | 294 | 0.207587 | 1.025366 | 0.934166 | 0.948538 | 0.6250 |
| drop_weak_roles (gate/up K0) | 26,342,848 | 210 | 0.229910 | 1.003043 | 1.161008 | 0.721696 | 0.5898 |
| strong4 (+attn_output K0) | 22,074,752 | 168 | 0.333135 | 0.899819 | 1.035426 | 0.847277 | 0.6250 |
| realloc_k64 | 33,174,400 | 210 | 0.199603 | 1.033350 | 1.224073 | 0.658631 | 0.5938 |
| realloc_k128 | 48,056,960 | 210 | 0.163573 | 1.069381 | 1.173897 | 0.708807 | 0.6016 |
| selective_drop (ath>0.90 26/42 gate+up) | 37,486,016 | 242 | 0.213112 | 1.019841 | 1.050270 | 0.832434 | 0.5977 |
- No candidate met Pareto screen (bytes<baseline, dispatches<baseline, ΔT5>=1.0253659574,
  Δlong>=0.9485375354); top64 skipped; GO=[]. T5 can improve with realloc_k64/k128, but long256
  (decisive probe) degrades sharply; the all-7 K1% 294-tensor baseline is retained (no engine/manifest change).
- Note ledger bytes = deployable side-plane bytes, distinct from offline Q8-carrier temp GGUF size.


## Revision 14.25 — Fresh full D3b benchmark on latest code (ee28f8c/397c3f7)

`bash scripts/d3_bench_perf.sh` under clean idle window (3 runs, pinned chat gen24 + 5×128 prompts,
baseline vs DFlash spec-on; logs/bench_perf_latest.log):
- CHAT_MEDIAN: base **20.00 t/s** (runs 19.67/20.00/20.17), spec **19.20 t/s** (19.20/18.90/25.26
  outlier), paired ratio **0.960 FAIL**.
- P128 per prompt (base_med / spec_med, ratio):
  new_code 22.38 / 19.19 (0.858 FAIL), json_list 22.34 / 12.70 (0.568 FAIL), story 22.34 / 10.22
  (0.457 FAIL), edit_code 21.62 / 20.92 (0.967 FAIL), notes_to_json 22.11 / 23.70 (1.072 PASS).
  P128_MEDIAN base **22.34 t/s**, spec **19.19 t/s**, ratio **0.859 FAIL**; ALL_PER_PROMPT_PASS=False.
- Historical base comparison: unchanged vs side-model note chat base 20.3 t/s and prior P128 base
  ~22.3-22.4 t/s; llama Q4 decode baseline ~21.4 t/s. Base latest code is at parity with prior baseline.
- DFlash spec-on remains below baseline on chat/low-tau P128 (only notes_to_json passes); the high-tau
  gains from Rev14.8-14.10 do not cover this prompt mix. No engine code changed; next perf batch should
  target verify cost on low-tau drafts (adaptive early verify / packed decode-exact verify combine) or
  side-plane batched dispatch, both requiring critic prereg.


## Revision 14.26 — DFlash verify profile + nmax scout

- nmax scout (existing env, no code change; single-run P128 5-prompt + chat gen24, clean idle):
  nmax1 P128 med 13.88 t/s/chat14.10 tau1.85; nmax2 P128 17.93/chat17.25 tau2.61; nmax3 P128
  17.98/chat19.45 tau2.98; nmax4 P128 19.16/chat21.33 tau3.63. nmax4 best median; static nmax
  reduction does not solve low-tau story/json (story 14.5 t/s nmax4 vs base22.3).
- Story prompt gen64 spec profile (logs/profile_story_spec.err): SPEC_STATS cycles=37 drafted=148
  accepted=27 tau1.73 verify_ms5019 (135.6ms/cycle); hist accept0..4 = 19,12,4,1,1.
  Top kernels: matmul_q4_wmma16 2292.96ms 51.8% n9482 avg.2418; q4_wmma16_pf 925.41ms 20.9% n3118
  avg.2968; q8_wmma16 260.37ms 5.9% n1302; decode_attn_d256 181.42ms4.1% n6479; q4_wmma64 164.62ms
  3.7%; rmsnorm133.32ms; decode_attn_combine23.70ms0.5%. Verify dominated by Q4 WMMA16 matmuls (64%),
  attention only ~5%. 19/37 cycles accept 0 drafts, so staged early verify (verify id_last only first;
  continue drafts only if accepted) is the next high-ROI candidate; exactness across batch T proven by
  pregate bit-exact T2..128 vs sequential, but requires critic prereg + exact output/KV gates.


## Revision 14.27 — DFlash staged early verify Phase A (opt-in) + calibration NO-PROMOTE

- Implemented `IRIS_DFLASH_STAGED_VERIFY=1` in both spec loops (tokens + chat-user text), default off;
  hard-errors on REF_ATTN/REF_DECODE_ATTN/NO_VERIFY_DECODE_ATTN; no-op note without spec; print
  STAGED_VERIFY=1 when engaged. Critical fix: staged T=1 forwards now call draft_inject_features(cmd,1,pos,0)
  per processed token and skip batch end-of-cycle inject loop (b_dflash_feats row0 overwrite fix).
- Exactness: `scripts/d3_gate_staged_spec.sh` PASS all arms with engaged=True: tokens new_code/story
  (token IDs/SPEC_STATS/KV bitdiff0), forced rounds tokens, NMAX=0, PMIN=.5/.99, chat-user text two prompts
  (OUTPUT/stats/KV), determinism3. Default D3A_GATES_ALL/OOB/TEXT_SPEC_GATE PASS on staged source.
  NORM lists updated (d3_perf_bm64.py, _ab.py, d3_perf_paired.py, tiled fallback); d3_bench_perf.sh strips
  IRIS_* and pins NMAX=4. MULTI_FILE harness prints ignored note if staged set.
- 3-run calibration (logs/bench_staged_cal.log; chat gen24 + P128 5 prompts, NMAX=4, staged0=batch/staged1=staged):
  chat median batch 1.300s (18.46 t/s) vs staged1.590s (15.09 t/s) -> staged **22% slower** on high-tau
  (tau3.571, stats identical).
  P128 prompt medians batch vs staged: new_code 6.86/6.80s (tau3.282), json_list 9.78/8.52s (staged +12.9%,
  tau2.082), story 11.72/9.17s (+21.8%, tau1.684), edit_code 6.01/7.57s (-25.9%, tau3.794),
  notes_to_json 5.57/7.20s (-29.3%, tau4.097). Suite med totals batch39.94 vs staged39.26s (-1.7%).
  Staged always violates chat>1.00 and P128 per-prompt floors (edit/notes <0.98) => **NO-PROMOTE** for
  always-on default; staged stays opt-in. Calibration supports Phase B adaptive selector: use staged only
  when rolling/tau acceptance predicts low tau (~<=2.1: story/json), batch for high tau (>=3.2: chat,
  new_code, edit_code, notes_to_json). Requires separate critic plan.


## Revision 14.28 — Adaptive staged/batch selector prototype: DEFERRED / NO-PROMOTE (reverted)

- Implemented uncommitted prototype (shared parse helper + StagedSelector EWMA alpha0.5, init clamped
  nmax, enter tau<=2.2 + low_streak>=2, exit tau>=2.8, explicit IRIS_DFLASH_STAGED_VERIFY=auto / 0 / 1,
  summary markers, REF fail-closed + fallback, MULTI handling).
- Auto exactness gate (logs/staged_auto/run.log before revert): AUTO_EQ all arms PASS token/OUTPUT,
  SPEC_STATS fields, KV bitdiff=0 (story/json/new/chat64/force/n0/p50/p99/txt16/txt64); low summary
  staged>0 story(15,4,3)/json(7,7,2)/txt64(8,14,3); n0(13,2,1); new(0,7,0). However high_tau chat64
  engaged staged 6/19 cycles summary=(6,13,2) with hist [5,3,11] — exit hyst/init allows chat entry.
  REF/invalid arms exposed harness export bugs (fixed later in prototype, not committed).
- Critic review of adaptive selector required per-cycle trace instrumentation + offline replay simulation
  + expanded warmup/recovery/exit candidate lattice + exact per-arm summary pins/noise floors before any
  threshold change; recurring plan rounds unresolved. Decision: do NOT ship adaptive auto; revert
  src/main.cpp and auto gate script to HEAD dc0e6d1; batch verify remains default; staged early verify
  remains opt-in explicit=1 from Rev14.27. Rebuilt binary sha 5444b73e... spv 1eacef10... captured
  logs/rev1428_revert.sha256. No engine behavior change relative to Rev14.27.


## Revision 14.29 — PREREG: opt-in BM64xBN128 WG256 Q4 prefill prototype (default unchanged)

Scope: new matmul_q4_wmma64_bn128.comp (BM64 BN128 WG256, 2Mx4N waves, per-wave 2x2 frags
accf[2][2][8] same as BM64, shared 192 rows -> declared LDS29184/reported LDS29696, tiled+rowmajor,
exact BM64 accumulation/8 K16/fma flush). Opt-in IRIS_USE_BM64_BN128=1 default off; dispatch only
tin17..64 & OUT%128==0 (all roles eligible; tails masked but dispatch %128 for efficiency; else BM64);
IRIS_NO_Q4_WMMA disables all incl bn128; IRIS_NO_Q4_BM64 disables BM64 family incl bn128 -> BM128.
Startup selftest ONLY when opt-in && !NO_WMMA && !NO_BM64 (default runs unaffected); failure clears ok
before dispatch fallback. Selftest tiled+rowmajor T17/33/64/65, IN128/2560/10240, OUT64/128/256/2560/37
masked, scales; selftest reset/rollback chain includes new counters appended AFTER counters_version=2
(tiled_bm64_bn128=/rowmajor_bm64_bn128=; version stays 2 backward-compatible schema extension; reset
destructor, rollback chain, re-selftest).

NORM: add IRIS_USE_BM64_BN128 to d3_perf_bm64.py, d3_perf_bm64_ab.py, d3_perf_paired.py,
d3_perf_staged.py, d3_gate_tiled_fallback.sh BASE_ENV (keep base env stripped/pinned 0; per-arm set).

Shadows: cp -a build/iris-run build/iris-run_bm64_baseline + build/shaders_bm64_baseline BEFORE edits;
record sha; keep rev1422 snapshots. Appended shaderstats fingerprint: reported LDS29696; BM128 baseline
fingerprint LDS29696 VGPR128 code16824 inst2860 anchor exactly once; new pipeline must be unique
remaining LDS29696 with differing (VGPR,code,inst); parser new mode aborts ambiguous/missing; old
LDS19456 parse still passes; record VGPR/code/inst/LDS/subgroups, diff-spv all old spv identical + only
new spv. Hard abort no perf: spills vgpr/sgpr!=0, reported LDS != 29696 (if smoke differs, re-pin docs
first), subgroups_new <4 collapse floor (record vs BM64 6 / BM128 8).

PREREG validation ordering: build glslc/spirv-val -> env opt-in selftests -> new stats smoke/fingerprint
-> old-vs-new bit-exact comparator T17/33/64 q4 base/side/q8 (dumps generated with new binary
IRIS_USE_BM64_BN128=1 into distinct logs/prefill_bm64bn128new_{base,side,q8}; comparator accepts new-dir
prefix arg; baseline prefill_baseline/*_r1) + T2/5/8/65/128 unchanged canaries + non-eligible AB arm
counter equality -> pregate T2/5/8, D3A_GATES_ALL, OOB, TEXT_SPEC_GATE default staged off -> paired
promote gate.

Paired AB gate scripts/d3_perf_bm64_bn128_ab.py/.sh: 8 alternating AB/BA; A=build/iris-run with
IRIS_USE_BM64_BN128=1, B=baseline snapshot env 0; chat64 (d3_chat64_tokens) and P128 fixtures
[54,52,50,129,100]; prompts 54/52/50 active bn128 armA (tiled/rowmajor bn128>0, bm64 counters zero in
eligible tiles), prompts 129/100 neutral BM128 armA/armB with counters equal; P128 thresholds: active
prompt medians >=0.98, neutral prompts >=1.00, global min ratio >=0.98; chat64 median per-pair ratio
>1.00 STRICT AND min ratio >=0.98; token identity + stats exact; confirmation-on-FAIL; literal PASS only;
engagement counters verified. Promote default only literal PASS + fresh durable gates + critic; else
NO-PROMOTE/revert source/shader/dispatch back baseline. All runs under scripts/with_idle.sh clean idle.


### Rev14.29 BM64xBN128 prototype result: NO-PROMOTE (reverted)

- Implemented opt-in kernel + host dispatch/selftest/counters/NORM + new-vs-old AB harness per prereg.
  Shaderstats PASS: new section LDS29696, VGPR128, spill0, code16784, inst2857, subgroups8 (vs BM64
  VGPR160/LDS19456/subgroups6); selftests PASS rowmajor+tiled; old-vs-new comparator PASS base/side/q8
  T17/33/64 logits equal/KV bitdiff0; pregate PASS, D3A_GATES_ALL PASS, OOB PASS, TEXT_SPEC_GATE PASS.
- AB gate base metrics (logs/d3_perf_bm64_bn128_ab_state.base.json, fresh window):
  chat64 8-pair median **1.0931** (ratios 1.095,1.048,1.100,1.158,1.136,1.091,1.000,1.043; min1.000),
  P128 suite median **1.0662** (min 1.0382), per-prompt medians active [1.175,1.125,1.070],
  neutral [1.000,1.000], tokens identical, counters exact (A bn128>0/bm64=0 eligible; B inverse;
  neutral BM128 equal). However global single-pair min_all=0.9545 (one noisy active ratio 0.955)
  fails preregistered global-min>=0.98 -> base gate FAIL; script entered confirmation (cannot yield
  literal PASS; PASS_NOT_REPRODUCED non-promote). Confirmation stopped gracefully; services restored.
- Decision per binding prereg: **NO-PROMOTE/revert**. Source/model/shader/dispatch/NORM/AB harness reverted
  to baseline; binary sha 5444b73e..., BM64 spv 1eacef10... verified. Note: medians show ~9.3% chat /
  ~6.6% P128 prefill gain and strong active-prompt gains; if a future prereg uses per-prompt/median
  floors instead of single-pair global min, candidate is worth re-testing (new prereg + critic required).


## Revision 14.30 — PREREG: fix gate/up side-plane wrong activation in fused add_rmsnorm path

Bug confirmed: fused add_rmsnorm_quant_q4 leaves b_tmp=o_proj residual; mm_q8 gate/up apply_side
reads b_tmp instead of pre-FF-norm f32; unfused path rms(b_x,b_tmp,pre_ff_norm) gives correct X.
Affects 84/294 side tensors (ffn_gate+ffn_up). Side pregate (batch-vs-seq) both paths wrong so it could
not detect; fused-vs-unfused is detector of record.

Fix: add_rmsnorm_quant_q4.comp binding 6 writeonly float yn[] (7 bindings total; push unchanged);
write the SAME `precise float y` expression to yn[r*H+i] (also sy) before quant; header note binding6.
Fused dispatch binds &b_tmp2 (size MAX_T*max(H,heads*D), untouched until post_ff). Gate/up mm_q8 receives
act_x = (fuse_attn_mlp && gate_need4) ? b_tmp2 : b_tmp (prequant=true base matmul ignores X; apply_side
uses correct normalized y; base model early-return unchanged; Q8 fused unchanged). Debug env
IRIS_NO_FUSE_ATTN_MLP=1 disables fuse_attn_mlp (unfused correct path) for A/B gate; startup logs override
line; add env to NORM lists d3_perf_bm64.py,d3_perf_bm64_ab.py,d3_perf_paired.py,d3_perf_staged.py and
docs/ENVIRONMENT.md. Extend startup selftest bitwise compare fused-yn vs rmsnorm output small case.

Acceptance: thresholds UNCHANGED from Rev14.21 (.25634/.23714/.08643 top1 non-decrease); prior engine KL
results (.8654/.9492 etc) measured-under-bug are superseded. Threshold miss => revert candidate AND
investigate; never re-derive thresholds from fixed run post-hoc. Interim NO_FUSE fallback manual only.

Gates (commit1 candidate shader+model.cpp+model.hpp if needed+NORM+scripts; docs prereg this commit first):
1. Build glslc/spirv-val; startup selftest.
2. Named exactness gate scripts/d3_gate_side_act_fix.sh + logs/d3_side_act_fix_results.json: side model
   default fixed-fused vs IRIS_NO_FUSE_ATTN_MLP=1 unfused: pregate dumps T list {2,5,8,17,33,64,65,128}
   batch/seq bitwise f32 logits + KV bitdiff0 (covers T1 seq, T64 wmma64, T65/128 BM128); chat64 gen4
   token IDs + IRIS_DUMP_DECODE_LOGITS bitwise; base model fused vs NO_FUSE bit-identical canary.
3. Side pregate fixed binary full T list internal consistency strict {2,5,8} INFO rest (not bug detector).
4. Engine KL gate logs/phaseq/phaseq_engine_gate.py side vs base thresholds above; record new observed
   vs superseded old; base pregate/OOB/D3A_GATES_ALL/TEXT_SPEC_GATE; default base unchanged.
5. Perf: 4-pair alternating chat64 side-fixed fused vs NO_FUSE (fused faster) and side-fixed vs base
   comparable to Rev14.21 +10.98% protocol; record; side opt-in no default promotion.
PASS keep candidate/result docs commit; FAIL full revert candidate+investigate; docs/PROGRESS sync.


### Rev14.30 result — gate/up side activation fix: PASS (keep side model opt-in)

- Candidate: add_rmsnorm_quant_q4 binding6 yn[] writes exact normalized f32 y; 7-binding pipeline;
  fused dispatch binds b_tmp2; gate/up apply_side act_x=(fuse&&gate_need4)?b_tmp2:b_tmp; debug
  IRIS_NO_FUSE_ATTN_MLP=1 with startup log/NORM/ENVIRONMENT. Base model unchanged.
- Exactness: scripts/d3_gate_side_act_fix.sh + logs/d3_side_act_fix_results.json PASS — side default
  fused vs IRIS_NO_FUSE_ATTN_MLP=1: all T {2,5,8,17,33,64,65,128} batch/seq f32 logits and 768 KV
  files bitwise identical; chat64 gen4 token IDs equal; markers correct; base fused-vs-unfused canary
  PASS (768 KV/logits bitwise). Side pregate full T strict 2/5/8/rest INFO PASS logits+kvbit0.
  Base pregate PASS, D3A_GATES_ALL PASS, OOB PASS, TEXT_SPEC_GATE PASS.
- Engine KL gate logs/phaseq/engine_kl_gate.json PASS unchanged thresholds: T5 delta **0.834248**
  (>=0.25634), long **0.927337** (>=0.23714; was 0.6892 under bug), top64 **0.387897** (>=0.08643;
  was 0.2976), top1 deltas +0.20/+0.0898/+10.248 all non-decrease. Old under-bug JSON preserved
  engine_kl_gate_before_sidefix.json (superseded).
- Perf snapshot rerun with all 12 alternating runs logged (logs/sidefix_pair_perf.log via committed scripts/d3_sidefix_pair_perf.py, clean idle, tokens identical):
  base med 2.880s, side fixed-fused 3.225s (ratio **1.120** / +12.0%), NO_FUSE 3.230s (ratio 1.122),
  nofuse/fused 1.002 (fused nominally faster). Earlier 4-pair run: base2.950/fused3.215(+9.0%)/nofuse3.240
  (ratio 1.090/1.098/1.008); overhead range 9.0-12.0% vs pre-fix +10.98%; tokens identical 1 unique each.
  Side model remains opt-in separate file; no default change.
- Implementation deviations recorded: (a) prereg planned startup selftest; bitwise fused-vs-unfused
  coverage is provided by the named exactness gate across all T/decodings (768 KV files + 16 pregate
  f32 logits sets; stronger than a small synthetic selftest); (b) prereg planned chat64 decode logits
  bitwise via IRIS_DUMP_DECODE_LOGITS, which exists only in chat-user mode, not --tokens; named gate
  covers bitwise sequential T1 f32 logits via pregate seq_T all T plus chat64 gen4 token ID equality
  (side default vs NO_FUSE), named gate run PASS before final script rc-symmetry edits; those rc checks
  (bdef/bnofuse pregate rc==0) postdate the logged run and were verified against saved logs/side_act_*.rc
  and side_act_dec_*.rc (all 8 rc=0) and against logs/d3_side_act_fix_results.json (bad0/miss0/kv768/
  logits16/tok_eq/marker/base_canary; JSON/summary are from the post-edit 06:14-06:21 rerun, both PASS;
  original named-gate PASS evidence = logs/gate_*_sidefix.log 05:16-05:31); committed scripts/d3_sidefix_pair_perf.py run order/output format matches the logged
  12 runs; medians 2.880/3.225/3.230 and ratios 1.120/1.122/1.002 recomputed from the log match exactly;
  script finalized after the logged run (live perf run non-replayable by nature). (c) frozen 6-binding add_rmsnorm shadows
  (shaders_bm64_baseline/shaders_rev1422) must never be paired with the rebuilt 7-binding binary; fresh
  snapshots required for future comparisons.


### Rev14.30 base benchmark parity check
- Fresh full scripts/d3_bench_perf.sh on accc3de (logs/bench_perf_rev1430.log, clean idle):
  CHAT_MEDIAN base **20.17 t/s** (19.67/20.17/20.17) vs prior 20.00; P128_MEDIAN base **22.34 t/s**
  (new_code22.34, json22.38, story22.38, edit21.69, notes22.07) vs prior 22.34 — no base regression
  from 7-binding add_rmsnorm_quant_q4 extra yn write. Spec: chat18.90 (0.937), P128 19.60 (0.877;
  notes1.049 PASS only) — DFlash low-tau/verify issue unchanged.


### Rev14.31 trace-only DFlash selector diagnostics
- Approved by GLM iris-critic. Diagnostic-only, default off; no speculation/verify behavior changes.
- src/main.cpp only: env IRIS_DFLASH_SPEC_TRACE (env_on; unset/empty/first-char-0 off) emits one stderr line per cycle
  immediately after hist[]++ in both SPEC_STATS spec loops (text/chat + tokens/--gen):
  `SEL_TRACE cycle=%d accepted=%d drafted=%d nmax=%d forced=%d c_draft_ms=%.3f c_verify_ms=%.3f c_total_ms=%.3f`
  with cycle=cycles-1, accepted=accepted_drafts.size(), drafted=m, effective nmax clamp, forced=use_forced (tokens loop), c_* from c0/c1/c2; MULTI_FILE third spec loop excluded.
- scripts/d3_gate_sel_trace_check.sh standalone (not joined d3_gate_all): direct paired trace-off/on cases mirroring staged gate
  (tok_new/tok_story/n0/p50/p99/force/det/text/txt1/cycles0/nmax clamp probe) asserts token/OUTPUT equality, deterministic SPEC_STATS equality,
  contiguous cycles, accepted/drafted sums, drafted<=nmax, forced flags, per-run timing sum tolerance<=0.5ms, trace-off zero lines.
  Result: SEL_TRACE_CHECK PASS (12 cases + nmax probe max=7). d3_gate_staged_spec.sh PASS (scrubbed). Build PASS.
- NORM/scrub: IRIS_DFLASH_SPEC_TRACE added to four perf NORM lists; env-u to staged/equiv5/force/pmin_det/text_spec; BASE_ENV tiled_fallback; docs/ENVIRONMENT line (env_on first-char0 note).
- Baseline trace data (batch spec-on default, nmax4) in logs/rev1431_traces_*.log under idle; provenance shas recorded below; trace logs not perf baselines.

- Trace data SHA256/12 (provenance:
  chat64 e0ccf81ef7ae8 (16/16), p128 new_code dd866de70929 (39/39), json_list d8efd6f7ca9e (61/61),
  story e855aa1121af (76/76), edit_code 49b110dd55c2 (34/34), notes_to_json 981df7fb66b6 (31/31),
  text n16 9cfac0796e72 (3/3), text n64 588ddab07102 (22/22)); TRACE_DATA PASS all sums/counts.
- d3_gate_tiled_fallback.sh rerun after scrub edit: pregate/cross-arm bitwise PASS, but TF_LOG default/hybrid/row FAIL on
  pre-existing BM64 counter expectations (`tiled_pf=0`, `rowmajor_base=0`, `tiled_scalar=1932`, `rowmajor_bm64=338`);
  unrelated to trace instrumentation; durable gate counter refresh deferred to a reviewed script fix.


### Rev14.32 adaptive staged selector prereg — DEFERRED (unapproved)
- Evidence from same-window paired traces logs/rev1431_pair_{batch,staged}_<tag>.log (8 configs, 282 cycles, identical acceptance sequences):
  staged verify wins at accepted<=1 (acc0 ratio 1.92x, acc1 1.28x), loses at >=2 (acc2 0.96x, acc3 0.72x, acc4 0.58x);
  strictly causal formula `staged iff previous 3 cycles all accepted<=1` replays overall cycle-time gain 1.0944x
  (P128 1.1037x; per-config gains chat1.000, new1.0125, json1.1519, story1.2042, edit1.001, notes1.000,
  text_n16 1.000, text_n64 1.0744); replay is motivation only, not a promotion gate.
- Formally preregistered design candidate: opt-in IRIS_DFLASH_STAGED_VERIFY=auto, strict parse (unset/""/0/1/auto),
  accept_hist policy in both spec loops, SEL_TRACE staged field, STAGED_AUTO_SUMMARY, exactness gates with
  formula oracle, holdout prompts, trace provenance manifests.
- Status: 26 GLM iris-critic review rounds, final verdict still CHANGES_REQUIRED on specification wording/pins
  (no P0 blocking; no source code written, no default change). Deferred to avoid an unbounded prereg refinement loop;
  repo remains clean default batch behavior; opt-in staged (=1) unchanged. Next candidate work should prefer smaller
  independently-reviewed fixes or another approved batch.


### Rev14.33 d3_gate_tiled_fallback BM64 counter assertions (gate fix)
- Fixed stale pre-BM64 TF_LOG assertions in scripts/d3_gate_tiled_fallback.sh: parse q4 counters into dict, require counters_version=2,
  independent lookups for tiled_bm64/rowmajor_bm64 and chat bm128==0 policy (BM64 default; future BM128 re-enable intentionally fails TF_LOG),
  tiled all-zero checks include tiled_bm64 for fallback/row; unchanged pregate T2/5/8 bitwise, cross-arm equivalence, tokens, layout, selftest, fallback rewrite.
- Validation: bash -n; rebuilt binary sha 2a662ad7...; full gate under with_idle (entry-active verified, timeout -k 30 1200):
  logs/tiled_fallback_rev1431_fix.log D3_TILED_FALLBACK_SUMMARY PASS, RC=0, services restored active. No source/shader/default/env behavior change.

- Post-fix health check: full scripts/d3_gate_all.sh under with_idle PASS (D3A_GATES_ALL PASS, FORCE_SUMMARY PASS, PMIN identity PASS,
  DETERMINISM3 PASS kv_files 58, RC=0, services restored active; logs/d3_gate_all_rev1433.log).

- Rev14.33 gate coverage: scripts/d3_gate_oob.sh PASS (D3_OOB_REGRESSION PASS T=129 + MAX_T=512 draft inject, rc0) and
  scripts/d3_text_spec_gate.sh PASS (TEXT_SPEC_GATE PASS out_equal=True, rc0), both under one with_idle window; services restored active.

### Fresh head-to-head measurement (Rev14.33 code, clean idle window, 2026-12-25)
- Iris base code on HEAD 9bf84dc/5dea660, clean idle (prod-llm/embed stopped; logs/fresh_compare/iris_results.json + iris_rest_results.json):
  - Prefill: 4490-token prompt, median prefill_ms 9192.22, **488.46 t/s**.
  - Decode chat64-style prompt gen24: median **20.17 t/s** (20.17/19.51/20.17).
  - P128 fixed prompts gen128 per-prompt medians: 22.34, 23.02, 22.30, 21.62, 22.07; suite median **22.30 t/s**.
- llama.cpp UD-Q4_K_XL no-draft fresh same idle window (scripts/bench_server.py, logs/fresh_compare/llama.json + llama_rest.json):
  - Prompt reading 4096 tokens: **875.89 t/s**.
  - Fixed 5 prompts gen128 per-prompt medians: 21.59, 21.59, 21.61, 21.53, 21.57; suite median **21.59 t/s**.
- Comparison: decode P128 Iris **22.30 vs 21.59 t/s = 1.033x (+3.3%)**, per-prompt ratios 1.035/1.066/1.032/1.004/1.023;
  chat64 Iris 20.17 vs prior llama ~21.4 (~0.942x); prompt prefill Iris **488.46 vs 875.89 t/s = 0.558x (llama ~1.79x faster)**.
  Services restored active; no source changes.

## Where we are (2026-12-25 status snapshot)

### Current code state
- HEAD: `978d8cc` (docs fresh measurement); prior feature commits:
  - Rev14.30 (`accc3de`): gate/up side-plane activation fix (fused add_rmsnorm_quant_q4 exact pre-FF norm via binding 6; side model now correct, KL improved, opt-in unchanged, +12.0% side overhead).
  - Rev14.31 (`2dcb707`, `1b8205e`): trace-only `IRIS_DFLASH_SPEC_TRACE` per-cycle `SEL_TRACE` diagnostics in both spec loops + `scripts/d3_gate_sel_trace_check.sh`; default-off, no speculation behavior change; baseline trace data validated (`TRACE_DATA PASS`).
  - Rev14.33 (`d0deb0b`, `861df17`, `5dea660`, `9bf84dc`): fixed stale `d3_gate_tiled_fallback.sh` BM64 counter assertions; full `d3_gate_all.sh` PASS; `d3_gate_oob.sh` PASS; `d3_text_spec_gate.sh` PASS; `docs/ENVIRONMENT.md` expanded with current model/DFlash/debug controls.
- Base default unchanged: `models/iris/nemotron-q4.iris`; tiled Q4 hybrid layout default; BM64 prefill dispatch `tin 17..64`; DFlash spec remains opt-in (`IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1`).

### Fresh measurement (clean idle window, 2026-12-25)
- Iris base code: 4490-token prompt prefill **488.46 t/s** (median prefill_ms 9192.22); chat64-style gen24 **20.17 t/s**; P128 5 fixed prompts gen128 per-prompt medians 22.34/23.02/22.30/21.62/22.07, suite median **22.30 t/s**.
- llama.cpp UD-Q4_K_XL no-draft fresh same window: prompt reading 4096 tokens **875.89 t/s**; fixed 5 prompts gen128 medians 21.59/21.59/21.61/21.53/21.57, suite median **21.59 t/s**.
- Result: decode P128 **1.033x faster than llama.cpp** (+3.3%; per-prompt 1.035/1.066/1.032/1.004/1.023); chat ~0.942x; prompt prefill **0.558x** (llama ~1.79x faster). Raw logs: `logs/fresh_compare/`.
- DFlash spec remains slower than batch on typical mix (Rev14.30 full bench: chat18.90 0.937, P12819.60 0.877; only notes_to_json 1.049 PASS); adaptive staged selector deferred (see below).

### Prefill profiling finding (why prefill lags)
- `IRIS_PROFILE=1` profile of 4490-token prompt (`logs/profile_prefill_4096.err`):
  - `matmul_q4_wmma` (BM128) 4827.012 ms = **55.4%** (n=3049)
  - `fa2_d512` 1959.268 ms = **22.5%**; `fa2_d256` 634.126 ms = **7.3%**
  - `rmsnorm` 364.608 ms = 4.2%; `gelu_mul_quant_q4` 249.410 ms = 2.9%; `matmul_f32_tiled` 166.821 ms = 1.9%; `add_inplace` 139.898 ms = 1.6%; `add_rmsnorm_quant_q4` 130.939 ms = 1.5%.
- 512-word profile (`logs/profile_prefill_512.err`): `matmul_q4_wmma` 693.862 ms = **70.9%**, rmsnorm 5.4%, fa2_d256 4.6%, matmul_f32_tiled 4.5%.
- Production prefill uses BM128 (`tin>64`); BM64 is only dispatched for `tin 17..64`. Attention (FA2) is the second largest at long context (~30% combined).

### Planned next optimization (not yet implemented / no code changes)
- Candidate Rev14.34: opt-in experiment `IRIS_USE_Q4_BM64_ALL=1` extending existing bit-exact `matmul_q4_wmma64` (BM64) tiled dispatch to `tin>64` (and testing large-production prefill sizes 450/512/426); default off; perf diagnostic only (no default promotion in that rev).
- Prereg went through 5 GLM critic rounds and is still `CHANGES_REQUIRED` (no code written). Remaining fixes to collect before freezing:
  1. fixtures must be passed as contents: `--tokens "$(cat logs/bm64all_426.txt)"` (path string is parsed as token digits);
  2. dispatch-flip counter assertions scoped to tiled fields (`tiled_bm128`/`tiled_bm64`), since rowmajor stays BM128 in both arms;
  3. gate-level fixture sha fail-fast, test-suite registration decision, ENVIRONMENT primary line for new knob, bitwise accumulation rationale.
- Also deferred: Rev14.32/14.34 adaptive staged/batch selector (`auto`) prereg (many specification wording rounds; offline replay evidence: causal `staged iff previous 3 accepted<=1` predicts 1.0944x cycle-time / 1.1037x P128, gains concentrated in json/story; no code landed; default batch); side-plane A0 coalesced decode; BN128 re-prereg.
- Prefill plan/candidates beyond BM64_ALL: reduce rowmajor/BM128 cost; optimize FA2 d512 (22.5%) / d256 (7.3%) or attention scheduling; reduce rmsnorm/add overhead (~10% combined).
