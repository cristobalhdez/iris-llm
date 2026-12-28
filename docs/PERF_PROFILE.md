# Batch 0 Profile, Microbenchmarks & 4-bit Quality Sweep (rev 2)

Date: 2026-12-22/23, target-host (clean windows; prod-llm + prod-embed paused).
Rev 2 fixes arithmetic/accounting flagged in the Batch 0 review: decode pass accounting (n_predict=4
runs 3 decode forwards, not 4), exact IRIS streamed bytes from the actual file header, consistent
bits/param definitions (fixed extras excluded), matmul_f32 decode share (T=1 profile), and
extension/feature enabling bugs fixed in vk.cpp.

## 0. Exact model byte accounting (our IRIS file, parsed header)

- On-disk IRIS file: 665 tensors (344 Q8_0 + 321 F32), total 8.012 GB on disk.
- GPU buffers (Q8 blocks unpacked to 36 B from 34 B at load; F32 unchanged): **8.477 GB** total
  (matches "loaded 665 weight tensors, 7.89 GiB GPU-visible").
  - layers (blk.*): 4.441 GB GPU (3.947 B Q8 params x 1.125 B/param) -> streamed per token
  - token_embd.weight (= tied lm_head): 0.755 GB GPU (0.671 B params) -> streamed per token
  - per_layer_model_projection (F32 in IRIS, 27.5 M params): 0.110 GB -> streamed per token
    (can be BF16/lossless later: 0.055 GB)
  - norms/rope_freqs F32: ~0.000 GB
  - **per_layer_token_embd (PLE gather-only): 3.171 GB GPU (2.819 B params) -> NOT streamed**
    (only 42 x 256 values/token read via gather; excluded from decode byte budget).
- **Streamed GPU bytes / decode token = 5.306 GB** (layers 4.441 + token_embd 0.755 + proj 0.110).
- **Streamed quantized params = 4.616 B** (3.947 B layers + 0.671 B tied lm_head);
  fixed streamed extras = 0.110 GB (proj F32 + norms).  (GGUF Q8_0 uses 34 B/32 = 1.0625 B/param;
  llama.cpp Q8_0 streams 4.99 GB/token including 0.057 GB extras.)

## 1. Microbenchmarks (`build/iris-bench`, logs/iris_bench_micro.log)

Device: AMD Radeon 780M (RADV PHOENIX), int_dot=1, coopmat=1 (features re-enabled via
VkPhysicalDeviceVulkan13Features after Batch 0 review fix).

| Test | Result (median) | Notes |
|---|---|---|
| DRAM read (1 GiB uint4 stream, grid 2048x256) | **80.30 GB/s** | runs 74.67 (cold), 80.38, 80.30, 81.24, 79.81; 89.6 GB/s theoretical DDR5-5600 -> ~90% achievable. |
| int8 dot4 peak (`dotPacked4x8EXT`, 8 chains) | **6105 GMAC/s** | runs 5.33 -> 6.64 T (monotone ramp: only 1 warmup; simple latency-limited loop, self-dependent operands -> treat as rough lower bound; best 6.64 T; re-measure GEMM-like shapes + coopmat in Batch 1). |
| fp32 FMA peak | **5.73 TFLOP/s** | loop FMA; clock assumptions unverified (no clock read) -> use as empirical. |

Cooperative matrix enumeration (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR): 14 configs,
all 16x16x16. VkComponentTypeKHR: 0=F16, 1=F32, 3=SINT8, 5=SINT32, 7=UINT8, 9=UINT32:
- UINT8 x UINT8 -> UINT32 / SINT32 (sat / non-sat)
- mixed: UINT8 x SINT8, SINT8 x UINT8, SINT8 x SINT8 -> UINT32 / SINT32 (sat / non-sat)
- F16 x F16 -> F16 or F32 accum.
=> int8 WMMA (UINT8 weights x SINT8 activations) usable for Q4/Q8 prefill; throughput TBD Batch 1.

## 2. Engine profile (`IRIS_PROFILE=1`)

### 2a. Prompt + decode run (logs/profile_test.log): 61-token prompt, n_predict=4 = 1 prefill
pass + 3 decode forwards + 4 lm_head matvecs. Total kernel timestamps 2133.9 ms:

| Op | ms | % | n | notes |
|---|---|---|---|---|
| matmul_q8t | 1757.0 | 82.3 | 342 | all prefill GEMMs (T=61) |
| matmul_q8 | 212.1 | 9.9 | 1030 | 3 decode forwards x 342 + 4 lm_head matvecs |
| matmul_f32 | 96.8 | 4.5 | 4 | BF16/F32 per_layer_model_proj: 1 prefill call (~95 ms; T=61) + 3 decode calls (~1.5 ms each, from T=1 profile) |
| quantize_q8 | 20.0 | 0.9 | 1372 | includes prefill + decode activation quant |
| attn_scores | 18.8 | 0.9 | 168 | short prompt; grows with seq |
| rmsnorm | 12.2 | 0.6 | 1208 | |
| attn_value | 6.7 | 0.3 | 168 | |
| gelu_mul | 4.1 | 0.2 | 168 | |
| other | < 5 total | | | |

Decode pass arithmetic: gen_ms 236.45 ms covers **3** decode forwards (the 4th sampled token has
no forward). Per pass = **78.8 ms** -> 3.947+0.671 params x 1.125 + 0.110 = 5.306 GB / 78.8 ms =
**67.3 GB/s** (12.7 t/s steady-state equivalent; sustained 512-token bench = 83 ms/pass = 63.9 GB/s
= 12.0 t/s — the n_predict=4 "16.9 t/s" figure was 4 outputs over 3 passes, not a physics gap).

### 2b. Cold T=1 forward+lm_head (`IRIS_PROFILE=1 --tokens 2 --logits-out`, logs):
total 115.68 ms (first GPU work after idle; clocks not fully ramped; ~50 GB/s effective):

| Op | ms | % | n | notes |
|---|---|---|---|---|
| matmul_q8 | 105.40 | 91.1 | 343 | 342 layer matmuls + 1 lm_head |
| rmsnorm | 3.79 | 3.3 | 302 | ~12.5 us/dispatch latency-dominated |
| attn_scores | 2.75 | 2.4 | 42 | seq=1; pure dispatch latency (~65 us x42) |
| matmul_f32 | 1.51 | 1.3 | 1 | per_layer_model_proj (decode: ~1.5 ms/token) |
| quantize_q8 | 1.25 | 1.1 | 343 | one per matmul call (hoisting will cut ~50%) |
| other | ~0.95 | 0.8 | | f32_to_f16 0.38, add 0.12, gelu 0.19, softmax 0.10, ple 0.13, rope/scale/softcap/embed tiny |

Implications:
- Prefill: matmul_q8t ~89% of prefill time; matmul_f32 ~5%; rest negligible at short prompt.
- Decode: matmuls are 91%; non-matmul dispatch latency ~10 ms per pass (~12%) is a real secondary
  target (fuse/trim tiny per-layer ops: rmsnorm 3.8 ms, attn_scores 2.75 ms, quantize 1.25 ms,
  matmul_f32 1.5 ms) alongside GEMM bandwidth.
- Decode bandwidth vs ceiling: sustained 64-67 GB/s vs measured 80.3 GB/s read ceiling and
  llama.cpp's 78.8 GB/s on Q8 (98% of ceiling). With current 36 B/block layout (5.306 GB/token),
  cap at 80.3 GB/s = 15.1 t/s. Compact 34 B/block + BF16 proj -> 4.962 GB/token -> cap 16.2 t/s
  (llama 34B Q8 = 4.99 GB -> 16.1 cap at 80.3; llama measured 15.8). Q8 decode target = beat 15.8
  where ceiling allows (stretch 16.0-16.2).
- Q4 budgets at measured 80.3 GB/s (streamed quantized 4.616 B params + 0.110 GB extras; in
  parentheses with proj compressed to BF16: 0.056 GB extras):
  * 4.25 bits: 2.563 GB (2.508) -> 31.9 ms (31.2) -> **31.4 t/s (32.0)**
  * 4.125 bits: 2.490 GB (2.436) -> 31.0 ms (30.3) -> **32.2 t/s (33.0)**
  * 4.0 bits: 2.418 GB (2.363) -> 30.1 ms (29.4) -> **33.2 t/s (34.0)**
  llama Q4 baseline runs 74 GB/s (92% of ceiling) with 3.46 GB/token; Q4 decode target 32.1 t/s
  requires ~<=4.1-4.2 bits + ~95-100% ceiling (or drafting fallback).

## 3. Offline 4-bit quality sweep (Batch 0B, logs/q4sweep/)

llama-quantize from Q8_0 GGUF (--allow-requantize) then llama-perplexity --kl-divergence-base
baselines/quality/q8_logits.bin (100 chunks x 512; baseline protocol). Column "bpb" = script
accounting: GGUF bytes of blk.* + token_embd + per_layer_model_proj / their params (printed as
streamed bpb; includes ~0.05 GB fixed extras & small unused shared-KV tensors, so comparable
within this table; UD row from earlier baseline file: quantized streamed bytes 3.402 GB over
4.616 B params = **5.90 bits** excluding fixed extras, or 5.89 as printed including them).

| Format | bpb (script) | Mean KLD | Same top p | PPL(Q) | PPL(Q)-base |
|---|---|---|---|---|---|
| Q4_0 | 4.77 | 0.5815 | 71.2% | 136.90 | 35.86 |
| Q4_1 | 5.19 | 0.5295 | 73.0% | 126.51 | 25.47 |
| Q4_K_S | 4.80 | 0.4021 | 76.5% | 115.69 | 14.65 |
| Q4_K_M | 5.02 | 0.3754 | 77.1% | 122.30 | 21.26 |
| Q5_K_M | 5.74 | 0.1094 | 87.2% | 117.46 | 16.42 |
| Q6_K | 6.50 | 0.0366 | 92.7% | 117.66 | 16.62 |
| UD-Q4_K_XL (target, existing) | 5.89 | **0.0249** | **94.4%** | 118.85 | 17.81 |

Key finding: uniform static quants need ~6.5-7+ bits to approach UD-Q4_K_XL quality; far from
our ~4.1-4.2 bit budget. UD-Q4_K_XL's quality comes from dynamic per-tensor precision allocation
+ importance-matrix calibration. Batch 0B-2 (imatrix + --target-bpw dynamic allocator, BF16 source
if feasible) must find what is reachable at ~4.1-4.3 bits; decides kernel-only feasibility vs
DFlash drafting fallback.

## 4. Plan adjustments after Batch 0
- Q8 decode: parity/slight win target (measured-BW ceiling ~16.0-16.2 t/s with compact 34B
  layout + BF16 proj; llama 15.8 at 98% ceiling).
- Q4 decode: 32.1 t/s requires <= ~4.1-4.2 bits avg + ~95-100% measured ceiling; quality/format
  is the gating risk -> Batch 0B-2 escalated.
- Coop-matrix int8 available -> Batch 1 starts with coopmat-vs-dot4 GEMM-shape microbench.
- Batch 1 adds BF16 proj matmul optimization; Batch 3 adds decode layout compaction (34 B/block,
  proj BF16) + tiny-op fusion/dispatch overhead (~9 ms/pass measured at T=1).

## 5. Batch 0B-2: imatrix + dynamic allocation quality sweep (logs/q4sweep2_run.log)

Calibration: 1 MiB wikitext-2 train slice (llama-imatrix, -c 512, --chunks 100, Vulkan, 2.5 min);
quantized from Q8_0 GGUF (--allow-requantize) with --imatrix; same 100-chunk KL protocol.

| Variant | stream_gb | streamed bpb | Mean KLD | Same top p | PPL(Q) |
|---|---|---|---|---|---|
| Q4_K_M + imatrix | 2.949 | 5.05 | 0.1515 | 85.1% | 115.26 |
| IQ4_XS + imatrix | 2.685 | 4.60 | 0.1769 | 83.7% | 114.50 |
| target-bpw 4.4 + imatrix | 2.869 | 4.91 | 0.1066 | 87.9% | 117.60 |
| target-bpw 4.2 + imatrix | 2.681 | 4.59 | 0.1485 | 85.3% | 121.03 |
| (reference) UD-Q4_K_XL | 3.459 | 5.90 (quant only) | 0.0249 | 94.4% | 118.85 |

Imatrix cuts KLD ~2.5x at fixed type (Q4_K_M 0.375 -> 0.152). Best at <=4.9 bits is KLD 0.107
(~4.3x the UD target). Go/no-go: matching UD's 0.0249 at <=4.1-4.2 bits (needed for 32.1 t/s
decode at the measured 80-81.5 GB/s ceiling) is not achievable with standard block quants +
imatrix/target-bpw; needs a user decision between DFlash drafting (best quality-preserving path
to 1.5x effective decode), research-grade quant (GPTQ/Hadamard/optimal allocation), or revising
the no-draft decode target.

## 6. Batch 1 interim: tiled GEMMs (matmul_q8_tiled, matmul_f32_tiled)

- New `matmul_q8_tiled.comp`: BM=128 tokens x BN=32 outputs, KB=4 blocks, 256 threads, shared
  row stride 37 words (bank-conflict-free), signed int8 dot4 (`OpSDot`), sequential block order
  per (token,output) (matches ggml CPU better), skip padded token groups.
- New `matmul_f32_tiled.comp`: same tiling for the per_layer_model_proj (bf16-rounded X, f32 W,
  shared stride 33 floats, vectorized vec4 global loads); replaces naive 256-thread tree kernel.
- Tests (clean window): gate KL T=5 **0.003793** (was 0.005722; top1 5/5, maxKL 0.00753);
  determinism identical logits across runs.
- Prefill speed: 61-tok prompt **31.2 -> 171.9 t/s** (354 ms); 136-tok **30.0 -> 193.3 t/s**
  (703 ms, 2 chunks); 4096-tok prompt reading **22.8 -> 66.3 t/s** (61.7 s; attention kernels
  naive O(seq) now dominate long context).
- Profile history (61-tok prefill + 1 decode): shipped v1 tiled GEMM measured 186.5 ms in the
  61-token profile (1.29 T useful MAC/s; ~1.35 T including 64-token padded work); v2
  (scale-in-shared) was 218.6 ms and v3 (register prefetch) 227.9 ms -> reverted to v1. Latest
  shipped v1 + matmul_f32_tiled: prefill 354.7 ms for 61 tok (172 t/s) / 703 ms for 136 tok
  (193 t/s); matmul_f32_tiled 7.0 ms (was 84 ms, 12x faster); matmul_q8 decode 77 ms for 1
  forward + 2 lm_heads (~78 GB/s short burst); quantize 26 ms 6.6%, attn_scores 20 ms 5.3%
  (scales with seq; biggest long-context issue; 4096-tok prompt reading 66.3 t/s), rmsnorm 11 ms.
  Note: tiled and fallback f32/Q8 paths are not bit-identical (accumulation order differs); dump
  comparisons must pin the shape->path mapping. All real OUT shapes are multiples of 32 so the
  partial-OUT guard path is untested (add synthetic check).
- Kernel efficiency still low: matmul_q8_tiled ~1.35 T useful MAC/s vs measured dot4 6.26 T /
  coop8 7.48 T (peak loop tests; coop8 16x16x16 uint8 x int8 -> int32 exposed & compiles with
  glslc at vulkan1.3). Remaining overhead: shared-memory load/instruction mix, occupancy (80
  VGPRs, ~2 WGs/CU), barriers; prefetch variant regressed (higher VGPR); scale-in-shared variant
  regressed (extra LDS loads). Next: tune tile/thread map/vector LDS and evaluate coopmat GEMM.

### Batch 0B-3 addendum (stronger calibration, 300 chunks x 512 full wikitext train)

| Variant | stream bpb | Mean KLD | Same top p |
|---|---|---|---|
| Q4_K_M + imatrix2 | 5.05 | 0.1508 | 85.3% |
| target-bpw 4.6 + imatrix2 | 4.59 | 0.1443 | 85.5% |
| target-bpw 4.4 + imatrix2 | 4.91 | 0.1049 | 88.1% |
vs sweep2 (100 chunks): 0.1515 / (tb46 n/a) / 0.1066 -> larger calibration barely moves KLD;
quality gap to UD-Q4_K_XL (0.0249) is the algorithm (asymmetric scale+min, precision allocation),
not calibration size (logs/q4sweep3_run.log).

### Subgroup / feature probe (after Revision 3)
- subgroup sizes 32-64, subgroupSizeControl+computeFullSubgroups enabled; coopmat int8 peak:
  wave64 7.58 T MAC/s (grid 1024, local_size 64), wave32 required 7.77 T MAC/s (grid 2048,
  local_size 32, require full subgroups) -> +2.5%.
- bufferDeviceAddress=true, shaderInt64=true, maxPushConstantsSize=256.
- per_layer_model_proj BF16: 27,525,120 values, range 1.29e-9..0.379; FP16 roundtrip mismatches
  4,723 (0.017%, all ~1e-6 subnormal range). BF16 storage is bit-exact (55 MB vs 110 MB F32).

### Batch 2 start: strict attention-window bounds (bit-identical)
- attn_scores: loop kv in [lo, min(qpos+1,seq_kv)) only; softmax: extended PC (NH,pos0,sliding),
  residue-aligned start preserves exact summation partition; attn_value: extended PC, kv bounds.
- Gate KL identical 0.00379278 (top1 5/5); prefill 61tok 179.0 t/s, 136tok 193.6 t/s;
  4096-tok prompt reading 66.3 -> 70.8 t/s (57.85 s). Scalar attention kernels remain ~22 G MAC/s
  at long seq (~35 s of the 4096 run) -> WMMA FA2 kernel next.

## 7. Batch 2: FA2 WMMA F16 prefill attention (implemented)

- New `fa2_common.glsl` + `fa2_d256.comp`/`fa2_d512.comp` (glslc -I include), integrated for T>1
  prefill (decode T=1 still uses scalar path). Design: WG=128 threads (4 wave32 subgroups,
  requiredSubgroupSize=32 + REQUIRE_FULL_SUBGROUPS), M=16 tile = 4 GQA heads x 4 query tokens
  (per KV head), split D across 4 waves (D256: D_sub=64, D512: D_sub=128); Q in LDS with padded
  row stride 264/520 f16; K/V share one LDS buffer sequentially per block; f16vec4 vectorized
  global<->LDS copies; S partials reduced via 4x256 f32 LDS; two-pass softmax (pass1 row max,
  pass2 exp/P f16 + PV into persistent f32 coopmat accumulators, final divide by row sum);
  strict causal/sliding bounds + GQA/shared bounds per tile.
- Layout semantics verified standalone (coop16 tests): f16vec4 shared pointer to coopMatLoad uses
  stride/index in f16vec4 units; RowMajor A / ColumnMajor B / RowMajor B / store all validated
  (max err 4.3e-6); required-subgroup-32 pipelines work.
- Shader stats: fa2_d512 LDS 38912 B, 0 spills (VGPR/SGPR), scratch 0, Subgroups/SIMD 2;
  fa2_d256 LDS 22528 B, 0 spills, Subgroups/SIMD 4.
- Correctness: determinism identical logits; parity switch `IRIS_REF_ATTN=1` reproduces old
  scalar attention (gate meanKL 0.00379278 exact). Fast-tier (FA2) vs CPU ref T=5:
  meanKL 0.00543136, maxKL 0.0119844, top1 5/5, top5 5/5 (expected FP16 attention shift, near
  llama Vulkan-vs-CPU envelope ~0.005). FA2 vs old-ref on natural 100-token sequence:
  meanKL 0.00430 (ref||FA2 0.00491), top1 98/100. Sliding boundary >512 test (562-token prompt,
  final chunk): attn_out_0 rel 2.7e-4 (sliding layer), attn_out_5 2.4e-3 (full), l_out_41 1.8e-2,
  result_norm 4.2e-2 (quant-flip amplification; no boundary error).
- Performance: 61-tok prefill 184.6 t/s (was 179.0), 136-tok 217.5 t/s (was 193.6);
  4096-token prompt reading **265.9 t/s** (15.40 s; was 70.8 t/s / 57.9 s, v0.1 22.8 t/s).
  Profile on 562-token prompt (kernel total 1717 ms): matmul_q8_tiled 1267.8 ms (73.8%),
  quantize_q8 174.7 (10.2%), fa2_d256 63.0 (3.7%), rmsnorm 60.3 (3.5%), fa2_d512 39.5 (2.3%),
  gelu_mul 38.0 (2.2%), matmul_f32_tiled 26.6 (1.5%), add_inplace 22.4 (1.3%).
  Next Batch 2 step: Q8 block32 WMMA GEMM (2x2/2x4 C-tile per wave) since matmul_q8_tiled is now
  ~74% of prefill; quantize/rmsnorm/gelu fusion/optimization follow.

## 8. Batch 2b: quantize_q8 rewrite + hoisting + T=4096 profiles

- quantize_q8 rewritten wave32 zero-LDS: 8 lanes/32-block (4 blocks per wave), vec4 loads,
  subgroupClusteredMax(m4,8), one fp64 div pair per block broadcast via subgroupShuffle, f32
  multiplies (validated bit-identical vs prior mul_rn: parity gate 0.00379278 exact; FA2 gate
  0.00543136 exact), output layout unchanged (9 words/block). Grid changed to ceil(blocks/4)
  workgroups (local_size 32). Hoisted quantize calls in model.cpp: attn_norm quantized once for
  q/k/v; pre_ff_norm once for gate/up (dispatches 342 -> ~? per layer; 562-prompt n 1711 -> 1261).
- Profile 562 tokens (win_test): quantize_q8 174.7 -> 56.0 (mul_rn) -> 34.1 ms (f32 mul), total
  kernel 1717 -> 1601 ms; prefill 313.8 t/s.
- T=4096 profile before: kernel 14006 ms (matmul_q8_tiled 8416 60.1%, fa2_d512 2538 18.1%,
  quantize q8 1217 8.7%, fa2_d256 726 5.2%, rmsnorm 416, gelu_mul 267, add 168, f32_tiled 146);
  timing 265.1 t/s (15.45 s).
- T=4096 profile after: kernel 13480 ms, timing **276.5 t/s (14.81 s)**; matmul_q8_tiled 8757
  (65.0%), fa2_d512 2637 (19.6%), fa2_d256 715 (5.3%), rmsnorm 416 (3.1%), gelu_mul 288 (2.1%),
  quantize_q8 240 (1.8%), add_inplace 168 (1.2%), matmul_f32_tiled 146 (1.1%).
  Conclusions: Q8 WMMA GEMM is next (needs ~4x); FA2 total attention 3.35 s needs Bc32/M-tile
  scaling; rmsnorm/gelu/add/f32 (~1.0 s) need fusion/rewrite.

## 9. Batch 2c-1: MAX_T=512 + m-tiling (critic reviewed AGREE)

- MAX_T 128 -> 512; b_scores = (IRIS_REF_ATTN ? MAX_T : 1) * n_heads * MAX_SEQ * 4 B (decode T=1
  scalar path safe; FA2 never touches it); matmul_f32_tiled and matmul_q8_tiled gained grid.y
  m-tile dimension (tbase=WGID.y*128, guards; tin<=128 host guards removed); lm_head grid updated.
- Tests: T=5 parity gates exact (ref 0.00379278, FA2 0.00543136); determinism identical logits;
  199-token natural partial M-tile gate FA2 KL 0.0310 top1 187/200 (ref 0.0468 top1 184/200);
  511-token full M-tile gate FA2 KL 0.0191 top1 490/512 top5 512/512 (ref 0.0231 top1 487/512);
  no short-prompt regression: 61tok 193.3 t/s (315.7 ms), 136tok 236.4 t/s (575.3 ms).
- Perf: 562-token prompt 341.2 t/s (was 313.8; 2 chunks); 4096-token prompt reading **316.8 t/s
  (12.93 s)** (was 276.5 / 14.81 s).
- Critic P2 notes to fold into later batches: f32_tiled T=512 ~40 ms is X-tile reload traffic
  across 336 o-tiles (~2.2 GB/call; fix by multi-o-tile reuse in 2e); add comment/assert for
  b_scores <= maxStorageBufferRange (128 MB at MAX_T=512 max_seq 8192 ref path is exactly at limit).

## 10. Batch 2c-2 prerequisites: int8 WMMA probes (verified on RADV PHOENIX)

- Lane mapping probe (SINT8×SINT8->SINT32 16x16x16, wave32, requiredSubgroupSize=32, C[k] read
  directly per lane): **col = lane % 16 (constant per lane), row = 2*k + (lane/16)** — formula B
  MATCH (formula A row=lane%16, col=2k+lane/16 does NOT match). So each lane holds 8 rows
  (2k+parity) at one column; in-register scale flush needs: 2 col-scales per lane (per N-tile;
  loaded once and shared across M-tiles) + 16 row-scales (2 M-tiles x 8 k values, shared across
  N-tiles) = 18 LDS scale reads per 2x2 C-tile flush.
- coopMatLoad pointer semantics for int8 matrix: shared `uint` array does NOT match (maxerr 20);
  shared `uvec4` array DOES match bit-exactly (maxerr 0) with stride/index in uvec4 units
  (1 uvec4 = 16 int8 = one K16 chunk). Therefore LDS int8 data planes are stored as uvec4 chunks:
  Q8 block32 = 2 uvec4 (K16 chunks) per row; KB=32 row stride 3 uvec4 (48 B padded, 16B-aligned)
  and KB=64 row stride 5 uvec4 (80 B) to be benchmarked vs alternatives; coopMatLoad A index =
  rowstart*ROWV + b*2 + ks, stride=ROWV; B (weights [n][k], ColumnMajor) same formula.
- f16vec4 pointer test earlier confirmed same principle (1 pointer elem = 4 f16; stride/index in
  pointer elements). Input global 36 B/block loads still need 9 uint32 words per block row
  (scale + 8 data words -> 2 uvec4); loader maps 8 lanes/row (KB=32) as planned, scatter u32 data
  words into uvec4 slots (2 words per uvec4).


## Latest — Batch 2c-2 chunk128 WMMA (clean window)
- 562-token prompt: prefill 1235.84 ms = 454.75 t/s; profile kernel 1164.6 ms:
  matmul_q8_wmma 841.7 (72.3%), rmsnorm 64.0, fa2_d256 54.8, matmul_f32_tiled 44.8, gelu_mul 38.0,
  quantize_q8 36.0, fa2_d512 34.4, add_inplace 25.5.
- 4089-token prompt: prefill 9914.33 ms = 412.43 t/s; profile kernel 9472.1 ms:
  matmul_q8_wmma 5253.1 (55.5%), fa2_d512 2189.7 (23.1%), fa2_d256 584.8, rmsnorm 428.1,
  gelu_mul 282.4, quantize_q8 253.9, add_inplace 190.5, matmul_f32_tiled 166.3, rope 42.1, scale 40.4.
- Gates unchanged bit-exact vs prior tier: ref 0.00379278, FA2 0.00543136; self-test PASS.
- Standalone warm kernel: chunk128 3.56-3.73 T full; compute-only 4.7-4.9 T (loader+barrier ~0.7-1.0 ms).


## Batch 2c-3 verification addendum
- Extended WMMA self-test: `(T=32 IN=128 OUT=64 yscale=1.00) PASS mismatch=0 maxerr=0`;
  `(T=136 IN=256 OUT=128 yscale=0.75) PASS mismatch=0 maxerr=0` (covers zero + subnormal f16 scales, gn=1,
  tail/padding rows, 2 chunks, all wave_m).
- Gates unchanged: ref 0.00379278 / FA2 0.00543136.
- Direct tiled-vs-WMMA logits cmp (IRIS_NO_WMMA=1 vs WMMA on tokens 2,100,200,300,400): bit-identical.


## Q4-4b decode fast attention gates (clean window)
- Selftests: decode_attn D256/D512/edge cases 5/5 PASS (maxerr 1.7e-7..2.0e-6 vs host softmax ref tol2e-4).
- Decode quality gate (prompt61, n_predict16, prefill FA2 identical; fast vs IRIS_REF_DECODE_ATTN=1):
  15 decode positions meanKL=0.000082 maxKL=0.000652 top1_match=100%, row0 KL=0.
- Q8 gate IRIS_REF_ATTN=1 T=5: meanKL 0.00379278 maxKL 0.00752753 top1 5/5 top5 5/5 (unchanged).
- Timings: prompt61 prefill 287.2ms (212.4 t/s), gen8 315.6ms (25.35 t/s); decode512 protocol
  new_code n_predict512 22.16-22.43 t/s (llama Q4 baseline 21.4); prefill562 1120.3ms=501.6 t/s;
  prefill4089 9064.3ms=451.1 t/s; ctx562 decode attention total 1.44 ms/token (was ~11).
- Shaderstats (0 VGPR/SGPR spills, LDS0, Scratch0): decode_attn_d256 VGPR64 SGPR108 Subgroups/SIMD16
  Instr453 Code2300; decode_attn_d512 VGPR80 SGPR108 Subgroups/SIMD12 Instr712 Code3772; combine VGPR16
  SGPR108 Subgroups/SIMD32 Instr100 Code508; embed_q4 VGPR24 SGPR108 Subgroups/SIMD32 Instr87 Code492.


## FA2 QK-once (Rev13.7) gates
- Q4/Q8 logits pre vs post bit-identical (tokens 2,100,200,300,400); ref gate 0.00379278; FA2 gate 0.00543136
  (bit-identical); selftests PASS.
- Q4 prefill4089 8396.85ms=486.97 t/s (kernel 7.947s; fa2_d512 1627.8ms, fa2_d256 571.5ms);
  Q4 prefill562 1085.08ms=517.93 t/s; Q8 prefill4089 9353.05ms=437.18 t/s; Q8 prefill562 1192.38ms=471.33t/s.
- Shaderstats: fa2_d256 VGPR96 LDS22528 Subg/SIMD4 Instr725 0spill; fa2_d512 VGPR144 LDS38912 Subg/SIMD2
  Instr874 0spill.


## FA2 QK-once (Rev13.7b) supplementary
- Long-context sliding-path numeric gate: prompt562 row0 fast vs IRIS_REF_ATTN=1 exact: KL=0.000001
  maxdiff=2.2087 raw logits, top1 match.
- Determinism: Q4 tokens 2,100,200,300,400 two runs logits cmp identical.
- Q8: prefill4089 9353.05ms=437.18 t/s (was 424.88); prefill562 1192.38ms=471.33 t/s (was 457.94).
- Decode512 22.33 t/s (unchanged T>1-only change).
- fa2_d256 +43.6ms root cause: small sliding tiles' second K read likely L2-hit; coherent score traffic adds
  cost. Consider per-D opt-out with M-tile work.


## Final automated-run snapshot (Rev13.8)
- Q4: prefill61 213-223t/s, prefill562 517.9t/s, prefill4089 487.0t/s (8.397s), decode512 22.33t/s
  (short-ctx decode ~25.7t/s); Q4 model 5.2GiB disk / 5.35GiB GPU-visible; decode kernel matmul_q4 34.6ms/tok
  (~92% floor), decode attention1.44ms, rmsnorm/fused elem ~2-3ms, proj F32 1.4ms.
- Q8: prefill61 ~210-213t/s, prefill562 471.3t/s, prefill4089 437.2t/s (9.353s), decode512 13.23t/s;
  model 7.5GiB.
- Gates: ref KL 0.00379278, FA2 KL 0.00543136 unchanged; fusion+QK-once logits bit-identical; selftests all PASS.
- Quality gate Q4 unmet: plain G128 meanKL 1.399 T=5 / top1 60% vs <=0.0249 target; imatrix/bit-allocation
  ledger tuning pending.


## Rev13.15 host fadvise DONTNEED (implemented)
- Model::load calls posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED) before close(fd) after all tensor preads; failure logs strerror(code), non-fatal.
- Verified Q8 T5 logits bit-identical (logs/q8_c.bin); startup selftests PASS; build clean.
- MemFree/Cached demonstration (idle, synced file): start MemFree10805/Cached10052 MiB; cat q8.iris -> 3162/17693;
  iris-run q8 load (7.89GiB GPU-visible) + DONTNEED -> 10748/10053 MiB (cache released; MemAvailable flat because cache is reclaimable).
- vmstat compact counters unchanged in idle test; startup ~6.20s (normal noise), cold relaunch re-read intended.


## Rev14.1 D0 tbatch kernels (opt-in; no default change)
- Added matmul_q4_tbatch.comp (R=4 rows/wave, grouped accumulation, chunk shared staging) + matmul_q8_tbatch.comp;
  both startup selftests PASS (T1/2/5/6/7/8, IN 10240/12800/5120, tails OUT37, Q4 grouped ref tol2e-4, Q8 bit-exact).
- Default path unchanged: Q4 T5 logits bit_equal vs logs/q4_final1.bin, Q8 vs logs/q8_c.bin; all existing selftests PASS.
- Opt-in IRIS_USE_Q4_TBATCH=1 T=5 profile: matmul_q4_tbatch 79.543ms (avg0.2286ms,n348), T2=55.8ms,T8=103.3ms;
  grouped vs sequential logits KL0.0246 max0.0592 top1=1.0; not bit-exact. Target verify <=45ms not met;
  D0 remains opt-in/off; next D0b BM16 WMMA verify redesign. Full-shared 54KB variant regressed143ms (rejected).
