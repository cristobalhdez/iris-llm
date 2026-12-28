# Breaking the > 30 t/s Base Decode Barrier on AMD Radeon 780M (gfx1103)

> Date: 2026-12-27 · Baseline: `main` @ `d014db6` (`Nemotron-3.5-Bolt-E4B`, `models/iris/nemotron-q4.iris`)

## 1. Measured Physical Profile (`IRIS_PROFILE=1`, T=1 Clean Window)

| Component | ms / tok | % GPU | Physical Bottleneck |
|---|---:|---:|---|
| `matmul_q4` | **34.89 ms** | 81.1% | **2.448 GB** Q4 weights read @ **70.2 GB/s** (87.4% of 80.3 GB/s DDR5 peak) |
| `matmul_f32_tbatch` (`ple_model_proj`) | 1.44 ms | 3.3% | 110 MB F32 projection (solved by opt-in `IRIS_PLE_PROJ_Q4=1`) |
| Norms (`rmsnorm*`, `add_rmsnorm*`) | 2.35 ms | 5.5% | ~260 dispatches/tok (Wave 8/9 fusions disabled on base decode) |
| Elementwise / quant / rope / scale | 0.55 ms | 1.3% | Redundant small dispatches |
| `decode_attn_*` | 0.50 ms | 1.2% | KV reads |
| Host / Vulkan descriptor & submit gap | ~2.60 ms | — | ~550 `vkAllocateDescriptorSets` + `vkQueueWaitIdle` per token |
| **Total** | **~42–45 ms** | **100%** | **22.3–22.96 t/s** (`matmul_q4` alone > 33.3 ms for 30 t/s!) |

**Hard conclusion:** Conventional dense 4-bit kernel tuning cannot pass `28.6 t/s` (`2.448 GB / 70.2 GB/s`) on this DDR5 bus. Passing **> 30 t/s** on `T=1` decode requires reducing bytes transported over DDR5 by **≥ 30%** (`2.45 GB → ≤ 1.70 GB/tok`) or multiplying tokens per byte via non-conventional architectures.

---

## 2. Option A (Active Priority 1): Two-Sided Sparse MLP (`w.up` + Column-Transposed `w.down_T`)

### Why Wave 14-B (`IRIS_SPARSE_UP_GATE`) only moved +3.1%
- `w.up` is only **~550 MB/tok (~18%)** of the 3.05 GB stream (`45.7%` skip at `eps=0.10` = ~8.2% theoretical byte savings minus the serialized `w.gate` → `w.up` barrier).
- `w.down` (`[OUT=2560, IN=10240]`) is another **~550 MB/tok** — currently read **100% densely** even when `45–60%` of `gelu(gate)*up` activations are zero/near-zero, because row-major layout (`o` outer, `k` inner) cannot skip columns without fetching full 64B DDR5 cache lines.

### Architectural Design (`w.down_T`)
- **Offline/load-time column-major neuron layout:** Store `w.down` as `w.down_T[k = 0..10239][g = 0..19]` where each neuron `k` owns **20 contiguous `BlockQ4AffineG128` blocks (`20 × 68 B = 1,360 B`)** across `OUT = 2560` (`2560 % 128 == 0`!).
- **Active-neuron compaction:** Fused `gelu_mul_compact` emits `active_idx[0..N_act-1]` + `active_val[0..N_act-1]` for `|gelu(gate[k]) * up[k]| > eps` (no `quantize_q4_act` needed for `w.down_T`!).
- **Coalesced sparse-column GEMV (`matmul_q4_sparse_down.comp`):** Each workgroup iterates ONLY over `i = 0..N_act-1`, reading `1,360` contiguous bytes per active neuron `k = active_idx[i]` and accumulating `y[o] += active_val[i] * dequant(w.down_T[k, o])` across `OUT = 2560`.
- **Expected impact:**
  - `w.up` + `w.down_T` = **1,100 MB/tok (45% of Q4 stream)**.
  - At `50–60%` skip + `IRIS_PLE_PROJ_Q4=1` (−1.44 ms) + `T=1` norm/interlayer fusion (−2 ms): **~550–660 MB saved (−8 to −9.5 ms)** → **`~28–33+ t/s` base decode**!
  - **100% Lossless Hybrid:** Use aggressive 65–75% sparse `w.up` + `w.down_T` inside a fast self-speculative **draft** pass while keeping **verify** dense (zero KL degradation!).

---

## 3. Option B (Documented Future Candidate): Sub-4-bit FWHT + LDS Codebook/VQ Compression

> Trading 780M's **~95% idle compute (34 TOP/s int8 / 8.6 TFLOP/s fp16) + 64 KB LDS/WGP** for DDR5 bandwidth ("higher information pressure per byte on the wire").

1. **In-Kernel Fast Walsh-Hadamard Transform (`FWHT`, block=128) + Mixed `Q3` / `Q2.5` (`.iris` v2):**
   - `llama.cpp` cannot run Hadamard on Gemma4/Nemotron (`_HADAMARD_ARCHS` rejects it).
   - Fusing butterfly `FWHT` (block=128 in wave32/LDS, `<0.5 ms` total overhead) into `rmsnorm` smooths activation outliers so MLP weights compress cleanly to **2.5–3.2 bpw** (`2.45 GB → ~1.65–1.85 GB/tok`, **−9 to −11 ms/tok** → **32–36 t/s base decode**, **70+ t/s DFlash**).
   - Must satisfy strict quality gate: `KLD ≤ 0.05` vs `nemotron-q8.iris` (matching `UD-Q4_K_XL` for Athena).
2. **LDS-Resident 2D Vector Quantization / Palette Codebooks (`AQLM` / `LUT-Q3` / `2-bit/3-bit`):**
   - Store 2–4 weight values per index byte + a tiny per-layer/per-group codebook pinned in the **64 KB LDS** of each RDNA3 WGP.
   - Zero extra DRAM metadata overhead per 128-group; converts memory-bound decode into LDS-lookup + FMA compute.
3. **Entropy / Exponent Compression (`DFloat11`-style) on Non-Q4 Tensors & `wmeta`:**
   - Compress F32/Q8 tensors + `f16` scale/min tables when moving toward mixed-precision `KLD ≤ 0.05` models (`nemotron-q4mix.iris`).

---

## 4. Option C (Unconventional APU-Specific Exploration)

1. **Heterogeneous Zen4 AVX-512 + RDNA3 UMA Co-Execution (Ryzen 7 7840HS):**
   - Overlap CPU AVX-512 execution (with 16 MB L3 cache) for `PLE` gather/projection, tokenization, draft sampling, or small layers while the 780M GPU streams main Q4 layers over UMA (`VK_EXT_external_memory_host`).
2. **Layer-Skipping / Early-Exit Self-Speculation:**
   - Draft tokens using a subset of target layers (e.g. 16–20 of 42 layers, or sparse MLP layers) without maintaining a separate 366 MB `dflash-q8.iris` draft model, verified densely in one `WMMA16` pass (**100% lossless**).
3. **Zero-Alloc Vulkan Dispatch (`VK_KHR_push_descriptor` + Persistent Command Buffers):**
   - Reclaim the `~2.6 ms/tok` CPU/driver submit overhead measured in `IRIS_PROFILE=1` (eliminating ~550 `vkAllocateDescriptorSets`/token).

---

## 5. Status Update (2026-12-27, HEAD `c3517eb`)

### Option A — Implemented & Benchmarked (`w.down_T` v2, `67944a6`)
- **Result: VIABLE & VERIFIED (`PASS_391`), safe sweet spot = `27.06 t/s` (+12.9% vs dense `23.96`, +25.3% vs `llama.cpp` `21.59`).**
- Wave 16-A (`9dd6150`, `IRIS_MLP_GATE_UP_FUSED=1`): fused `T=1` `gate+sparse_up` (`bitdiff=0`, `23.33 → 23.42 t/s` standalone).
- Wave 16-B (`b249091`, `IRIS_DECODE_RING=1`): two-slot decode CB ring (`bitdiff=0`, `23.33 → 23.87 t/s`; `16A+16B = 24.03 t/s`, `16A+16B+eps=0.10 = 25.46 t/s`).
- `w.down_T` v2 (`67944a6`, `IRIS_SPARSE_DOWN_GATE=1`): exact column-transposed `w.down_T` (0 re-quant error) + v2 ordered 1,280 B bitmask `uint32[320]` with `findLSB` (zero atomics; fixed v1 `active_idx` thrashing from `17.65 → 22.29 t/s` exact):
  - `dense`: `23.96 t/s`, `PASS_391`
  - `v2_exact` (`u=0, d=0`): `22.29 t/s` (`0.58%` skip)
  - `u00_d05`: `26.18 t/s` (`72.2%` skip, `PASS_391`)
  - **`u05_d05` (recommended safe spot)**: **`27.06 t/s`** (`72.8%` skip, `PASS_391`)
  - `u05_d10` (borderline): `28.30 t/s` (`86.2%` skip, `PASS_391`)
  - `u00_d10..u15_d15` (`27.49–31.66 t/s`): degraded/loop/gibberish — only suitable for lossless self-spec draft.
- Key finding: skipping `w.up` by `|gelu(gate)|` is far more fragile than skipping `w.down_T` by product `|gelu(gate)*up|`.

### Option B — Evaluated via Science Pods #27–#28 & Wave 17-A (`c3517eb`)
1. **Pod #27 (`option-b-fwht-q3-iris-v2`): `APPROVED` → Implemented (`6ea4bed` + `c3517eb`, opt-in `IRIS_FWHT_Q3=1`).**
   - `.iris` v2 `Q3_AFFINE_G128` (`52 B/128`, dtype id `5`), `--fwht-q3-mlp` (restricted to `mlp.gate_proj`/`up_proj`), 4 shaders (`fwht_g128.glsl`, `fwht_rt.comp`, `fwht_quantize_q4_act.comp`, `matmul_q3.comp`).
   - Exported `nemotron-q4mix-s2-fwhtq3.iris` (`5.3 GiB`, −276 MB vs `q4mix-s2`).
   - **Negative quality result (NOT a bug, verified read-only on CPU):** `wiki KL = 0.9039` (`top1=69.73%`, `PPL=3754.2`) vs `q4mix-s2` `0.4211` (`top1=78.81%`). `FWHT` improved SNR over unrotated `Q3` (`+0.39` to `+1.15 dB`), but 3-bit quantization has `1.87×–2.05×` RMSE (`13.40–13.46 dB` vs `18.86–19.63 dB` for `Q4`, −6.2 dB) across all 84 `gate`/`up` tensors (`42` layers). Minor secondary factor: `min/max` tail waste on rotated Gaussian weights (`scale_ratio ≈ 1.025`). Keep `q4mix-s2` in production.
2. **Pod #28 (`option-b-lds-vq-and-entropy`): `REJECTED` (`t_0a763d51`).**
   - **LDS 2D VQ:** cannot feed `8× dotPacked4x8EXT` directly and hits LDS bank conflicts.
   - **DFloat11 / entropy coding:** fails because `int8` weight entropy is `7.64 / 8` bits and Q4 metadata is only `5.88%` (`< 0.8 ms/tok` ceiling).

### Option C — Evaluated via Science Pod #29
- **Pod #29 (`option-c-self-spec-and-push-desc`): `REJECTED` (`t_625c5cfc`).**
  - **Self-spec (sparse/layer-skip):** strictly worse than `dflash-q8.iris` (no dedicated exit head).
  - **`VK_KHR_push_descriptor`:** only `0.07–0.10 ms/tok` (`0.2–0.4%`), not worth the plumbing.
  - **Zen4 AVX-512 + RDNA3 UMA co-exec:** competes for the same `80.3 GB/s` DDR5 memory bus.
