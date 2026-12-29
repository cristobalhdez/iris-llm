# Breaking the > 917 t/s Prefill Barrier on AMD Radeon 780M (`gfx1103`)

> Date: 2026-12-29 · Baseline: `main` @ `5767aae` (`NVIDIA-Nemotron-3.5-Bolt-E4B`, `nemotron-q4.iris` 4k CLI `917.87 t/s`, `nemotron-q4mix-s2.iris` prod `:8081` `~260–350 t/s`)

---

## 1. Exact Roofline Analysis (`T = 4096`, Radeon 780M)

### Hardware Peaks Measured (`iris-bench` @ `8462f3c`, 2026-12-28)
- **GPU:** AMD Radeon 780M (`0x1002:0x15bf`, `gfx1103`, RDNA 3, `wave32`, 6 WGP / 12 CU, 64 KB LDS/WGP, 2 MB L2, ~22 GiB DDR5 UMA, Vulkan 1.4.335 / RADV PHOENIX).
- **DRAM Read BW (1 GiB):** **`80.92 GB/s`** median (`81.58 GB/s` peak).
- **Compute `COOP8_32` (`int8` WMMA `16×16×16`, wave32):** **`7,787.62 GMAC/s`** (`15.58 TOP/s`).
- **Compute `COOP8` (`int8` WMMA `16×16×16`, wave64):** **`7,665.19 GMAC/s`**.
- **Compute `DOT4` (`int8`):** **`6,280.10 GMAC/s`** median (`7,007.26` peak).
- **Compute `FMA` (`fp32`):** **`5.942 TFLOP/s`** median (`6.150` peak).

### Exact Compute Budget for `T = 4096` (`Nemotron-3.5-Bolt-E4B`)
Model topology: 42 layers (`H = 2560`, `FF = 10240`, `ple_dim = 256`, `n_heads = 8`, `n_kv = 2`), split into:
- **Layers `0..23` (24 own-KV layers, `kv_src[i] == -1`):** 4 full (`D = 512`: layers `5, 11, 17, 23`) + 20 sliding (`D = 256`, `W = 512`). Compute `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- **Layers `24..41` (18 shared-KV layers, `kv_src[i] ∈ {22, 23}`):** 3 full (`D = 512`: layers `29, 35, 41`) + 15 sliding (`D = 256`, `W = 512`). **No `k_proj`, no `v_proj`, and no KV storage of their own** (`src/model.cpp:2484-2493`, `:3548`).

| Subsystem (`T = 4096`) | GMAC / tok | Total GMAC (4k) | % Compute | Current Kernel (4k Bench) |
|---|---:|---:|---:|---|
| **FFN `gate + up`** (`42 × 2 × 2560 × 10240`) | `2.2020` | **`9,019.4`** | **52.9%** | `matmul_q4_wmma_gate_up_gelu.comp` |
| **FFN `down`** (`42 × 10240 × 2560`) | `1.1010` | **`4,509.7`** | **26.5%** | `matmul_q4_wmma_bk64.comp` |
| **Attn linear `q/k/v/o`** (24 own + 18 shared) | `0.5872` | **`2,405.2`** | **14.1%** | `bk64` (`q4`) / `matmul_q8_wmma` (`q4mix-s2`) |
| **Attention `FA2` (`QK + PV`)** (7 full + 35 `W=512`) | `0.1863` | **`763.1`** | **4.5%** | `fa2_d512_online_v4` (`481`) + `fa2_d256_online_v4` (`282`) |
| **PLE** (`top.ple_model_proj` + 42 × `ple_gate/proj`) | `0.0826` | **`338.2`** | **2.0%** | `matmul_f32_wmma_f16` (`112.7`) + `bk64`/`q8_wmma` (`225.5`) |
| **Total Prefill 4k** *(excl. `lm_head` at `T=1`)* | **`4.1591`** | **`17,035.6`** | **100.0%** | **`34.07 TOP` total** |

### Silicon Efficiency vs Observed `917.87 t/s` (`4,462.5 ms`)
- **Pure WMMA compute speed-of-light (42 dense layers):** `17,035.6 GMAC / 7,787.62 GMAC/s = 2,187.5 ms` (**`1,872 t/s`**).
- **Single-pass DRAM weight streaming (`MAX_T = 4608`):** `~2.21 GB` (`q4`) / `~2.79 GB` (`q4mix-s2`) ÷ `80.92 GB/s` = **`27.3–34.5 ms`** (`< 0.8%` of runtime; theoretical AI ≈ `7,340 MAC/B` vs ridge `96.2 MAC/B`).
- **Observed at `917.87 t/s`:** `3,817.5 GMAC/s` effective = **`49.0%` of measured `COOP8_32` peak** (`~2,275 ms` gap).

### Root Causes of the `~2,275 ms` Gap (Verified in Code)
1. **2 MB L2 cache thrashing + missing `bk64` swizzle wiring:** `matmul_q4_wmma_bk64.comp:160-176` already implements `uint group_n = pc.tiled >> 8u`, but `src/model.cpp:3951` and `:3983` dispatched `bk64` without packing `q4_bk32_swizzle << 8u`, and the 4k benchmark ran with swizzle OFF. At `T = 4096` (`grid_m = 32`), N-inner order sweeps `13.93 MB` (`w.down`) and `27.85 MB` (`gate+up`) per M-row (`7×–14×` larger than 2 MB L2), re-reading weights up to `32×` from DDR5 (`~67 GB` hidden DRAM traffic).
2. **`15.6 GB` `b_mlp` FP32 round-trip + narrow `BN = 32` in `gate_up_gelu`:** `matmul_q4_wmma_gate_up_gelu.comp` writes `6.88 GB` of FP32 `b_mlp` across 42 layers, immediately re-read by `p_quant_q4_act` (`15.61 GB` total ≈ `193 ms` + 42 barriers), while `BN = 32` halves B-tile reuse of `A` compared to `BN = 64/128`.
3. **Barrier stalls every 512 cycles in single-buffered `bk64` / `gate_up_gelu`:** 16 WMMAs (~190 ns) followed by two WG barriers with synchronous `vmcnt(0)`.
4. **`FA2 Online V4` at ~16% of peak (`~606 ms` for `763 GMAC`):** `d512` nears 256 VGPRs (50% occupancy), 4 WG barriers per `Bc = 16` (`1,024` barriers/WG at 4k), `sred` round-trips from `Split-D = 4`, and ascending `qg = 0..511` causal load imbalance.
5. **Production `:8081` prefill gap (`~260–350 t/s` vs `917 t/s`):** `iris.conf` / `IRIS_SERVE_DFLASH=1` leaves `MAX_T = 512` (8× weight reloads) and leaves `Q4_PREFILL_TILED`, `BK64`, `FUSE_GATE_UP_GELU`, `FA2_ONLINE_V4`, `PLE_WMMA` OFF; additionally `q4mix-s2.iris` runs `attn.q/k/v/o` + `ple_proj` through `matmul_q8_wmma.comp` (`30.7 KB` LDS, no prefetch, no L2 swizzle).

---

## 2. Prioritized Hypotheses (A: Lossless / Bit-Exact · B: Out-of-the-Box)

### Group A — Lossless (`bitdiff = 0` or `~0 KL`)

1. **H1 (`IRIS_PREFILL_KV_SHARE_ELIDE=1`) — Exact Causal-Cone Dead-Token Elision in Shared-KV Layers (`24..41` / `36..41`):**
   - *Breaks assumption:* That all `T` prompt tokens must traverse all 42 layers.
   - *Proof:* Layers `24..41` (18 layers = `42.9%` of the network) write NO KV cache and attend only to `kv_k/v[src < 24]`. Every operation in `24..41` is 100% token-diagonal.
     - Without DFlash: compact at `i == 24` to `tail_rows` (`0` on non-final chunks, `1` on final chunk) → **−42.85% layer-tokens**, **`bitdiff = 0`** on logits and KV (`~918 → ~1,500+ t/s` at 4k).
     - With DFlash (`taps = [6, 12, 18, 24, 36]`, `swa = 1024`): layers `36..41` (6 layers = `14.3%`) are unconditionally `bitdiff = 0` at `tail_rows` (`0`/`1`) even with `prefix_reuse`; layers `24..35` (12 layers) + `draft_inject_features` also compact to `draft->sliding_window` (`1024`) when `prefix_reuse` is off (**−35.7% layer-tokens** at 4k; disabled under `prefix_reuse` so shorter subsequent prompts never read unpopulated draft KV).
2. **H2 (`IRIS_Q4_SWIZZLE=auto|N`) — Wire L2 Swizzle into `bk64` + Adaptive `group_n` for 2 MB L2:**
   - Pack `(group_n << 8u) | (pc.tiled & 1u)` into `p_matmul_q4_wmma_bk64` (and `bk32`, `gate_up_gelu`), auto-sizing `group_n` so `group_n * BN * IN * 68/128 <= 1.5 MiB` (`group_n = 4` for `IN = 10240`, `16` for `IN = 2560`, `11` for `IN = 4096`).
   - *Expected gain:* **`-220 to -380 ms`** standalone (`+6% to +9.5%`), **`bitdiff = 0`**.
3. **H3 (`IRIS_FUSE_GATE_UP_GELU_Q4=1`) — Fused `matmul_q4_wmma_gate_up_gelu_quant_q4.comp` (`BM=64 × BN=128`):**
   - Each WG emits one complete `G = 128` output group per row, reduces `amax` in 1 KiB LDS, and writes `(b_xq4_data, b_xq4_meta)` directly — eliminating the `15.61 GB` FP32 `b_mlp` round-trip and doubling `A` reuse.
   - *Expected gain:* **`-210 to -320 ms`** standalone (`+5% to +8%`), **`bitdiff = 0`**.
4. **H4 — Production `:8081` Prefill Stack Parity (`MAX_T = 2048` + prefill flags) + `matmul_q8_wmma_bk64.comp`:**
   - Enable the verified prefill flags in `iris.conf` (protected for decode/verify by `IRIS_FAST_PHASE_GATE=1`) and port `bk64` + register-prefetch + L2 swizzle to `Q8_0` (`15.4 KB` LDS → 4 WGs/WGP) for `q4mix-s2.iris`.
   - *Expected gain:* **`2.5×–3.2×`** on cold 4k prefills in `:8081` (before H1; **`~4.5×`** combined with H1).
5. **H5 (`FA2 Online V5`) — Heavy-First LPT Causal Workgroup Order + `Bc = 32` + `Split-D = 2`:**
   - Interleave `kh = x & 1u`, reverse `qg = (ngroups - 1u) - (x >> 1u)` (`bitdiff = 0`, 2 lines in `fa2_online_v4_common.glsl`) so all 6 WGPs start on the heaviest `256`-step tiles; follow up with `Bc = 32` + `Split-D = 2` (`d256`) to halve softmax/barrier iterations.
   - *Expected gain:* **`-160 to -240 ms`** on FA2 (`+4% to +6%` global).

### Group B — Out-of-the-Box (Algorithmic / Controlled Quality)

6. **H6 (`IRIS_PREFILL_SPARSE_MLP=1`) — Asymmetric Prefill FFN Sparsity:**
   - *Target-lossless mode (DFlash ON):* Rows `0..T-2` in layers `24..35` only feed DFlash tap `36`, never target logits or target KV — aggressive 50–75% MLP sparsity there yields **0 KL on target** (only minor `spec_tau` delta).
   - *All-layer mode (`0..23`):* `BM = 16` gate-first block pruning (skip `B_up` + `w.down` blocks where `max |gelu(gate)| <= eps`), optionally paired with activation sign-hash bucketing (`-300 to -500 ms`, `KL <= 0.01`).
7. **H7 (`IRIS_FA2_BLOCK_BOUND=1`) — Upper-Bound Block Pruning in the 4 Full-Attention Layers (`5, 11, 17, 23`):**
   - Store 1 `f16` `(K_centroid, R_blk)` summary per `Bc = 16` block; visit sinks `[0..31]` + recent `[qpos-512..qpos]` first to raise `m_running`, then skip middle blocks whose upper bound `< m_running - 8.5` (`exp(-8.5) < 2e-4`, ~0 in `fp16 P`).
   - *Expected gain:* **`-180 to -260 ms`** at 4k, **`2.5×–4×`** faster attention at 8k–16k (`KL < 0.003`).
8. **H8 (`IRIS_SERVE_FUZZY_PREFIX=1`) — Differential / Fuzzy Prefix-KV Reuse via Sliding-Window Invariance:**
   - Exploit `35/42` sliding (`W = 512`) layers + RoPE orthogonality ($\langle R_{p+\Delta} q, R_{k+\Delta} k \rangle = \langle R_p q, R_k k \rangle$): after a short early edit `[a..b]`, sliding KV beyond `b + 512` is invariant up to phase shift `Δ`, leaving only `[a..b+512]` + the 4 full-attention layers (`partial_rotary = 0.25`) to refresh (`5,000–8,000 t/s` effective in serving).

---

## 3. Execution Priority (Top 3)

| Priority | Item | Projected 4k CLI | Projected `:8081` Prod | Quality | Status |
|---:|---|---:|---:|---|---|
| **1** | **H1:** `IRIS_PREFILL_KV_SHARE_ELIDE=1` | `918 → ~1,500+ t/s` | `+14–35%` | **`bitdiff = 0`** | Implemented (`VERDICT: PASS`) |
| **2** | **H2 + H5-LPT:** `IRIS_Q4_SWIZZLE=auto\|N` (`bk64`/`bk32`/`gate_up_gelu`) + FA2 V4 LPT order | `~1,500 → ~1,650 t/s` | `~4.5×` w/ H4 stack | **`bitdiff = 0`** | Implemented (`VERDICT: PASS`) |
| **3** | **H3:** `matmul_q4_wmma_gate_up_gelu_quant_q4.comp` (`BM=64 × BN=128`) | `~1,650 → ~1,770+ t/s` | `+6–8%` extra | **`bitdiff = 0`** | Next |
