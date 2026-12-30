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
| **1** | **H1:** `IRIS_PREFILL_KV_SHARE_ELIDE=1` | `918 → ~1,500+ t/s` | `+14–35%` | **`bitdiff = 0`** | **LANDED (`1,541.6 t/s` Q4 / `1,260.1 t/s` prod)** |
| **2** | **H2 + H5-LPT:** `IRIS_Q4_SWIZZLE=auto\|N` + FA2 V4 LPT order | `~1,500 → ~1,650 t/s` | `~4.5×` w/ H4 stack | **`bitdiff = 0`** | **H5-LPT landed; H2 measured −4..7% on 780M (leave OFF)** |
| **3** | **H3:** `matmul_q4_wmma_gate_up_gelu_quant_q4` (`BM=64 × BN=128`) | `~1,650 → ~1,770+ t/s` | `+6–8%` extra | **`bitdiff = 0`** | **Tested & reverted (−17.5% on 780M, see §4)** |
| **4** | **H4-kernel:** `matmul_q8_wmma_bk64` (`15 KB` LDS, `BK=64`) | — | `+15–25%` Q8 | **`bitdiff = 0`** | **Tested & reverted (−4.2% on 780M, see §4)** |

---

## 4. Clean-Window Real-Silicon Results (`2026-12-29`, `heap_budget=19.30 GiB`, zero clamp)

All runs verified `EXACT_MATCH` on 16-token greedy output (`prompt_n=4096`) and `SPEC_STATS tau=5.000 (12/12)` on `nemotron-q4mix-s2.iris + DFlash`:

| Model / Arm | `MAX_T` | Prefill 4k (avg) | Latency 4k | vs Baseline | vs `llama.cpp` (`875.9`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `nemotron-q4.iris` baseline (`SHIP`) | `4608` | `914.80 t/s` | `4,477.7 ms` | `1.000×` | `1.044×` | Baseline |
| `q4 + H2` (`IRIS_Q4_SWIZZLE=auto` / `4`) | `4608` | `877.26` / `844.03 t/s` | `4,669` / `4,853 ms` | `0.959×` / `0.923×` | `1.002×` | **Reject (leave OFF)** |
| **`q4 + H1` (`IRIS_PREFILL_KV_SHARE_ELIDE=1`)** | **`4608`** | **`1,541.60 t/s`** | **`2,657.0 ms`** | **`1.685×` (+68.5%)** | **`1.760×`** | **KEEP (massive win)** |
| `q4 + H1 + H3` (`gate_up_gelu_quant_q4`) | `4608` | `1,271.41 t/s` | `3,221.6 ms` | `1.390×` (−17.5% vs H1) | `1.452×` | **Reverted** |
| `q4mix-s2 + DFlash` prod `:8081` baseline | `512` | `666.16 t/s` | `6,148.7 ms` | `1.000×` | `0.761×` | Current `:8081` |
| `q4mix-s2 + DFlash` + prefill stack (`MAX_T=2048`) | `2048` | `829.15 t/s` | `4,940.0 ms` | `1.245×` | `0.947×` | **KEEP** |
| **`q4mix-s2 + DFlash` + stack + H1** | **`2048`** | **`1,260.09 t/s`** | **`3,250.7 ms`** | **`1.892×` (+89.2%)** | **`1.439×`** | **KEEP (massive win)** |
| `q4mix-s2 + DFlash` + stack + H1 + H4 (`q8_bk64`) | `2048` | `1,207.51 t/s` | `3,392.1 ms` | `1.813×` (−4.2% vs H1) | `1.379×` | **Reverted** |
| `q4mix-s2 + DFlash` + stack + H1 + H3 | `2048` | `1,058.40 t/s` | `3,870.0 ms` | `1.589×` (−16.0% vs H1) | `1.208×` | **Reverted** |

### Why H2, H3, and H4 Lost on `gfx1103` (Verified by `IRIS_PROFILE=1`)
1. **H2 (`IRIS_Q4_SWIZZLE`):** On a 6-WGP GPU (`24` concurrent WGs), natural N-inner order keeps the shared `128`-row `A` slice (`320 KB`–`1.28 MB`) resident in the 2 MB L2 across all WGPs while streaming `B` once; M-grouped swizzling scatters concurrent WGs across different `gm` rows and evicts `A` from L2 (**−4.1% to −7.7%**).
2. **H3 (`BM=64 × BN=128` sequential `gate → up + quant_q4`):** Command Code reviewed `VERDICT: PASS` and `quantize_q4_act` dropped `88.5 → 19.9 ms` (−68.6 ms), **but** the fused GEMM took `1,611.9 ms` vs `1,017.4 ms` for `gate_up_gelu` (+594.5 ms) because serializing `gate → up` doubled WG barriers per group (`8` vs `4`), halving `BM` (`64` vs `128`) doubled `B` loads, and `64` float accumulators + `32` `ci` VGPRs reduced occupancy. Meanwhile `gate_up_gelu` (`42.39 ms` for `214.7 GMAC`) and `bk64` are **already running at `65.1%–65.7%` of measured `COOP8_32` peak (`7,788 GMAC/s`)**.
3. **H4 (`matmul_q8_wmma_bk64`, `BK=64`):** Command Code reviewed `VERDICT: PASS`, **but** `matmul_q8_wmma_bk64` took `670.8 ms` vs `526.0 ms` for `matmul_q8_wmma` (+144.8 ms) because `BK=64` doubled barrier count vs `BK=128`, added 18 prefetch VGPRs on top of `accf[2][2][8]+ci[4]`, and lost `matmul_q8_wmma`'s coalesced 8-thread (`32 B`) block loads (`_l8 = tid & 7`).

### Next High-ROI Targets After `1,541.6 t/s` (`q4`) / `1,260.1 t/s` (`q4mix-s2`)
1. **H1-PLE + `IRIS_PLE_PROJ_Q8=1` (`5b69bac`) — LANDED:** Elided dead `top.ple_model_proj` slices (`42 -> 24/36`) under H1 (`1,541.6 -> 1,559.9 t/s`, `bitdiff=0`) + load-time `F32 -> Q8_0` conversion (`−75.5 MiB` VRAM, `105.8 -> ~52 ms`, `EXACT_MATCH`).
2. **H5-full (`FA2 Online V5`, `acbbbdb`) — LANDED:** `WG=512` (`Br=64 / 16 tokens/WG`, `2×` KV DRAM reuse, `NPF=4/2`, `bitdiff=0`). Cut `fa2_d512` in half (**`246.5 → 122.6 ms`, `2.01×` faster!**) and `fa2_d256` (`89.7 → 83.0 ms`), pushing `nemotron-q4.iris` 4k to **`1,648.75 t/s` (`2,484.3 ms`, `1.882×` `llama.cpp`!)** and `q4mix-s2 + DFlash` to **`1,327.45 t/s` (`1.99×` vs `:8081` `MAX_T=512`, identical `tau=3.706`)**.
3. **H6 (`IRIS_PREFILL_DFLASH_APPROX_TAP36=1`) — LANDED:** Target-lossless (`0` KL, `EXACT_MATCH` on all 64 tokens) DFlash tap-36 proxy from layer 24 (`prefix_reuse`-safe!). Pushes `q4mix-s2 + DFlash` to **`1,501.19 t/s`** CLI and **`1,457.73 t/s`** with `--prefix-reuse` (vs `1,022.55 t/s` without H6 = **`+42.6%` faster prefill**, `−1,196 ms` saved; trades draft `tau` `3.706 → 3.000`, net `−849 ms` faster end-to-end on 4k + 64 tok).
4. **H7 (`fa2_d512_online_v5_prune`, `thresh=9.0`) — TESTED & REVERTED:** Passed Command Code review, but 64-row union pruning (`OR` over 16 tokens × 4 GQA heads) rarely prunes full blocks at 4k, adding `+14.6 ms` (`122.6 → 137.2 ms`) vs pure `FA2 V5` and causing a token diff on `mix_h1_pleq8_v5_h6_h7`; reverted to keep `main` lean.
5. **Remaining frontier after `1,648.75 t/s`:** `matmul_q4_wmma_gate_up_gelu` (`993.7 ms`) + `matmul_q4_wmma_bk64` (`858.9 ms`) now represent **`74.6%` of total prefill** at `~65.7%` of measured `COOP8_32` peak (`7,788 GMAC/s`).

---

## 5. H8 (`IRIS_SERVE_FUZZY_PREFIX=1`) & H6 All-Layers (`IRIS_PREFILL_SPARSE_MLP=1`) Clean-Window Evaluation (`2026-12-29`)

### H8 — Differential Fuzzy Prefix-KV Reuse (`149848d`, **KEEP** — `VERDICT: PASS`)
- Implemented opt-in 2-segment differential prefill (`Model::prefill_with_plan`) + `kv_rope_shift_f16.comp` (half-split $R(\Delta)$, bit-exact NoPE preservation, overlap-safe chunked shift through `b_mlp`, bounded `O(N)` rolling-hash matcher, per-slot `draft_kv` support).
- **Clean-window CLI results (`nemotron-q4mix-s2.iris + DFlash`, `kv_slots=1`, `heap_budget=19.3 GiB`):**

| Case | Halo | Prompt | Cold `prefill_ms` | Fuzzy `prefill_ms` | Speedup | `Δ` | Saved tok | `KL` | `top1` | `τ` (cold→fuzzy) | `exact32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `a1_early_d0_h512` | `512` | `4k` | `4,066.0` | **`757.6`** | **`5.37×`** | `0` | `3,410` | `9.43e-8` | `100%` | `5.000→5.000` | PASS |
| `a1_early_d0_h1024` | `1024` | `4k` | `4,066.0` | `1,246.7` | `3.26×` | `0` | `2,898` | `1.49e-7` | `100%` | `5.000→5.000` | PASS |
| `a2_mid_d0_h512` | `512` | `4k` | `4,179.2` | **`784.1`** | **`5.33×`** | `0` | `2,180` | `3.31e-7` | `100%` | `5.000→5.000` | PASS |
| `b1_ins_dp_h512` | `512` | `4k` | `4,196.8` | **`777.1`** | **`5.40×`** | `+39` | `3,416` | `3.25e-7` | `100%` | `5.000→5.000` | PASS |
| `b1_ins_dp_h1024` | `1024` | `4k` | `4,196.8` | `1,244.4` | `3.37×` | `+39` | `2,904` | `1.96e-7` | `100%` | `5.000→5.000` | PASS |
| `b2_del_dm_h512` | `512` | `4k` | `4,050.7` | **`701.4`** | **`5.78×`** | `-38` | `3,378` | `4.06e-7` | `100%` | `5.000→5.000` | PASS |
| `c_athena_tpl_h512` | `512` | `2.6k` | `2,590.3` | **`949.4`** | **`2.73×`** | `-256` | `1,643` | `0.1108` | `100%` | `3.200→3.556` | PASS |

- **Live `iris-serve` (`kv_slots=4 + DFlash + IRIS_SERVE_FUZZY_PREFIX=1`, `:18081`):** `fuzzy_prefix_hits=6`, `fuzzy_saved_tokens=15,646`, `spec_tau=4.150`, `0` errors.

### H6 All-Layers (`IRIS_PREFILL_SPARSE_MLP=1`, **TESTED & REVERTED** — `VERDICT: PASS` prior to revert)
- Tested a `BM=128 × BN=64 × BK=64` 3-phase pipeline (`gate_mask → up_sparse → bk64_sparse`, `15.0–15.3 KB` LDS = `4 WGs/WGP`, `findLSB` group compaction) with `NaN`-poison selftest and atomic skip stats.
- **Dense baseline (`nemotron-q4.iris`, 4k):** `2,541.45 ms` (**`1,605.39 t/s`**, `heap_budget=19.3 GiB`).

| Mode | `eps` | 4k `ms` | 4k `t/s` | vs Dense | `up_skip` | `down_g_skip` | `wiki0 KL` | `wiki0 top1` | `4k KL` | `exact32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rms` | `0.00` | `3,383.61` | `1,205.81` | `−24.89%` | `0.00%` | `0.00%` | `0` | `100.00%` | `0` | PASS |
| `rms` | `0.02` | `3,384.55` | `1,205.48` | `−24.91%` | `0.00%` | `0.00%` | `0` | `100.00%` | `0` | PASS |
| `rms` | `0.05` | `3,385.38` | `1,205.18` | `−24.93%` | `0.00%` | `0.00%` | `0` | `100.00%` | `0` | PASS |
| `rms` | `0.08` | `3,395.88` | `1,201.46` | `−25.16%` | `0.00%` | `0.00%` | `0` | `100.00%` | `0` | PASS |
| `rms` | `0.12` | `3,359.90` | `1,214.32` | `−24.36%` | `4.37%` | `1.33%` | `0.5902` | `73.24%` | `1.30e-5` | PASS |
| `rms` | `0.18` | `2,894.11` | `1,409.76` | `−12.19%` | `33.55%` | `25.07%` | `8.1826` | `5.08%` | `7.7662` | FAIL |
| `rms` | `0.25` | `2,494.02` | `1,635.91` | `+1.90%` | `54.69%` | `46.96%` | `15.4885` | `0.78%` | `18.7616` | FAIL |
| `max` | `0.05` | `3,400.08` | `1,199.97` | `−25.25%` | `0.00%` | `0.00%` | `0` | `100.00%` | `0` | PASS |
| `max` | `0.15` | `3,386.26` | `1,204.87` | `−24.95%` | `0.00%` | `0.00%` | `0` | `100.00%` | `0` | PASS |
| `max` | `0.30` | `3,382.17` | `1,206.33` | `−24.86%` | `0.00%` | `0.00%` | `0` | `100.00%` | `0` | PASS |
| `max` | `0.50` | `3,381.33` | `1,206.63` | `−24.84%` | `0.19%` | `0.02%` | `0.0069` | `96.88%` | `6.39e-8` | PASS |

- **Why H6 All-Layers lost on `gfx1103`:** Unfusing `gate_up_gelu` into 3 passes costs `+840 ms` (lost `A` reuse + `b_gate` global memory traffic + dispatch/mask overhead). Under `128×64` WMMA tile unioning, `gelu_tanh(gate)` almost never falls cleanly below any quality-safe threshold (`0.19%` / `0.02%` skip at `max eps=0.50`, `wikiKL=0.0069`), and breaking even (`rms eps=0.25`) collapses accuracy (`wikiKL=15.49`, `wikiTop1=0.78%`). **Cleanly reverted per merge/revert gate (`> 1,648.75 t/s` at `KL <= 0.01`).**

## §6. Claude Opus 5.5 `gfx1103` Audit: E1, E2, E3 Real-Silicon A/B (2026-12-30)

Clean-window 4k benchmark (`prompt_4096.txt`, `n_predict=64`, `heap_budget=19.3 GiB`, `0` `auto-clamped`, `logs/audits/prefill_opt/e1_e2_e3/`). All 3 passed Command Code `deepseek/deepseek-v4.1-flash --reasoning high` (`VERDICT: PASS`) and GPU selftests (`unpackHalf2x16` 65,536-pattern `mismatch=0`, `bk64_ring`, `gate_up_gelu_ring`, `q8_wmma_pf` all `mismatch=0`). `E1` `IRIS_REF_ATTN=1` (`T=135`): `bitdiff=0`, `KL=0.0`, `kv_layer_diffs=0/48`.

| Arm | Model | `prefill_ms` | `prefill_tps` | Delta vs Base | `vs llama.cpp` | `tau` | `meanKL` / `bitdiff` | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `q4_base` | `q4` (`MAX_T=4608`) | `2,542.66` | `1,604.62` | — | `1.832×` | — | `0` / `0` | Baseline |
| `q4_e1_l23` | `q4` (`IRIS_PREFILL_L23_CUT=1`) | `2,362.76` | `1,726.79` | `−179.90 ms` | `1.971×` | — | `4.07e-9` / `262141` | **KEEP** |
| `q4_e2_ring` | `q4` (`IRIS_Q4_LDS_RING=1`) | `2,389.65` | `1,707.36` | `−153.01 ms` | `1.949×` | — | `0` / `0` | **KEEP** |
| `q4_e3_q8pf` | `q4` (`IRIS_Q8_WMMA_PF=1`) | `2,528.47` | `1,613.62` | `−14.19 ms` | `1.842×` | — | `0` / `0` | REVERT (see `mix`) |
| `q4_e1_e2_e3` | `q4` (pre-revert) | `2,257.62` | `1,807.21` | `−285.05 ms` | `2.063×` | — | `4.07e-9` / `262141` | Ref only |
| **`q4_e1_e2`** | **`q4` (final, post-E3 revert)** | **`2,315.28`** | **`1,762.21`** | **`−227.38 ms`** | **`2.012×`** | — | `4.07e-9` / `262141` | **KEEP** |
| `mix_base` | `q4mix-s2 + DFlash` (`MAX_T=2048`) | `3,034.89` | `1,344.37` | — | `1.535×` | `5.000` | `0` / `0` | Baseline |
| `mix_e1_l23` | `q4mix-s2` (`E1`) | `2,966.77` | `1,375.24` | `−68.12 ms` | `1.570×` | `5.000` | `0` / `0` | **KEEP** |
| `mix_e2_ring` | `q4mix-s2` (`E2`) | `2,954.55` | `1,380.92` | `−80.33 ms` | `1.577×` | `5.000` | `0` / `0` | **KEEP** |
| `mix_e3_q8pf` | `q4mix-s2` (`E3`) | `3,273.56` | `1,246.35` | **`+238.68 ms`** | `1.423×` | `5.000` | `0` / `0` | **REVERT** |
| `mix_e1_e2_e3` | `q4mix-s2` (pre-revert) | `3,039.02` | `1,342.54` | `+4.13 ms` | `1.533×` | `5.000` | `0` / `0` | Ref only |
| **`mix_e1_e2`** | **`q4mix-s2` (final, post-E3 revert)** | **`2,812.55`** | **`1,450.64`** | **`−222.34 ms`** | **`1.656×`** | **`5.000`** | **`0` / `0`** | **KEEP** |
| `mix_pr_base` | `q4mix-s2` (`--prefix-reuse`) | `4,028.16` | `1,012.87` | — | `1.156×` | `5.000` | `0` / `0` | Baseline |
| **`mix_pr_e1_e2`** | **`q4mix-s2` (`--prefix-reuse`, `E1+E2`)** | **`3,905.94`** | **`1,044.56`** | **`−122.22 ms`** | **`1.193×`** | **`5.000`** | **`0` / `0`** | **KEEP** |
| **`mix_h6_e1_e2`** | **`q4mix-s2` (`E1+E2+H6 tap36`)** | **`2,596.98`** | **`1,571.05`** | **`−437.91 ms`** | **`1.794×`** | `4.333` | `1.48e-9` / `262142` | **KEEP** |

- **RADV Shader Stats (`RADV_DEBUG=shaderstats`, `logs/audits/prefill_opt/e1_e2_e3/radv_shaderstats.log`):**
  - `matmul_q8_wmma` (base, `#02`): `VGPR=112` (`Pre-Sched=52`), `LDS=13,312 B`, `Spill=0`.
  - `matmul_q8_wmma_pf` (E3, `#44`, **reverted**): **`VGPR=224` (`Pre-Sched=135`), `LDS=30,720 B`**, `Spill=0` — doubled both VGPRs and LDS, halving occupancy across `q4mix-s2`'s Q8 `q/k/v` + `PLE` projections.
  - `matmul_q4_wmma_bk64` (`#45`) → `bk64_ring` (`#46`): `VGPR=128 → 128`, `LDS=15,360 → 30,720 B`, `Spill=0`.
  - `matmul_q4_wmma_gate_up_gelu` (`#47`) → `gate_up_gelu_ring` (`#48`): `VGPR=128 → 128`, `LDS=15,360 → 30,720 B`, `Spill=0`.
- **Clean follow-up idea:** test *only* the 4-lane `if (_l8 < 4u) unpackHalf2x16` scale fix inside `matmul_q8_wmma` **without** the B-only prefetch registers, confirming `VGPR <= 128` and `LDS == 13,312 B` via `RADV_DEBUG=shaderstats`.

## §7. E3b, E4, E5 Implementation & GPU Verification (2026-12-30)

All 3 opt-in flags (default OFF) passed `glslc + spirv-val`, zero-warning release build, independent critic review (**`VERDICT: PASS`**, 0 P0 / 0 P1; 4 P2 hardening items fixed), startup selftests, and GPU measurements (`logs/audits/prefill_opt/e3b_e4_e5/`). **E6** (`fa2_d512_online_v5` restructure) was skipped because it is already at `86.6%` of peak DDR5 bandwidth (`2.15 GB/layer ÷ 80.92 GB/s = 26.6 ms` SoL vs `30.7 ms` measured).

| Feature / Flag | Shader Stats (`RADV_DEBUG=shaderstats`) | Key Measured Result (`prompt_4096.txt`) | Quality | Verdict |
|---|---|---|---|---|
| **E5** `IRIS_PREFIX_LAZY_DRAFT_KV=1` | `draft_attn_d128`: `64 VGPR`, `0` spill, `16 waves/SIMD` | `--prefix-reuse`: `4,219.90 → 3,106.70 ms` (**`−1,113.20 ms` / `+35.8%`**); combined `+E3b+E4`: **`3,065.26 ms` (`1,331.05 t/s`, `1.520×`, `−1,154.64 ms` / `+37.7%`)** | `bitdiff=0`, `tau=5.000`, `52/52` accepted | **KEEP** |
| **E3b** `IRIS_Q8_WMMA_FAST_SCALE=1` | `matmul_q8_wmma_fast_scale`: `128 VGPR` (`Pre-Sched 118`), `0` spill, `30,720 B` LDS, `8 waves/SIMD`, `1,637 inst` (`SALU 437→218`, `VOPD 58→150`) | `IRIS_PROFILE=1`: `q4` `65.06→59.65 ms` (**`−5.40 ms`, `−8.3%`**), `mix` `621.60→604.26 ms` (**`−17.34 ms`, `−2.8%`**); 4k A/B `mix`: `3,151.59→3,101.95 ms` (**`−49.64 ms`**) | `bitdiff=0`, `KL=0`, `tau=5.000` | **KEEP** |
| **E4** `IRIS_FUSE_GATE_UP_L2_QUANT=1` | `matmul_q4_wmma_gate_up_gelu_l2q`: `128 VGPR` (`Pre-Sched 116`), `0` spill, `30,720 B` LDS, `8 waves/SIMD`, `3,353 inst` | `IRIS_PROFILE=1` (`q4`, `MAX_T=4608`): eliminates `quantize_q4_act` (`82.80→0 ms`, net **`−47.51 ms`** on `gate_up+quant`, total `2,420.50→2,383.55 ms`); 4k A/B `mix`: `3,151.59→3,124.47 ms` (**`−27.12 ms`**) | `bitdiff=0`, `KL=0`, `tau=5.000` | **KEEP** |

- **Live `iris-serve` smoke test (`:18081`, `kv_slots=4 + DFlash + E1+E2+E3b+E4+E5`, `MAX_T=1024`):** Cold 4k (`4103 tok`) `3,815 ms`, shorter 2k prefix hit (`cached=2050/2060`, verifying `ctx_min` clamping) `737 ms`, append follow-up (`cached=2060/2077`) `241 ms` (`"Goodbye"`), `spec_tau=3.4`, `0` errors.
- **Window note:** `athena-llm.service` was stopped cleanly for profiling; the `n_predict=64` A/B loop saw `heap_budget=7.41 GiB` (auto-clamping `MAX_T` identically across arms), whereas `prof_q4_e1_e2` ran at `18.24 GiB` (`MAX_T=4608`, zero clamp). One transient `Q4 decode self-test failed` occurred during `task-170` and cleared immediately on re-run (`task-190`).
