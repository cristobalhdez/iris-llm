# Iris-llm Progress

> **CURRENT STATUS (Rev14.13, latest)**: D3a greedy DFlash speculative loop complete and critic-signed-off: decode-exact verify attention + scalar verify routing makes T-batch verify vs T1 sequential bit-exact (pregate maxdiff0/KV0 both Q4/Q8 T2/5/8); single-process 5×128 greedy equivalence 100% identity; forced rollback target/draft KV bitwise exact; pmin reference + determinism3 PASS. D3b perf landing1: draft q8 WMMA + bit-exact batched f32 kernel; D3a gates ALL PASS; chat gen24 spec 23.3 vs baseline19.4 t/s; 5x128 median faster (5.43 vs5.78s) but low-tau story/json slower; OOB T129/MAX_T512 PASS; Q8 WMMA16 draft kernel landed (draft ~16ms/cycle; pregate/gates/OOB PASS; chat 25.1 vs19.2 t/s; story still verify-bound); 3-run table/text-mode/next verify optimizations pending. Earlier Rev14: D0/D0b/D0c WMMA variants, D1 converter/loader/taps/encoder/inject, D2 draft block oracle; Phase Q offline frontier logs/phaseq/REPORT.md (outlier-channel/G32/FWHT roadmap). See docs/PERF_PLAN.md Rev14.12 for latest; text below is historical.

## Decode R1 + R3 + R4 + R5 + R6 (`+54–56%` Sampled, `+52.6%` @ 4k, `+6.9%` Greedy, `R2` Dropped) (2026-12-30)
- **Merged onto `main` after independent Command Code (`deepseek/deepseek-v4.1-flash`) static review (`VERDICT: PASS` on all 5 branches, 0 P0/P1) and clean-window GPU verification on `gfx1103` (`nemotron-q4mix-s2.iris` + `dflash-q8.iris`, `:18081`, `max_tokens=200`, `--max-seq 4096`):**
  - **R6 (`IRIS_LOGITS_CACHED=1`) — LANDED (default OFF):** scopes `HOST_CACHED` (`memtype[5]`) strictly to `b_logits` and `b_argmax` while keeping weights, KV caches, and activations in `DEVICE_LOCAL` (`memtype[4]`). Eliminates the greedy regression of `IRIS_READBACK_CACHED=1` (`37.01 → 40.61 t/s` alone) and improves sampled `code_s` (`29.07 → 39.33 t/s`, **`+35.3%`**).
  - **R1 (`IRIS_GPU_SPEC_SAMPLE=1`) — LANDED (default OFF):** `spec sample selftest rows_tested=40 PASS` after Fix #2 (`8f3677a`, CPU reference `softcap_ref` bug). Shaves `−1.6..−2.8 ms/cycle` off `R3+R4+R6`.
  - **R3 (`IRIS_FUSE_VERIFY_GATE_UP=1`) — LANDED (default OFF):** `bitdiff=0` (`y=0 qd=0 qm=0 cnt=0`), `−1.1..−1.3 ms/cycle` across all prompts.
  - **R4 (`IRIS_BATCH_VERIFY_ATTN=1`) — LANDED (default OFF):** `bitdiff=0 maxerr=0`, `−3.3 ms/cycle` short ctx, **`−10.9 ms/cycle` at `P=4060`** (`40.48 → 44.17 t/s` at identical `τ=4.29`).
  - **R5 (`IRIS_DFLASH_ADAPTIVE_NMAX=1`) — LANDED (default OFF):** CPU unit test `2343/0`; lifted `prose_s` `τ` (`2.62 → 2.82`) and `code_s` stacked to **`44.86 t/s`**.
  - **R2 (`IRIS_Q8_VERIFY_FAST=1`) — DROPPED / NOT MERGED:** passed `bitdiff=0` selftest, **but regressed `+71.9 ms/cycle` (`35.96 → 19.27 t/s`, `−46.4%`)** on `gfx1103`; left on branch `feat/decode-r2-q8-verify-fast` for reference only.
- **Clean-window A/B (`logs/audits/decode_opt/final_results/results.json`):**
  - `code_s` (`P=45`, `t=0.6`): `29.07 t/s` (`102.56 ms/cyc`) → **`44.86 t/s` (`69.51 ms/cyc`, `+54.3%`)**
  - `prose_s` (`P=36`, `t=0.6`): `25.35 t/s` (`102.35 ms/cyc`) → **`39.51 t/s` (`69.21 ms/cyc`, `+55.9%`)**
  - `code_g` (`P=45`, `t=0`): `40.78 t/s` (`72.01 ms/cyc`) → **`43.59 t/s` (`67.36 ms/cyc`, `+6.9%`)**
  - `long3k_s` (`P=4060`, `t=0.6`): `28.94 t/s` (`122.38 ms/cyc`) → **`44.17 t/s` (`80.61 ms/cyc`, `R3+R4+R6`, `τ=4.29`)**; `R1+R3+R4+R6` **`77.79 ms/cyc` (`−44.59 ms/cyc`)**.

## Decode R1: Opt-In `IRIS_GPU_SPEC_SAMPLE=1` Fused GPU Softcap + Speculative Rejection Sampler (default OFF, build-verified only; GPU selftest/A-B pending clean window)
- **Implemented on `feat/decode-r1-gpu-spec-sample` (not GPU-run yet because `athena-llm.service` on `:8081` holds the 780M UMA host):**
  - New shaders `src/shaders/spec_row_stats.comp` (7-pass fused softcap + grammar mask + NaN->-inf, 64 WGs/row exact top-K<=512 extraction with deterministic lowest-index tie collection) and `src/shaders/spec_reject_sample.comp` (single-WG bitonic sort + exact `Sampler::dist`/`sample_from`/`sample_residual` math with double `dexp` normalization, draft + verify/bonus modes).
  - `src/model.cpp`: opt-in buffer allocation (`b_spec_stats`, `b_spec_out` 256 B, `b_spec_rng`, `b_spec_in`, optional 9-row `b_gram_mask`), pipeline load fail-closed, startup `selftest_spec_sample` (>=32 seeded rows covering top_k 40/50, top_p 1.0/0.95, min_p 0/0.05, softcap 0/30, ties, all-`-inf`, NaN, grammar mask, +inf ties, temp<=0 greedy, keep==1, plus one full V=262144 row; fail-closed eligibility for top_k=0/>512/repeat!=1), plus **opt-in `IRIS_GPU_SPEC_SAMPLE=1`-only** copy elisions (skipped `lm_head_chunk` `start==0` staging copy and `draft_inject_features` `feat_row0==0` staging copy; default-OFF keeps the unconditional copies so the command stream is byte-identical to `main`), fused softcap deferral, and clean release of the spec buffers/pipelines when the selftest fails (small-vocab selftest now fails closed instead of returning unverified PASS).
  - `src/serve.cpp`: wired into the `IRIS_DFLASH_SAMPLED=1` loop with deterministic host-drawn `uniform01` words, `JsonGrammarGuard::build_allowed_bits` dual-masking (sequential per-row masked drafting when grammar is active with tiny draft-id readbacks and boundary truncation), fail-closed GPU-spec eligibility for `nmax > 15` / `nmax+1 > spec_rows` / `2*nmax+3 > 64` (CPU path fallback instead of mid-generation throws), and an optional `b_gram_mask` binding in `argmax_rows.comp`/`argmax_rows_from`; `IRIS_DFLASH_FAST_CYCLE` is disabled whenever a grammar is active so greedy grammar requests keep the single-pass `lm_head_rows_from(..., nmax_use, false)` path (one lm_head weight pass per cycle, not `nmax_use` re-streams).
  - Reviewer P1/P2 hardening: `spec_verify_sample` RNG guard now requires `rng_start + m + 2 <= 64` (overflow-safe) and `spec_draft_sample` also enforces `out_row0 + rows <= spec_rows`; `build_allowed_bits` comment documents the exact `any_finite` difference from `apply_mask()` (degenerate all-`-inf`/`NaN` allowed set only).
  - **Fix #2 (2026-12-30, clean-window GPU selftest diagnosis, `src/model.cpp` only):** the clean-window run failed closed on the very first grid row (`case=grid max|p_gpu-p_cpu|=0.0235`, `spec sample selftest rows_tested=0 FAIL`) and disabled `IRIS_GPU_SPEC_SAMPLE=1`. Root cause was in the selftest harness, not the shaders: `softcap_ref()` applied `cfg.softcap = 30` to the CPU reference whenever `cfg.softcap > 0`, ignoring the per-case `c.softcap` flag, while the GPU dispatch correctly received `sc = (c.softcap && cfg.softcap > 0) ? cfg.softcap : 0`. The first grid case (`top_k=40, top_p=1.0, min_p=0.0, softcap=false, seed=1`) was therefore compared against a softcapped reference, yielding exactly `max|p_softcap - p_nosoftcap| = 0.0235134` (reported `0.0235`). Fixed by threading the per-case `softcap` flag through `softcap_ref()` and all 4 call sites (state rows, target `ref0`/`ref1`, full-vocab). Faithful pure-CPU simulation of all 7 passes of `spec_row_stats.comp` + `spec_reject_sample.comp` (bitonic sort, `dexp`, top_p/min_p cutoffs, s2 normalization, draft + verify/residual/bonus, exact `Sampler::dist` reference): pre-fix reference reproduces `FAIL case=grid max|p_gpu-p_cpu|=0.0235134 rows_tested=0 FAIL`; fixed reference gives `rows_tested=40 PASS`, overall `max|p_gpu-p_cpu| = 2.98e-8 (< 1e-6)`, with cutoff/sampling boundary margins (`top_p 6.5e-5`, `min_p 1.0e-4`, `|u-acc| 4.0e-3`) far above fp rounding noise. No shader or tolerance change. Build (`iris-shaders iris-serve iris-run iris-bench iris-quantize iris-tokenize`) clean, `glslc + spirv-val` PASS on all shaders; **GPU selftest re-verification still awaits the next clean window** (no Vulkan/GPU binary was run for this fix).
  - Verification done: full target build (`iris-shaders iris-serve iris-run iris-bench iris-quantize iris-tokenize`) + `glslc + spirv-val` on all shaders, **0 warnings**; CPU-only math checks for `dexp` (`max rel 6e-12` on float inputs) and bitonic comparator; **GPU selftest execution and 50-cycle `/v1/chat/completions` A/B (`temp=0.6`, `json_schema`) are pending until `:8081` is stopped.**
  - **Pending A/B contract caveat:** the GPU path pre-draws `2*nmax_use+3` `uniform01()` words per cycle (using fixed indices and dropping unused words) and its tie order is deterministic lowest-id, while the CPU path consumes the RNG stream and its unstable value-only sort order on exact ties differently. Tokens are deterministic/lossless per path, but CPU-vs-GPU token identity is NOT guaranteed under exact ties — the clean-window A/B gate must check `tau`/latency/`PASS` markers (e.g. `*** PASS`, `delta(draft_ms+verify_ms) >= 14 ms/cycle`, `|delta_tau| <= 0.05`), not token-stream identity, and must run under a scrubbed environment (`env -u IRIS_*`) so inherited `IRIS_*` variables (e.g. `IRIS_DFLASH_SPEC=0`) do not change which path is exercised.

## Decode R5: Opt-In `IRIS_DFLASH_ADAPTIVE_NMAX=1` Confidence-Gated Dynamic Speculative Length `m in {0,1..7}` (default OFF, build + CPU-math verified only; GPU A/B pending clean window)
- **Implemented on `feat/decode-r5-adaptive-nmax`:**
  - New header `src/dflash_adaptive.hpp` (pure CPU, shared by `serve.cpp` and `scripts/test_dflash_adaptive.cpp`): strict `IRIS_DFLASH_CONF_MIN=theta_step,theta_chain,theta_bail` parser (defaults `0.20/0.08/0.12`, finite `(0,1]`, garbage warns + defaults); draft-side confidence gate `qmax0 < theta_bail -> m=0 T=1 scalar bailout`, else keep draft `r` while `qmax_r >= theta_step && chain >= theta_chain` (break on first miss, strict prefix); streaming `GateStepper` identical to batch `gate_draft_length()` (R1 outw `q_max[r]` hook); greedy margin `max1-max2` mapped by `1-exp(-margin)`; rolling 8-cycle bias-corrected EMA cap `nmax_ema in {2,4,7}` with promotion thresholds strictly below achievable acceptance at the lower cap (`1.25 < 2`, `3.0 < 4`) plus a 1-cycle cap-4 probe every 16 floor cycles (no permanent lock-in at cap 2).
  - `src/serve.cpp`: opt-in wiring in both DFlash loops. Pre-lm_head EMA cap clamped by explicit `IRIS_DFLASH_SPEC_NMAX` ceiling when set else block cap `min(block_T-1, MAX_T-1)` and `room = MAX_SEQ-cur_pos-1`; post-draft-lm_head gate uses ONLY draft rows (`max_p(qdist[r])` sampled; masked-row margin greedy) BEFORE target `forward()`; `m=0` uses the existing `vtoks={id_last}`, `T=1` verify forward + row-0 bonus + `draft_inject_features(...,1,...)` + `prefix_pool_commit(...,1,...)` path with `JsonGrammarGuard` `gsnaps[0]` masking/accept and `<channel|>` boundary logic unchanged; greedy fast-cycle (`IRIS_DFLASH_FAST_CYCLE=1`) stays fixed-nmax with a startup note (GPU `argmax_rows` untouched until R1/R5 merge); `SERVE_SEL_TRACE` appends `nmax_ema/ema/probe/bail/conf0` only when adaptive is ON; default OFF trace/loops unchanged and `MicroBatcher::finish_job` untouched.
  - **Verification done (no GPU binary executed; `athena-llm.service` on `:8081` untouched):** full target build (`iris-shaders iris-serve iris-run iris-bench iris-quantize iris-tokenize`) + `glslc + spirv-val` all shaders, **0 warnings**; standalone CPU test `scripts/test_dflash_adaptive.cpp` **2343 checks passed, 0 failed** (threshold parse/validation, sampled + greedy gate incl. bail/NaN/prefix/chain, stepper≡batch random sweep, EMA recovery 2→4→7 after 64 zero-acceptance cycles, probe cadence, ceiling/room clamps).
  - **Pending:** GPU clean-window 5-prompt gate (`notes_to_json`, `new_code`, `edit_code`, `json_list`, `story`; `temp=0` and `temp=0.6` vs fixed `nmax=4`/`7`, needs `IRIS_DFLASH_FAST_CYCLE=0` for adaptive greedy) once `:8081` is stopped; pass = greedy bit-identical to `nmax=4`, `story >= nmax=4`, `code/json >= +20%` vs `nmax=4`.

## Prefill E3b + E4 + E5 (`−1,154 ms` on `--prefix-reuse`, `bitdiff=0`, `VERDICT: PASS`) (2026-12-30)
- **Implemented, independently critic-reviewed (`VERDICT: PASS`, 0 P0 / 0 P1; all 4 P2 hardening items fixed), and GPU-verified (`logs/audits/prefill_opt/e3b_e4_e5/`, `glslc + spirv-val` + `0` warnings):**
  - **E5 (`IRIS_PREFIX_LAZY_DRAFT_KV=1`) — LANDED (default OFF):** tracks per-draft-slot contiguous valid range `[draft_kv_valid_lo, draft_kv_valid_hi)` and adds `ctx_min` clamping to `draft_attn_d128.comp` (`p_lo = max(p_lo, pc.ctx_min)`), allowing SWA pruning (`allow_swa_prune`) under `--prefix-reuse` and recovering Chunk-1 L23 cut under H6+E1 (`approx_tap36_now && draft_keep == 0 && prefill_tail_rows == 0`). Startup selftest includes NaN-poisoned `[0, ctx_min)` rows (`PASS`, `maxerr <= 8.9e-8`).
  - **E3b (`IRIS_Q8_WMMA_FAST_SCALE=1`, `matmul_q8_wmma_fast_scale.comp`) — LANDED (default OFF):** scale-only optimization (NO B-prefetch) replacing divergent 1-lane software `f16_to_f32` with 4-lane parallel `unpackHalf2x16` (gated on 65,536-pattern `f16_unpack_hw_ok`), split A/B loads, split `ras[2][8]` scope (`-8` peak live VGPRs), and skipped final-chunk trailing barriers. `RADV_DEBUG=shaderstats`: **`128 VGPRs` (`Pre-Sched 118`), `0` spills, `30,720 B` LDS, `8 waves/SIMD`, `1,637 inst` (`SALU 437→218`, `VOPD 58→150` vs base)**.
  - **E4 (`IRIS_FUSE_GATE_UP_L2_QUANT=1`, `matmul_q4_wmma_gate_up_gelu_l2q.comp`) — LANDED (default OFF):** keeps the `BM=128 × BN=32` 2-stage LDS ring K-loop verbatim, writes `coherent` FP32 `b_mlp` to L2, synchronizes the 4 WGs per `(gm, c)` via a lock-free `atomicAdd`/`atomicExchange` self-resetting counter, and has the 4th arriver quantize the L2-hot `128×128` tile directly into disjoint `(b_gate, b_up)` buffers using bit-identical `quantize_q4_act` math (`round_even`, `div_rn`, `f32_to_f16`). `RADV_DEBUG=shaderstats`: **`128 VGPRs` (`Pre-Sched 116`), `0` spills, `30,720 B` LDS, `8 waves/SIMD`, `3,353 inst`**. Startup selftest (`tiled gn=0`, `rowmajor gn=6`, zero row, back-to-back reset): `PASS (y=0 qd=0 qm=0 cnt=0)`.
- **GPU Measurements (`prompt_4096.txt`, `logs/audits/prefill_opt/e3b_e4_e5/`, vs `llama.cpp = 875.89 t/s`):**
  - **Clean `IRIS_PROFILE=1` (`n_predict=1`, `q4` `MAX_T=4608` / `mix` `MAX_T=2048`):**
    - `q4_e1_e2` `2,420.50 ms` → `q4_e1_e2_e3b_e4` **`2,383.55 ms` (`−36.95 ms`)**: **E4** eliminated `quantize_q4_act` (`82.80 → 0 ms`, net **`−47.51 ms`** on `gate_up + quantize`); **E3b** cut `top.ple_model_proj` `65.06 → 59.65 ms` (**`−5.40 ms`, `−8.3%`**).
    - `mix_e1_e2` `3,064.84 ms` → `mix_e1_e2_e3b_e4` **`3,040.11 ms` (`−24.73 ms`)**: **E3b** cut `matmul_q8_wmma` `621.60 → 604.26 ms` (**`−17.34 ms`, `−2.8%`**).
  - **4k A/B (`n_predict=64`, median of 2; note `hb=7.41 GiB` auto-clamped `MAX_T` identically across arms):**
    - `mix_e1_e2` `3,151.59 ms` (`1,294.58 t/s`) → **E3b** **`3,101.95 ms` (`−49.64 ms`, `bitdiff=0`, `tau=5.0`)** | **E4** **`3,124.47 ms` (`−27.12 ms`, `bitdiff=0`, `tau=5.0`)** | **E3b+E4** **`3,101.75 ms` (`−49.84 ms`, `bitdiff=0`, `tau=5.0`)**.
    - **`--prefix-reuse`:** `mix_pr_e1_e2` `4,219.90 ms` (`966.85 t/s`, `1.104×`) → **E5** **`3,106.70 ms` (`1,313.29 t/s`, `−1,113.20 ms` / `+35.8%`, `bitdiff=0`, `tau=5.0`)** | **E3b+E4+E5** **`3,065.26 ms` (`1,331.05 t/s`, `1.520×`, `−1,154.64 ms` / `+37.7%`, `tau=5.0`, `52/52` accepted)**.
    - **`H6 tap36`:** `mix_h6_e1_e2` `2,801.07 ms` (`1,456.59 t/s`) → **E3b+E4** **`2,758.65 ms` (`1,478.98 t/s`, `−42.42 ms`, `tau=4.333`)**.
    - **Note on `q4` 4k A/B under `hb=7.41`:** `q4_e1_e2` `2,418.26 ms` (`1,687.16 t/s`) vs `E3b` `2,445.02` / `E4` `2,452.45` / `E3b+E4` `2,450.10` (all `bitdiff=0`, `KL=0.00e+00`, slightly noisy under `auto-clamped MAX_T`; profile at full `MAX_T=4608` confirmed `−36.95 ms` net).
  - **Live `iris-serve` smoke test (`:18081`, `kv_slots=4 + DFlash + E1+E2+E3b+E4+E5`, `MAX_T=1024`):** Cold 4k (`4103 tok`) `3,815 ms`, shorter 2k prefix hit (`cached=2050/2060`, exercises `ctx_min` clamping) `737 ms`, append follow-up (`cached=2060/2077`) `241 ms` (`"Goodbye"`), `spec_tau=3.4`, `0` errors.
  - **Production `:8081` deployment (`athena-llm.service.d/iris.conf`):** Enabled all 5 flags (`IRIS_PREFILL_L23_CUT=1`, `IRIS_Q4_LDS_RING=1`, `IRIS_Q8_WMMA_FAST_SCALE=1`, `IRIS_FUSE_GATE_UP_L2_QUANT=1`, `IRIS_PREFIX_LAZY_DRAFT_KV=1`) live with `MAX_T=2048 MAX_SEQ=16384 kv_slots=4 draft=1` (`heap_budget=18.57 GiB`, `heap_used_ours=12.81 GiB`, zero auto-clamp, smoke reply `"OK"`).
  - **Un-clamped `q4` re-check (`clamped=False`):** `q4_e1_e2` `2,404.57 ms` (`1,696.77 t/s`, `1.937×`, `hb=12.95`) → **`q4_e1_e2_e3b` `2,388.66 ms` (`1,708.07 t/s`, `1.950×`, `−15.91 ms`, `hb=9.06`)** (subsequent rapid-fire `q4_e1_e2_e4` hit transient `radv/amdgpu` deferred GTT release `-4` on back-to-back startup).
  - **Skipped E6 (`fa2_d512_online_v5` restructure):** `fa2_d512_online_v5` is already at `86.6%` of peak DDR5 bandwidth (`2.15 GB/layer ÷ 80.92 GB/s = 26.6 ms` SoL vs `30.7 ms` measured); shrinking `Br` to `32` would double DRAM traffic.

## Prefill E1 + E2 (`> 2.0× llama.cpp` Q4, `1,450.64 t/s` prod exact taps) & E3 Revert (2026-12-30)
- **Implemented, Command-Code-reviewed (`VERDICT: PASS`, `deepseek/deepseek-v4.1-flash` high), and clean-window benchmarked (`heap_budget=19.3 GiB`, zero `auto-clamped`, `logs/audits/prefill_opt/e1_e2_e3/`):**
  - **E1 (`IRIS_PREFILL_L23_CUT=1`) — LANDED (default OFF):** stops layer `first_shared - 1` (layer 23, full `D=512`) right after its KV write, compacts active rows to `target_at_first_shared`, and recomputes `q_proj`/`q_norm`/`rope` only on surviving rows (breaks immediately when `target_at_first_shared == 0`). `IRIS_REF_ATTN=1` (`T=135`) exactness: `bitdiff=0`, `KL=0.0`, `kv_layer_diffs=0/48`.
  - **E2 (`IRIS_Q4_LDS_RING=1`) — LANDED (default OFF):** 2-stage `30,720 B` LDS ring (`matmul_q4_wmma_bk64_ring.comp`, `matmul_q4_wmma_gate_up_gelu_ring.comp`), halving barriers `4 → 2` per `G=128` group, replacing software `f16_to_f32` with hardware `unpackHalf2x16` (backed by exhaustive 65,536-pattern GPU selftest `f16_unpack_check.comp`, `mismatch=0`), and hoisting stepped pointers. RADV shaderstats: both ring kernels stay at **`128 VGPRs`, `0` spills, `30,720 B` LDS**. Bit-exact (`bitdiff=0`, `KL=0`).
  - **E3 (`IRIS_Q8_WMMA_PF=1`, `matmul_q8_wmma_pf.comp`) — REVERTED:** passed `VERDICT: PASS` and selftest (`bitdiff=0`), and saved `−14.19 ms` on `q4`, **but regressed `+238.68 ms` (`1,344.37 → 1,246.35 t/s`) on `nemotron-q4mix-s2 + DFlash`**. `RADV_DEBUG=shaderstats` confirmed B-prefetch doubled both registers (`112 → 224 VGPRs`, `Pre-Sched 52 → 135`) and LDS (`13,312 → 30,720 B`), cutting occupancy on `gfx1103` across Q8 `q/k/v` + `PLE` projections. Cleanly reverted; follow-up idea: scale-only 4-lane `unpackHalf2x16` fix without B-prefetch.
- **Clean-window 4k A/B (`prompt_4096.txt`, `n_predict=64`, vs `llama.cpp = 875.89 t/s`):**
  - **`nemotron-q4.iris` (`MAX_T=4608`):** base `2,542.66 ms` (`1,604.62 t/s`, `1.832×`) → E1 **`2,362.76 ms` (`1,726.79 t/s`, `−179.9 ms`)** | E2 **`2,389.65 ms` (`1,707.36 t/s`, `−153.0 ms`, `bitdiff=0`)** | **E1+E2: `2,315.28 ms` (`1,762.21 t/s`, `2.012× llama.cpp`, `KL=4.07e-9`, `exact64=True`)**.
  - **`nemotron-q4mix-s2.iris + DFlash` (`MAX_T=2048`):** base `3,034.89 ms` (`1,344.37 t/s`, `tau=5.0`) → E1 **`2,966.77 ms` (`1,375.24 t/s`, `−68.1 ms`, `bitdiff=0`)** | E2 **`2,954.55 ms` (`1,380.92 t/s`, `−80.3 ms`, `bitdiff=0`)** | **E1+E2: `2,812.55 ms` (`1,450.64 t/s`, `−222.3 ms`, `bitdiff=0`, `tau=5.0`)** | **`E1+E2` (`--prefix-reuse`): `3,905.94 ms` (`1,044.56 t/s`, `−122.2 ms`, `bitdiff=0`, `tau=5.0`)** | **`E1+E2+H6` (`tap36`): `2,596.98 ms` (`1,571.05 t/s`, `−437.9 ms`, `KL=1.48e-9`, `tau=4.333`)**.
  - *(Reference note: `q4_e1_e2_e3` measured `2,257.62 ms` / `1,807.21 t/s` before E3 revert; E3 was reverted solely because `q4mix-s2` is the production model and regressed `+238.7 ms`.)*

## Prefill Breakthrough Beyond 917 t/s → **1,648.75 t/s** (`1.882×` `llama.cpp`) & **H8 Fuzzy Prefix (`5.78×`)** (2026-12-29)
- **H8 (`IRIS_SERVE_FUZZY_PREFIX=1`, `149848d`) — LANDED (`VERDICT: PASS` by Command Code `deepseek/deepseek-v4.1-flash` high):**
  - Opt-in controlled-approx 2-segment differential KV reuse via `kv_rope_shift_f16.comp` (exact half-split $R(\Delta)$ + bit-exact NoPE preservation, overlap-safe chunked shift via `b_mlp`, bounded `O(N)` rolling-hash matcher, per-slot `draft_kv` support).
  - **Clean-window CLI suite (`nemotron-q4mix-s2.iris + DFlash`, `kv_slots=1`, 100% `top1`, 100% `exact32`):**
    - `a1_early_d0_h512`: `4,066.0 → 757.6 ms` (**`5.37×`**), `Δ=0`, `saved=3,410`, `KL=9.43e-8`, `τ=5.000→5.000`.
    - `a1_early_d0_h1024`: `4,066.0 → 1,246.7 ms` (**`3.26×`**), `Δ=0`, `saved=2,898`, `KL=1.49e-7`, `τ=5.000→5.000`.
    - `a2_mid_d0_h512`: `4,179.2 → 784.1 ms` (**`5.33×`**), `Δ=0`, `saved=2,180`, `KL=3.31e-7`, `τ=5.000→5.000`.
    - `b1_ins_dp_h512`: `4,196.8 → 777.1 ms` (**`5.40×`**), `Δ=+39`, `saved=3,416`, `KL=3.25e-7`, `τ=5.000→5.000`.
    - `b1_ins_dp_h1024`: `4,196.8 → 1,244.4 ms` (**`3.37×`**), `Δ=+39`, `saved=2,904`, `KL=1.96e-7`, `τ=5.000→5.000`.
    - `b2_del_dm_h512`: `4,050.7 → 701.4 ms` (**`5.78×`**), `Δ=-38`, `saved=3,378`, `KL=4.06e-7`, `τ=5.000→5.000`.
    - `c_athena_tpl_h512`: `2,590.3 → 949.4 ms` (**`2.73×`**), `Δ=-256`, `saved=1,643`, `KL=0.1108`, `top1=100%`, `τ=3.200→3.556`, `exact32=True`.
  - **Live `iris-serve` (`kv_slots=4 + DFlash + IRIS_SERVE_FUZZY_PREFIX=1` on `:18081`):** `fuzzy_prefix_hits=6`, `fuzzy_saved_tokens=15,646`, `spec_tau=4.150`.
- **Clean-window 4k benchmark (`heap_budget=19.30 GiB`, zero auto-clamp, 100% `EXACT_MATCH`, see [docs/PREFILL_BEYOND_917_ROADMAP.md](./docs/PREFILL_BEYOND_917_ROADMAP.md)):**
  - **`nemotron-q4.iris` 4k (`MAX_T=4608`):** `914.80 t/s` (`4,477.7 ms`) → **`1,541.60 t/s`** (`H1`, `e8634d6`) → **`1,559.90 t/s`** (`+ H1-PLE`, `5b69bac`) → **`1,624.39 t/s`** (`+ FA2 Online V5`, `acbbbdb`, `bitdiff=0`, `fa2_d512` **`246.5 → 122.6 ms`, `2.01×` faster!**) → **`1,648.75 t/s` (`2,484.3 ms`, `1.882×` `llama.cpp` `875.9 t/s`!)** (`+ IRIS_PLE_PROJ_Q8=1`, `−75.5 MiB` VRAM, `EXACT_MATCH`).
  - **`nemotron-q4mix-s2.iris` + DFlash 4k (`n_predict=64`, production model):**
    - Current `:8081` (`MAX_T=512`): `666.16 t/s` (`6,148.7 ms`).
    - Stack (`MAX_T=2048`) + `H1` + `H1-PLE` + `IRIS_PLE_PROJ_Q8=1` + **`FA2 V5`**: **`1,327.45 t/s` (`3,085.6 ms`, `1.99×` faster)**, `EXACT_MATCH` on all 64 tokens, **`SPEC_STATS tau=3.706` (`46/68`) identical**!
    - **`+ H6` (`IRIS_PREFILL_DFLASH_APPROX_TAP36=1`):** **`1,501.19 t/s` (`2,728.5 ms`)** CLI / **`1,457.73 t/s` (`2,809.8 ms` vs `4,005.7 ms` / `1,022.6 t/s` without H6 = `+42.6%` faster with `--prefix-reuse`!)**, `EXACT_MATCH` across all 64 tokens (`0.000` target KL; draft `tau` `3.706 → 3.000`, net `−849 ms` faster end-to-end on 4k + 64 tok).
  - Independent reviews: `H1/H2/H5-LPT` `VERDICT: PASS` (OpenCode `deepseek-v4.1-flash` high); `H1-PLE/PLE_Q8`, `FA2 V5`, `H6` (plus `H3`/`H4`/`H7` before revert) all **`VERDICT: PASS`** on **Command Code (`deepseek/deepseek-v4.1-flash` high)**.
- **Negative real-silicon experiments measured & reverted (documented in [docs/PREFILL_BEYOND_917_ROADMAP.md](./docs/PREFILL_BEYOND_917_ROADMAP.md)):**
  - `H2` (`IRIS_Q4_SWIZZLE=auto|4`): **−4.1% to −7.7%** on 780M (evicts shared `A` rows from 2 MB L2; default OFF).
  - `H3` (`matmul_q4_wmma_gate_up_gelu_quant_q4`, `BM=64×BN=128`): doubled group barriers (`8` vs `4`) & halved `B` reuse → **−17.5%**; reverted.
  - `H4` (`matmul_q8_wmma_bk64`, `BK=64`): doubled barriers & lost 8-thread coalesced Q8 loads vs `BK=128` → **−4.2%**; reverted.
  - `H7` (`fa2_d512_online_v5_prune`, `thresh=9.0`): 64-row union gate (`OR` across 16 tokens × 4 heads) rarely prunes full blocks at 4k, costing `+14.6 ms` (`122.6 → 137.2 ms`) vs pure `FA2 V5` + minor output diff; reverted.
  - `H6 All-Layers` (`IRIS_PREFILL_SPARSE_MLP=1`, 3-phase `gate_mask → up_sparse → bk64_sparse`, `VERDICT: PASS` by Command Code): dense `q4` baseline `2,541.45 ms` (`1,605.39 t/s`). Breaking even requires `54.7%` `up_skip` / `47.0%` `down_g_skip` (`rms eps=0.25`: `1,635.91 t/s`, `+1.90%`) where **`wikiKL=15.49`, `wikiTop1=0.78%`**. At the only `KL <= 0.01` point (`max eps=0.50`: `wikiKL=0.0069`, `wikiTop1=96.88%`), tile sparsity is only `0.19%`/`0.02%` and prefill regresses to `1,206.63 t/s` (**−24.84%**); cleanly reverted.

## Bug Audits & Hardening Waves 1–4 (`main` @ `8e56870`, 2026-12-28)
- **Live on `<PROD_LLM_SERVICE>` (`:8081`):** running **`8e56870`** (Waves 1–4 ALL live; `load_ms=37122.3`, `heap_used_ours=11.34 GiB / 18.56 GiB`, `kv_slots=4`, `IRIS_SERVE_JSON_GRAMMAR=1 build_ms=11.2`, **`0` `SERVE_ERROR`, `0` `WARN`**).
  - Live 6-workload benchmark (2026-12-28 11:34 CST, `6/6` PASS, `evict=0`, `spec_tau=3.532`, `accept_rate=63.7%`):
    - `A_cold_schema_A` (`temp=0.6`, `json_schema`): `pt=259`, `pf=524.7 ms`, `ct=233`, **`29.55 t/s`** (`tau=3.192`, `acc=55.4%`).
    - `B_warm_schema_A` (`temp=0.6`, `json_schema`, prefix hit): `cached=233/253`, `pf=166.3 ms`, `ct=201`, **`34.15 t/s`** (`tau=3.722`, `acc=69.0%`, `108.84 ms/cycle` vs `108.77 ms/cycle` pre-Ola-4 → **0.06% delta, zero overhead**).
    - `C_cold_schema_B` (`temp=0.6`, `json_schema`, shared 110-tok schema header): `cached=110/254`, `pf=362.0 ms`, `ct=146`, **`30.56 t/s`** (`tau=3.318`, `acc=58.3%`).
    - `D_multislot_A` (`temp=0.6`, `json_schema`): `cached=110/249`, `pf=318.7 ms`, `ct=14`, **`31.66 t/s`** (`tau=3.500`, `acc=62.5%`).
    - `E_greedy_code` (`temp=0.0`, no grammar): `pt=42`, `pf=131.2 ms`, `ct=256`, **`55.75 t/s`** (`tau=4.197`, `acc=79.9%`, slot `1`).
    - `F_sse_utf8` (`temp=0.6`, `stream=true`, accents + `🚀`): `pt=50`, `pf=134.7 ms`, `ct=256`, **`30.99 t/s`** (`tau=3.321`, `acc=58.0%`, `247` valid JSON SSE events, slot `2`).
  - Prior `3c6ac93` smoke test (11:18 CST, `0` errors/warnings): `/v1/models` PASS (`5 ms`), `json_schema` cold `6.17 s` (`tau=3.923`), warm `cached=236/256` `35.32 t/s` (`tau=3.856`, `108.77 ms/cycle`), SSE UTF-8 PASS (`185` events).
- **Component audits completed (`logs/audits/`):**
  - HTTP server (`serve.cpp` / `json_grammar.hpp`): `serve_bug_audit_minimax.md` → `serve_bug_audit_validated.md` (11 `CONFIRMED`, 3 `PARTIAL`, 1 `FALSE_POSITIVE` `BUG-28`).
  - Engine core (`model.cpp` / `draft.cpp`): `audit_engine_minimax.md` (`ENG-1..10`; `ENG-10` confirmed SAFE by Audit B).
  - Quantization / Tokenizer / Sampler / JSON: `audit_qts_minimax.md` → `audit_qts_validated.md` (18/18 `CONFIRMED`, 0 false positives).
  - Vulkan runtime & 16 shaders: `audit_vulkan_opencode.md` (`VK-1..7`, `SH-1..8`).
- **Hardening commits & independent reviews:**
  - **`685a860` (Ola 1 — P1):** `ENG-3` (per-slot draft KV + tail-only `reset_draft_kv_from`), `BUG-1` (sampled DFlash `kv_slot` + `prefix_pool_commit`), `BUG-3` (repair retry accounting replacement), `BUG-2` (`MicroBatcher::emit_token` pre-cancel). OpenCode Go review fixed `total_ms` + draft slot args before commit.
  - **`5c0d140` (Ola 2 — P1):** `VK-2` (non-coherent flush/invalidate + overflow-safe bounds), `SH-1` (`IN <= 10240u` guards on sparse Q4 shaders), `ENG-1` (`b_scores` sized for `ref_dec_attn`), `ENG-2` (draft bounds). OpenCode Go **`VERDICT: PASS`** (`0 P0, 0 P1`); **CommandCode combined Ola 1+2 review** (`ola1_ola2_review_cmdcode.md`): **`VERDICT: PASS`** (`0 P0, 0 P1`).
  - **`7ae8f76` (Ola 3-A — P2):** `BUG-4/5/7/14/23/24`, `QTS-1..5/7`. OpenCode Go review (`ola3a_review_opencode.md`) caught 1 P1 + 7 P2s (`utf8_safe_prefix_len` downstream, malformed UTF-8 in `Utf8StreamBuffer`, fp16 finite clamping, `ToolOutputParser::Start` ws skip, `WaitingStart` empty piece, `repeat_penalty` finite/positive guard, `MAX_HEADER_BYTES + 3`, `added_tokens` int64 check + `1<<21` cap) → **ALL fixed**; `test_json_grammar`, `test_ola3a_qts`, `test_ola3a_fixes` (6/6) PASS; **OpenCode Go re-review (`ola3a_final_review_opencode.md`): `VERDICT: PASS` (`0 P0, 0 P1, 0 P2`)**.
  - **`0707102` (Ola 3-B — P2):** `VK-1/3/4/6`, `SH-2/5`, `SH-1` sibling (tiled Q4 `T=1` `in <= 10240u`), `ENG-4..7`, `QTS-6`, `BUG-6/8`, `BUG-2` P2 (`decode_step` cancel check). CommandCode review (`ola3b_review_cmdcode.md`) caught 2 P0/P1s (`finish_job` by-value aliasing crash + `finish_reason="stop"`, `decode_ring_greedy` `in_flight_fence` teardown before `vkDestroyFence`) + 5 P2s (`submit_wait` waiting on `in_flight_fence`, streaming tools `reasoning_parse=false` stop filter, repair retry `safe_msgs`, `VK-6` checks before object creation + catch cleanup, `Model::~Model()` nulling `draft->ctx` if device null) → **ALL fixed**; `glslc + spirv-val` PASS on both edited shaders; all 6 targets built cleanly; `test_ola3b` (5/5) + all Ola 3-A suites PASS. **OpenCode Go re-review (`ola3b_final_review_opencode.md`, 58 s): `VERDICT: PASS` (`0 P0, 0 P1, 0 P2`).**
  - **`48f07d3` (Ola 4 — P3):** `SH-3/4/6/7/8`, `VK-5/7`, `ENG-8/9`, `BUG-10`, `QTS-8..13/15..18` (deliberately skipped `BUG-11` non-microbatch accept loop threading and `BUG-30` `preserve_thinking=false` default). Fixed `O(N^2)` → `O(N)` `parse_object` duplicate-key check (`tokenizer.json` load `>90 s → 0.394 s`) and all 5 OpenCode Go review findings (`ola4_review_opencode.md`: `decode_ring_greedy` `max_tokens==1` returns `true`, all **19/19** shader copies updated to `e < -25`, `OutGuard::created` + top-level `try/catch` in `quantize.cpp`, `data_offsets == numel * itemsize`, `read_text_file` short EOF / `SEEK_SET`). All 79 shaders `glslc + spirv-val` PASS; `iris-serve` built with **0 warnings**; `test_ola4`, `test_ola3a_qts`, `test_json_grammar` PASS. **OpenCode Go re-review (`ola4_final_review_opencode.md`, 33 s): `VERDICT: PASS`.**

## Pod #30 — Constrained JSON Schema Grammar & Serving Fixes (`main` @ `5633431`, 2026-12-28)
- **Live on `<PROD_LLM_SERVICE>` (`0.0.0.0:8081`):** `IRIS_SERVE_JSON_GRAMMAR=1` enabled alongside `IRIS_SERVE_DFLASH=1`, `IRIS_DFLASH_SAMPLED=1`, `IRIS_SERVE_PREFIX_SLOTS=4` in `<SYSTEMD_DROP_IN>/iris.conf`.
  - Startup: `IRIS_SERVE_JSON_GRAMMAR=1 active (vocab=262144 open=100 close=101 ws=97 dig=20 str_spec=1364 build_ms=11.2)`, `load_ms=37504.1`, `heap_used_ours=10.40 GiB / 18.57 GiB`.
  - Live `email_audit` `json_schema` smoke test (`temp=0.6`, `think=true`): **`PASS` on attempt 1 (`0` repair retries, `0` warnings)**, `reasoning_len=1416`, `506` tok / `15.355 s` (**`32.95 t/s`**), `tau=3.621`, `accept_rate=65.8%`, `email_role="statement_or_reminder"`.
- **Merged commits:**
  - **`b17893a`** (`fix(serve)`): randomize unset `seed` (thread-safe `steady_clock` + splitmix64 counter so `temp=0.6` retries never repeat identically every 15 min), cap repair retry `temp <= 0.2` with mixed seed, and add string-aware `extract_balanced_json_object()` in `check_rf`. **Immediate production result:** unblocked all 3 stuck `email_audit` emails (`mail_37a9362c72af167c`, `mail_9cbab8a0256cbdf7`, `mail_590aac3af97986df`) on the first patrol run (`22:07 CST`, all `verified=true`, `err=""`), bringing emails since `2026-12-25` to **`31/31` scanned (`0` pending)**.
  - **`5633431`** (`feat(serve)`, **Pod #30** `serve-json-schema-constrained-grammar`): opt-in **`IRIS_SERVE_JSON_GRAMMAR=1`** ([json_grammar.hpp](./src/json_grammar.hpp) + [serve.cpp](./src/serve.cpp)):
    - Byte-exact RFC 8259 JSON Schema automaton (`object`, `properties`, `required`, `additionalProperties`, `array`, `string`, `number`, `integer`, `boolean`, `null`, `enum`, `anyOf`, type arrays, nested objects; fails closed on `oneOf`, `enum: []`, non-object root, `>64` props, depth `>=64`).
    - Lazy thinking guard (`WaitingStart` → `InThought` → `Active` after `<channel|>` id `101` or split text fallback; leaves `<|channel>thought ... <channel|>` 100% unconstrained; detects mid-thought prompts ending in `<|channel>thought\n`).
    - DFlash lockstep dual-masking (`S[0..m]` snapshots for sampled `q_i`/`p_i` and greedy host paths) with `Tacc` rollback and cross-boundary truncation at `<channel|>`. Bypasses `greedy_gpu`/`fast_cycle` safely when active.
    - **EOS (`<turn|>`, `<eos>`) allowed ONLY in `Done` state** (blocks trailing characters mathematically).
    - **OpenCode Go DeepSeek v4.1 Flash MAX review:** caught **3 P1s** (`nodes[-1]` OOB on nested boolean `false` schema, `IRIS_SERVE_MICROBATCH=1` race bypassing `MicroBatcher`, `ObjKeyBody` escaped quote `\"` + `accept()` ignoring rejection) and **6 P2s** (free-form key RFC 8259 escapes, `"\n` closing token dropped in `is_pure_str_body`, `WaitingStart` whitespace transition, split `<channel|>` trailing bytes, mid-thought prompt init, fail-closed schema subset gaps). **ALL fixed and verified with regression tests.**
- **Measured CPU latency (`V=262,144`, real `email_audit` schema):**
  - `vocab build`: **`9.8 ms`** (once at startup)
  - `compute_allowed_bitset`: **`0.150 ms/tok` avg**, **`0.996 ms` max**
  - Full `apply_mask` (bitset + `262k` float `-INF` mask): **`0.243 ms/tok` avg** (`4.1×` under `1 ms/tok` budget)
- **Host hygiene (2026-12-27):** removed stale `<LOCAL_AGENT_USER>` crontab (`run_t1024_cron.sh` firing every minute since Dec 25 without `logs/pft_t1024.done`, plus missing `gpu/launch.sh`) and deleted `/tmp/pft_t1024.lock`; cleared stale `failed` state on `<PROD_DAILY_SERVICE>` (HTTP 503 during swap load). Overnight check (2026-12-28): **10/10 Athena services/timers active, `0` failed, `0` LLM warnings/errors, `31/31` emails scanned.**

## Waves 15–17 & Athena Production Swap (`main` @ `c3517eb`, 2026-12-27)

### Production Status (`<PROD_LLM_SERVICE>` on `0.0.0.0:8081`)
- **LIVE ON `iris-serve`** via systemd drop-in `<SYSTEMD_DROP_IN>/iris.conf` (original unit file untouched):
  - Model: `models/iris/nemotron-q4mix-s2.iris` (`5.89 GB`) + `models/iris/dflash-q8.iris` (`IRIS_SERVE_DFLASH=1`, `IRIS_DFLASH_SAMPLED=1`, `IRIS_SERVE_PREFIX_SLOTS=4`).
  - CLI: `build/iris-serve --model .../nemotron-q4mix-s2.iris --tokenizer .../tokenizer.json --alias nemotron-3.5-bolt-e4b --max-seq 16384 --reasoning-format deepseek --host 0.0.0.0 --port 8081 --allow-prod-port` (`WorkingDirectory=<REPO_ROOT>` required because `src/model.cpp:3013` loads `"models/iris/dflash-q8.iris"` relative to CWD).
  - Startup `38s`; `heap_used_ours=10.40 GiB / 18.56 GiB`; `~15 GiB` available RAM.
  - Telemetry: **68+ real requests served, 0 errors/warnings**; with `IRIS_SERVE_PREFIX_SLOTS=4`, alternating Athena prompts hit **`85%–96%` prefix-KV cache hit** (`prefill 0.67–2.06 s`, `decode ~27–30 t/s`).
  - **1-command rollback to `llama-server`:** `sudo rm <SYSTEMD_DROP_IN>/iris.conf && sudo systemctl daemon-reload && sudo systemctl restart <PROD_LLM_SERVICE>`

### Merged Commits (Waves 15–17)
| Commit | Feature / Branch | Review (OpenCode Go DeepSeek v4.1 Flash) | Result |
|---|---|---|---|
| `aefce87` | **Wave 15-A** (`feat/wave15a-serve-eos-reasoning`): `<turn\|>` EOS, `<\|channel>thought` → `reasoning_content` (non-stream + SSE), `--alias`, `--reasoning-format`, `stop` | `t_9487044d` **PASS** | `scripts/serve_athena_parity_gate.sh` PASS (incl. smoke + dflash gates) |
| `30e8e26` + `2dba0c3` | **Wave 15-B + Fix** (`feat/wave15b-serve-tools`): OpenAI `tools`/`tool_choice`/`tool_calls`/`role:"tool"`/`response_format`, P1 multi-round reasoning fix (scan from **LAST** assistant `tool_calls`), 64-level depth cap | `t_2218f00f` caught P1 → `t_676fb9bb` **PASS** (0 blockers, 74s) | `scripts/serve_tools_gate.sh` PASS; single-turn marker leak fixed |
| `56c0401` + `c338fcd` | **Wave 15-C** (`wt/t_d7b59065`): `docs/ATHENA_READINESS.md` + 665-tensor WERR attribution + §3 accuracy/tool-call table | Done (`t_d7b59065`, `t_5c15d5a2`) | **90.4%** of `q4` error = `PLE per_layer_projection`, **7.9%** = `attn.q_proj` (**98.3% total**) |
| `9dd6150` | **Wave 16-A** (`feat/lab-option-a-sparse-down-transposed`, Pod #25): opt-in `IRIS_MLP_GATE_UP_FUSED=1` fused `T=1` `gate+sparse_up` (`matmul_q4_gate_up_sparse.comp`) | `t_d61382b8` **PASS** (0 P0/P1) | `bitdiff=0` (50.3 MB); sequential `23.33 → 23.42 t/s` standalone |
| `b249091` | **Wave 16-B** (`feat/lab-beyond-bandwidth-vq-and-apu-coexec`, Pod #26): opt-in `IRIS_DECODE_RING=1` two-slot decode CB ring | `t_1256cbf9` **PASS** (0 P0/P1) | 15/15 exactness (`bitdiff=0`); sequential `23.33 → 23.87 t/s` (+2.31%); **16A+16B = `24.03 t/s`** (`1.113x` vs `llama.cpp` `21.59`) |
| `a08190e` | Merge-seam fix in `src/serve.cpp`: `decode_ring` callback uses `st.eos_ids` before decode + `cancelled()` | Build clean | Clean merge of Waves 15-A/B + 16-A/B |
| `051d36f` + `7aa8225` | **`q4mix`** (`feat/q4mix-quantize`): `--preset q4mix\|q4mix-s1\|q4mix-s2\|q4mix-s3` in `src/quantize.cpp` + `scripts/q4mix_kl_eval.py` (fixed P1 SHA-256+mtime cache key, `preset_seen`/`keep_q8_seen`, pooled percentiles, chunked `--encode`) | `task-1687` caught P1/P2s → all fixed (`5/5` CLI `rc=2` PASS) | Exported `nemotron-q4mix.iris` (`5.75 GB`), `nemotron-q4mix-s2.iris` (`5.89 GB`), `nemotron-q4mix-s3.iris` (`6.47 GB`) |
| `67944a6` | **`w.down_T` v2** (`feat/sparse-down-T`): opt-in `IRIS_SPARSE_DOWN_GATE=1` exact column-transposed `w.down_T` (0 re-quant error) + v2 ordered 1,280 B bitmask (`gelu_mul_compact.comp` + `matmul_q4_sparse_down.comp`, zero atomics, `findLSB`) | `task-1738` **PASS** (0 P0/P1/P2) | **`u05_d05`: `27.06 t/s`** (+12.9% vs dense `23.96`, **+25.3% vs `llama.cpp`**), `72.8%` `w.down_T` skip, `PASS_391` |
| `5c4a160` + `8ccb419` | **`q8` verify fix** (`feat/q8-verify-fast`): route `Q8_0` in `verify_decode_attn` through bit-exact `p_matmul_q8_wmma16` (`T=2..16`) / `p_matmul_q8_tbatch` (`T=2..8`) + `IRIS_Q8_VERIFY_MODE=0\|1\|2`, respects `IRIS_NO_WMMA=1`, `IN<=16384`, selftest `T=3 IN=96 OUT=37` | `task-1778` 0 P0/P1 + 4 P2s → all fixed | **`EXACT` on 5/5 models**: `q4mix` `28.06→45.29` (**1.61×**), `q4mix-s2` `22.83→44.30` (**1.94×**), `q4mix-s3` `11.85→37.18` (**3.14×**), `q4bal` `14.29→42.19` (**2.95×**), `q4` `49.44→49.87 t/s` |
| `2006ae6` + `11c4074` | **`response_format=json_schema`** (`feat/serve-json-schema`): schema prompt inject (`messages[0]` system/developer), `validate_schema_supported` (rejects `$ref`/`$defs`/`allOf`/`not`/`const`/`pattern`), `validate_json_schema`, `sanitize_control_markers`, `strip_json_fences`, 1 bounded repair retry on non-stream + tools (`tcs.empty()`) with full `usage`/`timings` accumulation | `task-1846` caught P1/P2s → all hardened (0 new warnings) | **18/18 PERFECT (0 errors)** on real-schema Athena shadow eval |
| `87f7eb4` | **`--allow-prod-port`** (`src/serve.cpp`): opt-in flag unblocking **only** port `8081` (keeps `8082/4100/8005` blocked) | Live smoke PASS | Enabled `<PROD_LLM_SERVICE>` swap |
| `6ea4bed` + `c3517eb` | **Wave 17-A `FWHT-Q3`** (`feat/lab-option-b-fwht-q3-iris-v2`, Pod #27): opt-in `IRIS_FWHT_Q3=1`, `.iris` v2 `Q3_AFFINE_G128` (`52 B/128`, dtype id `5`), `--fwht-q3-mlp`, 4 shaders (`fwht_g128.glsl`, `fwht_rt.comp`, `fwht_quantize_q4_act.comp`, `matmul_q3.comp`); fixed P1 (`draft.cpp:50` v1/v2 compat), v1 default when no Q3, `memcpy` in `unpack_q3_u128`, Q3 restricted to `mlp.gate_proj`/`up_proj` | `t_0c080067` caught P1 → `t_a2c75a37` **PASS** (0 P0/P1/P2) | Exported `nemotron-q4mix-s2-fwhtq3.iris` (`5.3 GiB`, −276 MB); selftests PASS; `wiki KL = 0.9039` vs `q4mix-s2` `0.4211` (pure 3-bit physics, keep `q4mix-s2` in prod) |

### Key Benchmarks & Evaluations (2026-12-27)
- **Clean sequential Wave 16-A/B (`n=128`, `nemotron-q4.iris`):** `base_dense` `23.33` → `16A` `23.42` (+0.39%) → `16B` `23.87` (+2.31%) → **`16A+16B` `24.03 t/s`** (+3.00%, `1.113x` vs `llama.cpp` `21.59`) → **`16A+16B+eps=0.10` `25.46 t/s`** (+9.13%).
- **CPU/GPU Governor A/B on `target-host` (`amd-pstate-epp`):**
  - `ProfA` (`powersave` + `balance_performance` + boost `1` + GPU DPM `auto`, **current 24/7 default**): `24.00 t/s` base, `49.30` DFlash.
  - `ProfB` (`powersave` + `performance` + GPU DPM `auto`): `24.06` (+0.25%).
  - `ProfC` (`performance` + `performance` + GPU DPM `high`): `24.38` (+1.58%), `49.61` DFlash (+0.63%). Gain is mostly GPU DPM `high`; keep `ProfA` 24/7.
- **`w.down_T` v2 sweep (`IRIS_SPARSE_DOWN_GATE=1`, `ProfA`, `16A+16B`):**
  - `dense` `23.96 t/s` (`PASS_391`) | `v2_exact` (`u=0, d=0`) `22.29` (`0.58%` skip) | `u00_d05` `26.18` (`72.2%`, `PASS_391`) | **`u05_d05` (safe sweet spot) `27.06 t/s` (`72.8%`, `PASS_391`, +12.9% vs dense, +25.3% vs `llama.cpp`)** | `u05_d10` `28.30` (`86.2%`, borderline `PASS_391`). Higher thresholds (`u00_d10..u15_d15`, `27.49–31.66 t/s`) degraded/looped.
- **`q4mix` KLD/PPL (`logs/q4mix_kl/summary.json`, `wiki` = 2×512 tok vs `q8.iris`):**
  - `q8`: `vsGGUF KL=0.0701`, `gTop1=92.97%`.
  - `q4` (`5.56 GB`): `T5=1.3994`, `T64=5.2349`, `wiki=1.3908`, `top1=61.52%`, `top5=87.99%`, `vsGGUF=1.2259`, `base=23.98`, `DFlash=49.87`.
  - `q4-out1` (`5.62 GB`): `T5=0.5737`, `wiki=0.6843`, `top1=73.05%`, `top5=96.29%`.
  - `q4mix` (`5.75 GB`): `T5=0.4465`, `wiki=0.5623`, `top1=75.88%`, `top5=97.07%`, `base=21.92`, `DFlash=45.29` (was `28.06`).
  - **`q4mix-s2` (`5.89 GB`, prod `:8081`)**: `T5=0.3082`, `T64=2.9576`, `wiki=0.4211` (**−69.7%**), `top1=78.81%`, `top5=97.95%`, `vsGGUF=0.4044`, `base=20.90`, `DFlash=44.30` (was `22.83`).
  - `q4mix-s3` (`6.47 GB`): `T5=0.2041`, `wiki=0.3262` (**−76.5%**), `top1=81.84%`, `top5=98.24%`, `vsGGUF=0.3094`, `base=17.92`, `DFlash=37.18` (was `11.85`).
  - `q4bal` (`6.46 GB`): `T5=0.9714`, `wiki=0.9265`, `top1=68.26%`, `DFlash=42.19` (was `14.29`).
  - `q4mix-s2-fwhtq3` (`5.3 GiB`): `T5=0.6719`, `T64=4.3513`, `wiki=0.9039`, `med=0.2348`, `p95=4.0036`, `max=22.4422`, `top1=69.73%`, `top5=94.43%`, `PPL=3754.2` — **NO bug** (verified on CPU): `FWHT` improved SNR over unrotated `Q3` (`+0.39` to `+1.15 dB`), but 3-bit `gate`/`up` (`84` tensors) has `1.87×–2.05×` RMSE (`13.40–13.46 dB` vs `18.86–19.63 dB` for `Q4`, −6.2 dB).
- **18-case real-schema Athena shadow eval** (exact `triageJSONSchema` + all 8 `scopedAthenaTools()`):
  - `llama-server` (`UD-Q4_K_XL`): `10/10` json, `10/10` schema, `7/10` role, `10/10` spend, `7/8` amt, `6/6` tools, `6/6` args, `2/2` rt, `0` leaks, `20.24 med / 20.62 max t/s`.
  - **`iris-serve` (`q4mix-s2` + DFlash sampled + `json_schema`)**: **`10/10` json, `10/10` schema, `10/10` role, `10/10` spend, `8/8` amt, `6/6` tools, `6/6` args, `2/2` rt, `0` leaks, `28.57 med / 35.75 max t/s` (`1.41×–1.73×`)**.
- **Science Pods #27–#29 (`iris-lab`, 0 pending; `iris-llm`, 0 pending):**
  - Pod #27 (`option-b-fwht-q3-iris-v2`): **APPROVED** → merged as Wave 17-A (`c3517eb`).
  - Pod #28 (`option-b-lds-vq-and-entropy`): **REJECTED** (`t_0a763d51`).
  - Pod #29 (`option-c-self-spec-and-push-desc`): **REJECTED** (`t_625c5cfc`).

## Waves 13 & 14 Consolidated (`main` @ `21100c4`, 2026-12-27)
- **Prefill 4k (clean 3-run, `+ IRIS_PLE_WMMA=1`):** **`917.87 t/s`** vs `875.89 t/s` (**`1.048x`**, +19.6 t/s over `898.24 t/s`!).
  - Env: `IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1 IRIS_Q4_PREFILL_TILED=1 IRIS_USE_Q4_WMMA_BK64=1 IRIS_MAX_T=4608 IRIS_FUSE_GATE_UP_GELU=1 IRIS_PLE_WMMA=1`.
- **Decode P128 (base, clean 2-run A/B of `IRIS_SPARSE_UP_GATE=1`):**
  - Exact (`gelu==0`, bitdiff=0): `21.92 t/s` (`1.015x`).
  - `IRIS_SPARSE_UP_EPS=0.05` (25.4% `w.up` skip, `KL=0.0026`): **`22.32 t/s`** (**`1.034x`**).
  - **`IRIS_SPARSE_UP_EPS=0.10` (45.7% `w.up` skip, `KL=0.0294`):** **`22.96 t/s`** vs `21.59 t/s` (**`1.063x`**; `story` `23.00`, `json_list` `22.98`, `new_code` `22.96`).
- **Decode P128 (CLI DFlash, `nmax=7`, `IRIS_FAST=1 IRIS_FAST_PHASE_GATE=1`):** **`52.89 t/s`** vs `46.00 t/s` (**`1.150x`**): `notes_to_json` `65.81`, `new_code` `54.12`, `edit_code` `52.89`, `json_list` `33.86`, `story` `26.10`.
- **Serving (`iris-serve`):**
  - **`IRIS_SERVE_MICROBATCH=1` (Wave 13-A, `8757c2a`):** `21.95 (B=1) -> 30.23 (B=2, 1.38x) -> 53.00 t/s (B=4, 2.42x)` aggregate (`SERVE_MICROBATCH_GATE PASS`).
  - **`IRIS_SERVE_PREFIX_SLOTS=N` (Wave 13-C, `ce85e76`):** multi-slot LRU prefix-KV pool (`serve_prefix_slots_gate.sh PASS`).
  - **`IRIS_DFLASH_SAMPLED=1` (Wave 14-A, `3bbe038`):** lossless Leviathan/Chen rejection sampling for `temp=0.6` (`24.29 -> 34.82 t/s`, **`1.43x` median**, up to `1.52x`, `chi2=7.51<19.86`, `SERVE_DFLASH_SAMPLED_GATE PASS`).
- **Quantization option (`IRIS_PLE_PROJ_Q4=1`, Wave 13-B `9748605`):** `--quant-ple-proj` cuts `top.ple_model_proj` `110.1 MB F32 -> 14.6 MB Q4` (`-95.5 MB`, eliminates `191.1 ms` `matmul_f32_tiled` + `177.4 ms` decode-tbatch; `meanKL=0.289`, `top1=73.3%`, default model untouched).
- **Boards:** `iris-lab` **120/120 `done`** (all 24 Science Pods complete), `iris-llm` **72/72 `done`**.

## Wave 11 & Wave 12 Consolidated (`main` @ `ed6aa96`, 2026-12-26)
- **Prefill 4k (clean 3-run A/B):**
  - `IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1 IRIS_Q4_PREFILL_TILED=1 IRIS_USE_Q4_WMMA_BK64=1 IRIS_MAX_T=4608`: `890.45 t/s` (`1.017x`)
  - **`+ IRIS_FUSE_GATE_UP_GELU=1` (Wave 12-B, `2c6e87d`):** **`898.24 t/s`** vs `875.89 t/s` (**`1.026x`**, **+7.79 t/s**; bit-exact `maxdiff=0`, opt-in default OFF).
- **Decode P128 (base, `IRIS_GREEDY_GPU_ARGMAX=1 IRIS_READBACK_CACHED=1`):** **`22.28 t/s`** vs `21.59 t/s` (**`1.032x`**).
  - Note: `IRIS_READBACK_CACHED=1` (`cff1773`) speeds up 1 MiB mapped readbacks **34.6x** (5.40 -> 0.16 ms), great for base/sampled decode, but keep OFF during DFlash `fast_cycle` (48.58 vs 52.78 t/s because it moves small `b_argmax`/`b_ids` off `DEVICE_LOCAL`).
- **Decode P128 (CLI DFlash, `nmax=7`, `IRIS_FAST=1 IRIS_FAST_PHASE_GATE=1`):** **`52.78 t/s`** vs `46.00 t/s` (**`1.147x`**).
- **HTTP Serving (`iris-serve`, `IRIS_SERVE_DFLASH=1`, Wave 12-A `08362d1`, `SERVE_DFLASH_GATE PASS`):**
  - Cold: `23.81 -> 49.86 t/s` (**`2.09x`**) | Warm prefix-KV: `23.66 -> 52.85 t/s` (**`2.23x`**) | Divergent: `23.84 -> 43.63 t/s` (**`1.83x`**) | Exact repeat: `23.67 -> 39.56 t/s` (**`1.67x`**) | Median: **`1.96x` (`46.74 t/s`)**.
  - SSE stream bit-exact (`1.495s -> 0.660s`, **`2.27x`**). `prefix_kv_gate.sh`, `serve_smoke_gate.sh`, `d3_text_spec_gate.sh` all **PASS**.

## Phase 6 & Wave 10 Update (2026-12-26, `main` @ `fa6b1ee`)
- **Prefill 4k (`IRIS_FAST=1 IRIS_FA2_ONLINE_V4=1 IRIS_Q4_PREFILL_TILED=1 IRIS_USE_Q4_WMMA_BK64=1 IRIS_MAX_T=4608`):** **897.35 t/s** (3-run clean window) vs `875.89 t/s` (`llama.cpp` `UD-Q4_K_XL`, **1.025x**).
- **Decode P128 (DFlash, `IRIS_FAST=1 IRIS_FAST_PHASE_GATE=1 IRIS_Q4_PREFILL_TILED=1 IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_DFLASH_FAST_CYCLE=1 IRIS_DFLASH_SPEC_NMAX=7`):** **52.78 t/s** median vs `46.00 t/s` (**1.147x**): `notes_to_json` 65.81, `new_code` 54.01, `edit_code` 52.78, `json_list` 33.91, `story` 26.10.
- **Decode P128 (base):** **22.20 t/s** vs `21.59 t/s` (**1.028x**).
- **Phase 6 HTTP Server (`build/iris-serve`, `127.0.0.1:18081`) + Prefix-KV Reuse:**
  - `prefix_kv_gate.sh`: **PASS** (bitdiff 0 exact/partial/complete/sliding-window/draft-invalidation).
  - `serve_smoke_gate.sh`: **PASS** (`/health`, `/v1/models`, `/v1/chat/completions`, warm prefix-KV `192/213` tokens **456.7 ms -> 136.0 ms**, **3.36x** prefill speedup, 400/413 safety probes, clean shutdown).
  - `fa2_online_v4_gate.sh`: **PASS** (`bitdiff=0` vs V3; FA2 kernel 657.5 ms -> 605.7 ms).
  - `iris_fast_preset_gate.sh`: **PASS** (`bitdiff=0`).

## Milestone: llama.cpp Parity Surpassed (Waves 6–10A, 2026-12-26)
- Branch `feat/iris-wave9-master` (`6f78c9d`) beats `llama.cpp` (`UD-Q4_K_XL`) on all three clean-window benchmarks:
  - **Prefill 4k:** **890.25 t/s** (890.09 t/s 3-run w/ `IRIS_FAST=1`) vs `875.89 t/s` (**1.016x**)
  - **Decode P128 (base):** **22.20 t/s** vs `21.59 t/s` (**1.028x**)
  - **Decode P128 (DFlash, `nmax=7`):** **52.03 t/s** median vs `46.00 t/s` (**1.131x**) (`notes_to_json` 64.65, `new_code` 53.33, `edit_code` 52.03, `json_list` 33.73, `story` 25.99)
- Winning env profiles:
  - Prefill: `IRIS_FAST=1 IRIS_Q4_PREFILL_TILED=1 IRIS_USE_Q4_WMMA_BK64=1 IRIS_MAX_T=4608`
  - DFlash: `IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_DFLASH_FAST_CYCLE=1 IRIS_Q4_PREFILL_TILED=1 IRIS_FUSE_NORM_ADD=1 IRIS_DFLASH_SPEC_NMAX=7`
- Note: `IRIS_DFLASH_ADAPTIVE_WIDTH=1` (`ADAPT_MIN=2`) stays opt-in/OFF (51.00 t/s median vs 52.03 t/s fixed `nmax=7`). Using full `IRIS_FAST=1` during DFlash gave 43.54 t/s median (`new_code` 43.54 vs 53.33).
- Additive `IRIS_FAST=1` preset (`6f78c9d`): respects explicit per-flag env (incl. `=0`) and `IRIS_NO_FAST=1`; leaves `IRIS_Q4_PREFILL_TILED`, `BK32`/`BK64`, `IRIS_MAX_T`, `SPEC_NMAX`, and `FAST_CYCLE` untouched.
- Durable gates ALL PASS on `6f78c9d`: `iris_fast_preset_gate.sh` (bitdiff 0), `d3_gate_oob.sh`, `d3_gate_tiled_fallback.sh` (logit/KV bitdiff 0), `d3_text_spec_gate.sh`, and `d3_gate_all.sh` (`pregate`, `equiv5` 100%, `force` bitdiff 0, `pmin_det` determinism3 kv_files=58).

## Prefill combo (t_a35a1bf7, 2026-12-25): IRIS_Q4_PREFILL_TILED + IRIS_FA2_ONLINE
- [x] Combines both prefill winners on feat/iris-prefill-combo-v1: IRIS_Q4_PREFILL_TILED=1
  (4533365, all-role Q4 tiled layout, bit-exact) + IRIS_FA2_ONLINE=1 (single-pass online
  softmax FA2, fa2_online_common.glsl + fa2_d256/d512_online.comp; default OFF path untouched).
- [x] Online kernel fp32 invariants verified: running max m_i, alpha=exp(m_old-m_new), l_i and
  persistent coopmat<float> O_i all fp32 across K-tiles; causal + sliding_window=512 mask before
  max/exp; final norm in fp32; only P (exp(s-m_new) in [0,1]) cast fp16 for coopMatMulAdd.
  Empirical decomposition (fp64 replay of layer-0 attention): exact-fp64 online == exact-fp64
  two-pass (1e-14); per-layer gap = fp16 P quantization at running max vs global max
  (mean 5.2e-6 / max 1.6e-3), irreducible for single-pass fp16-P. Single-K-tile rows (T<=16)
  bit-exact; blocks after the row-max block already use final max and match bit-for-bit.
- [x] Validation (T=5/65/512 vs default two-pass): T=5 maxdiff 0.0 top1 5/5; T=65 mean KL
  0.0101 top1 65/65; T=512 mean KL 0.0289 top1 503/512. Default-OFF logits bit-identical to
  prototype baseline (T=5/65/512); IRIS_Q4_PREFILL_TILED=1 bit-identical to default; both flags
  together bit-identical to online-only. SPIR-V val clean.


## Batch Q4-prefill-tiled (t_0017caa8, 2026-12-25): all-role Q4 tiled layout for prefill
- [x] `IRIS_Q4_PREFILL_TILED=1` opt-in (src/model.cpp load): tiles every eligible Q4 projection
  (rows%64==0 && coopmat, so q/k/v 512..2560, o, gate 10240, up, per-layer, lm_head — 339/339
  tensors vs 84/339 down+o baseline; zero extra bytes, canonical CRC unchanged e5c2e053).
  Dispatch unchanged per-T: T=1 tiled scalar, ≤16 wmma16(/pf), ≤64 wmma64, >64 BM128 — bit-exact.
- [x] Bit-exact gates (scripts/prefill_tiled_gate.sh + scripts/prefill_tiled_compare.py,
  RADV concurrent-load window, no systemd pause): pregate T=2/5/8/17/33/64/65/128 batch
  (decode-exact verify incl. DFlash verify shapes) AND seq (T=1 scalar decode per position)
  logits+KV bitwise identical cross-arm (0 bitdiff); 512-token single-forward prefill KV
  bitwise identical (15,339,520 bits) + identical 24-token generation.
- [x] Counters N=512: baseline rowmajor_bm128=254/tiled_bm128=84 → tiled arm rowmajor_*=0,
  tiled_bm128=338 (100% coalesced); decode scalar 7798 calls all tiled, gen 12.0 tok/s both arms
  (no decode regression), matmul_q4 scalar 806.7 vs 811.9 ms (noise).
- [x] Kernel timing (IRIS_PROFILE, N=512): matmul_q4_wmma avg 1.8164 → 1.7671 ms (-2.7%/call),
  total 626.7 → 607.9 ms (n=345). Larger-T chunked timing (1024) pending.

## Status
- Phase 0 (G0) baseline complete and recorded in `baselines/BASELINE.md`, `baselines/COMMANDS.md`,
  `baselines/bench/*.json`, `baselines/quality/*.log`.
- Naming: our engine is **Iris-inference** (binary `build/iris-run`); llama.cpp is the baseline.
- IRIS v1 format + own quantizer working: `models/iris/nemotron-q8.iris` (665 text tensors; 344 Q8_0
  blocks byte-identical to the Q8_0 GGUF, 321 F32 tensors exact; 7.39 GiB).
- Iris-inference v0.1 runs end-to-end on RADV Vulkan (`build/iris-run`): text/chat generation, chunked
  prefill, sampling, timing, intermediate dumps (`--dump-layer`). Clean-window benchmark (prod-llm +
  prod-embed paused, 3 runs × 512 tok):
  - startup 5.85 s; prefill 30.7–31.8 t/s (57–136 tok prompts), 22.8 t/s (4096-tok prompt reading);
  - generation 11.81–12.02 t/s (4.99 GB streamed/token -> ~60 GB/s effective; DRAM peak 89.6 GB/s);
  - baseline llama.cpp (UD-Q4_K_XL): startup 1.92 s, prefill ~870 t/s, gen 21.4 t/s (46–52 w/ DFlash).
- Same-weights llama.cpp Q8_0 baseline (clean window): startup 3.74 s, prompt reading 1044.8 t/s,
  decode 15.78–15.82 t/s no-draft (26.1–42.6 with DFlash draft n=4).
- Performance plan written (`docs/PERF_PLAN.md`): target >=1.5x over llama UD-Q4_K_XL no-draft
  (decode >=32.1 t/s, prefill >=1317 t/s) with our own ~4-bit IRIS format; Q8 kernels compared to
  llama Q8 (prefill >=1567 t/s; decode DRAM-capped ~17.9 t/s absolute).
- G2 logit agreement vs llama.cpp CPU Q8_0 ref: mean KL 0.00572 (T=5 tokens); the <0.001 gate target is deferred to later parity work, per-batch regression protocol in docs/PERF_PLAN.md §5.
  T=1 and T=5 intermediates match ~1e-7 through norms/QKV/RoPE (incl. partial-rotary layer 5);
  remaining divergence traced to attention f32 dot-product summation order vs llama.cpp AVX-512.
- GLM-5.3 Flash critic code review completed; dispositions in `docs/CODE_REVIEW.md` (10 findings
  fixed incl. P0 `b_tmp2` overflow, false positives rejected with evidence).

## Completed
- [x] Repo scaffold (`PROMPT.md`, `README.md`, `PROGRESS.md`).
- [x] Step 0 environment/source verification (`docs/ENVIRONMENT.md`, `docs/PRIOR_ART.md` pending write-up).
- [x] Source weights + ref GGUFs downloaded (main BF16 safetensors, frozen-shared-kv, DFlash NVFP4,
      DFlash BF16 GGUF, Q8_0 GGUF); wikitext-2 test extracted to `baselines/data/`.
- [x] Baseline llama.cpp built (Vulkan, commit `e251ff1`); `baselines/COMMANDS.md` frozen.
- [x] Baseline benchmarks (no draft / DFlash draft; sweep n=1..7 -> n=4 best; startup; RSS; follow-up
      long-chat cache reuse) and expanded matrix (context 2k..32k, prompt lengths 512..16383,
      thinking off / budgets 0/256/1024/unlimited, reasoning_effort probe).
- [x] Quality target: Q8_0 PPL 118.29; UD-Q4_K_XL vs Q8_0 logits: PPL(Q) 118.85 / PPL(base) 101.04,
      mean KLD 0.024920, same-top 94.384% (`baselines/quality/`).
- [x] `docs/WEIGHTS.md` Gemma4 text + DFlash conversion spec (from transformers + llama.cpp sources).
- [x] `iris-quantize` streaming safetensors -> IRIS 8-bit; full tensor parity vs Q8_0 GGUF verified.
- [x] `iris-run` Vulkan compute engine: device guard (RADV PHOENIX), shaders (SPIR-V validated by
      `spirv-val`), forward pass (embed/PLE, 42 layers, KV sharing, RoPE, attention, MLP, logits+softcap).
- [x] Own C++ tokenizer (`iris-tokenize`, BPE+byte_fallback) + chat template; parity verified
      (482/482 tokenizer cases vs reference; template identical to llama-server `/apply-template`+`/tokenize`).
- [x] G2 work: ref_logits/ref_dump tools (libllama) built; intermediate tensor dump comparison.
- [x] Engine bring-up fixes: budget-aware allocation (`VK_EXT_memory_budget`, spill-safe), per-layer
      prefill flushes (amdgpu gfx timeout), `matmul_q8t` 8-token tiled Q8 GEMM (bit-identical, 1.9× prefill).
- [x] Multi-token validation: found & fixed RADV fp64 `sqrt` inaccuracy in rmsnorm; verified layer-0 and
      layer-5 sub-tensors and partial-RoPE against llama.cpp CPU dumps.
- [x] Critic review (GLM-5.3 Flash) + dispositions (`docs/CODE_REVIEW.md`); `<PROD_EMBED_SERVICE>` found
      competing during benchmarks and added to clean-window pause/restore in all bench scripts.

- [x] Batch 0: IRIS_PROFILE timestamp profiling + iris-bench microbench (DRAM 80.3 GB/s, dot4 6.1-6.6 T MAC/s, fp32 5.73 TF/s, coopmat int8/f16 16x16x16 configs exposed); offline 4-bit quality sweep (Q6_K KLD 0.037 at 6.5 bits vs UD-Q4_K_XL 0.0249 at 5.89 bits -> dynamic/imatrix allocation needed). Details in `docs/PERF_PROFILE.md`; plan targets revised after measured ceiling.

- [x] Batch 0B-2 imatrix/dynamic sweep: imatrix cuts Q4_K_M KLD 0.375->0.152; best <=4.9 bits is 0.107 vs UD 0.0249 @5.90 bits -> ~4.1-4.2 bit/quality gate not reachable with standard block quant -> user decision needed (DFlash draft vs quant research vs revised target).
- [~] Batch 1 (tiled GEMMs): matmul_q8_tiled (OpSDot dot4, BM128 x BN32, bank-conflict-free shared) + matmul_f32_tiled (proj 84->7 ms). Prefill 31->172 t/s (61 tok), 193 t/s (136), 66.3 t/s (4096 prompt, attention-limited); KL 0.00572->0.00379; deterministic. Still ~1.35 T MAC/s (~20% of dot4/coopmat peak) -> tuning/coopmat next; attention fusion (Batch 2) critical for long context.

- [~] Batch 2 start: strict causal/sliding-window bounds in attn_scores/softmax/attn_value (bit-identical KL 0.00379278); 4096 prompt reading 66.3->70.8 t/s; scalar attention still ~35 s at 4096 -> WMMA FA2 (wave32, M=16 GQA packing, split-D, K/V LDS alias, two-pass softmax) next. Plan Revision 5 locks split-plane Q4 activations, FA2 layout/padding, decode split-KV (7 full layers only), Q8 WMMA 2x2 C-tile.

- [x] Batch 2a: FA2 WMMA F16 prefill attention (wave32 required-subgroup, GQA-packed M=16, split-D, K/V LDS alias, padded stride 264/520, two-pass softmax) implemented; IRIS_REF_ATTN=1 parity switch keeps old path (KL 0.00379278 exact); FA2 fast-tier T=5 KL 0.00543 top1 5/5; 4096 prompt reading 70.8 -> 265.9 t/s (15.4 s); 136-tok prefill 193.6 -> 217.5 t/s; profile 562 tok: fa2 6% of time, matmul_q8_tiled 74%.

- [x] Batch 2b: T=4096 profile (14.0s -> after quant 13.48s); quantize_q8 rewritten wave32 zero-LDS (subgroupClusteredMax 8, fp64 div once/block, f32 mul bit-exact) + hoisted q/k/v & gate/up quantization: 1217 -> 240 ms at 4096 (5.1x); parity/FA2 gates bit-identical; 4096 prompt 276.5 t/s; remaining: matmul_q8_tiled 65%, fa2 25%, rmsnorm/gelu/f32 ~8%. Q8 WMMA architecture locked (BM128xBN64, 8 waves 4x2, 2x2 C-tile, split-plane double-buffer LDS, zero-LDS scale flush with lane-map self-test, MAX_T 256/512 + strip swizzle).

- [x] Batch 2c-1 (critic AGREE): MAX_T=512; b_scores rows=(ref_attn?MAX_T:1); m-tile grid.y for matmul_f32_tiled & matmul_q8_tiled (tin guards removed). Tests T=5 gates exact, determinism, 199/511-token partial/full M-tile gates, short prompts 193/236 t/s, 562 tok 341 t/s, 4096 tok 316.8 t/s (12.93s). Next: lane-map probe/self-test + Q8 block32 WMMA GEMM (Batch 2c-2).

- [x] Batch 2c-2 prerequisites: int8 WMMA lane map = col=lane%16, row=2k+(lane/16) (probe, formula B); coopMatLoad int8 shared pointer must be uvec4 chunks (16 int8=one K16; uint pointer fails) -> LDS data planes as uvec4 chunks with stride/index in uvec4 units. Rules: iris-critic now reasoningEffort high + user memory rule (~/.commandcode/AGENTS.md) no code before critic AGREE. Next: implement Q8 WMMA GEMM kernel + startup self-test/fallback.

## Tried and Failed
- `systemctl mask <PROD_LLM_SERVICE>` (regular unit file, not symlink) fails; `systemctl mask --runtime`
  + daemon-reload does not block starts on this systemd. Workaround: stop the four timer units that
  `Requires=<PROD_LLM_SERVICE>` during benchmark windows, and stop `<PROD_EMBED_SERVICE>` (GPU-loaded
  bge-m3 llama-server on :8082), then restore (`scripts/run_baseline.sh`, `scripts/run_baseline_clean.sh`,
  `scripts/run_iris_bench.sh`, `scripts/with_idle.sh`, `scripts/run_matrix*.sh`).
- First engine run (exact f32 dequant × f32 activations) differs from llama.cpp Q8_0 logits by mean
  KL ~0.012 (Vulkan ref) / ~0.0095 (CPU ref). Root cause identified: llama.cpp quantizes activations
  (Q8_0 on CPU; Q8_1/MMQ or f16 on Vulkan) and llama.cpp's own CPU vs Vulkan backends differ by ~0.005 KL.
- FP32 GPU division ~2.5 ULP and inaccurate fp64 sqrt on RADV gfx1103 caused quantization/scale tie
  flips; fixed with fp64 rounded div/mul in quantize and f32 sqrt + fp64 reciprocal in rmsnorm.
- Matrix part 1 aborted at prompt length 16384 (filled entire context, HTTP 400); fixed to target
  16384-8 and rerun in part 2.
- Original iris benchmark attempt hit `VK_ERROR_DEVICE_LOST`: device-local heap overcommit (weights 8.47
  GiB vs 8.70 GiB budget) and >80-token full-attention `b_tmp2` overflow; fixed both.

## Next
- G2 gate: replicate llama.cpp CPU attention dot-product accumulation order (AVX-512
  `ggml_vec_dot_f16_f32`) / softmax path to push KL from 0.0057 below 0.001; run walrus/wikitext
  logits gate once matched.
- Phase 4 speed: faster prefill GEMMs (integer dot / dp4a, better occupancy, cache-friendlier Q8 layout),
  attention kernel for long context; 4-bit/4.5-bit IRIS format for decode bandwidth.
- Validate tokenizer parity on larger corpus; add chat-template mismatch test.
- Then Phase 5 DFlash drafting, Phase 6 OpenAI-style server on 127.0.0.1:18081, prefix KV reuse.

## Automated Rev14 update (D-series + Phase Q)

### Current performance/quality snapshot
- Q4 no-draft decode 22.3 t/s (llama UD-Q4 21.4), prefill4089 487 t/s (llama 878), Q8 decode13.2 (llama15.8),
  Q8 prefill437 (llama1045); Q4 fast quality T5 KL1.399 / topk0.5815 vs UD0.0150 (100chunk KLD0.0249@5.90bpw).
- D0 tbatch kernels (Q4/Q8) implemented, selftests PASS, opt-in only (Q4 grouped R4 79.5ms T5, drift KL0.0246).
- D0b BM16 WMMA (`matmul_q4_wmma16.comp`) bit-exact selftests/gates, T5 matmul 92ms vs BM128 210ms (2.3x),
  default enabled T2..16; D0c variants BN128 (102ms, rejected) / register prefetch (84ms T5, T2/T16 regress,
  opt-in only).
- D1a GGUF->IRIS drafter converter bit-exact 58 tensors (383MB dflash-q8.iris); target taps [6,12,18,24,36]
  validated vs llama dumps (cos>=0.9989); D1b2 DraftModel loader + encoder/inject oracle inp_g 5.2e-6,
  K/V <=1ULP, determinism3 PASS; drift Q4/q4bal recorded.
- D2 draft noise-block forward implemented behind IRIS_DFLASH=1: shared embed*50.596, 5 layers Q8 tbatch,
  draft_attn_d128 (mask ctx<1024 + noncausal block), SiLU quant, shared raw lm_head; selftests PASS,
  no-write KV SHA256 PASS, 3-run determinism, oracle pos5 maxΔ0.2269 / pos70 0.2454, argmax8/8, top10>=9/10.
- Phase Q offline frontier complete (`logs/phaseq/REPORT.md`): fixed frontier table, WHT prototypes (0.842x G128,
  0.517x rot+G32), GPTQ prototype (-38% held out, needs full-rank); roadmap P0 outlier-channel8bit -> G64/G32
  -> optional FWHT -> GPTQ; IQ4 low ROI.

- Rev14.16: Q4 tiled weight layout landed (host stream-repack 64-row tiles, tiled indexing in scalar/BM128/wmma16/pf/embed_q4, symmetric layout guards, startup tiled selftests PASS, forced-fallback rewrite, per-run dispatch counters, single-window with_idle wrapper). pregate bit-exact0; 3-arm tiled/fallback/rowmajor equivalence PASS; D3A_GATES_ALL PASS; OOB T129/MAX_T512 PASS. Chat gen24 spec 28.0 t/s vs 18.4 baseline; story 17.1 vs 20.2 (verify 1309.5ms/19cyc vs 1511ms pre-tiling). Pending: paired base-vs-pf T2/5/8 + T9/12/16 tier microbench and clean-window perf gate before freezing auto-pf default; text-mode spec; further verify optimization.

- Rev14.17: paired 8-pair microbench: pf wins all non-gate shapes T2/5/8 (policy auto retained); pre-registered T9-16 tier gate FAILED on small-OUT matrices and BM128 fallback slower -> by no-waiver rule tiled Q4 default disabled, now opt-in IRIS_USE_Q4_TILED=1 (row-major default). Verified default/tiled/forced-fallback token identity and CRC equality. Next: remove branch/T9-16 overhead to re-pass tier gate and promote default; text-mode spec.

- Rev14.18: text/chat-mode greedy DFlash speculative decoding implemented (requires temp0/repeat-penalty1); durable d3_text_spec_gate.sh PASS (exact OUTPUT equality on two prompts; 39.5 vs23.8 t/s tau5.0 on story prompt). Default rowmajor; tiled opt-in still.

- Rev14.19: hybrid per-tensor Q4 layout implemented opt-in (down/o tiled; others rowmajor; experts/draft/mtp excluded; generic rule env-off). 4-arm default/hybrid/fallback/row equivalence PASS + T1 paired e2e median .9877 PASS. Step B clean paired gate pending (thermal throttled sample invalid), hybrid stays opt-in.

- Rev14.19 update: hybrid mixed OOB PASS and hybrid text-spec gate PASS; added pre-registered paired Step B perf gate (scripts/d3_perf_paired.py/.sh, pinned chat64 sha256, alternating 8-pair checkpoints/confirmation). Full paired gate launched detached (logs/d3_perf_paired.log); hybrid remains opt-in until status PASS.

- Rev14.19 Step B final: PASS_NOT_REPRODUCED (base chat64 median .980 fail; confirmation chat64 1.241 pass; p128 base 1.034/conf 1.009 pass; identity exact). Promoted hybrid Q4 layout to default; NO_Q4_TILED/NO_WMMA disable; USE_Q4_TILED no-op. Post-promotion full validation launched detached (logs/gate_*_hybrid_default.log); commit pending PASS.

- Rev14.19 hybrid default validation PASS: 4-arm equivalence PASS, D3A_GATES_ALL PASS, OOB PASS, TEXT_SPEC_GATE PASS. Committed promotion. Rev14.20 offline Phase Q first run: PORT_Q4 bit-exact all8 PASS; WHT repro rel0 PASS; host screening 26s shows formulation (a) residual-to-base best (K1% wmse9.00e-3 +0.11bpw, out_rel .0727; K2% 8.42e-3 +0.20bpw); d worse, c upper bound.

- Rev14.20 offline eval progress: Q4 port bitgate PASS, WHT repro rel0 PASS, minmax fixed; host screening baseline ratios recorded; 42-layer sweep 588 entries (K1% mean wmse ratio .565, K2% .532; inp_gate .252, proj .014 effK12.5%, ffn_up/gate .878); xq activation gate bit-exact PASS. Remaining: GGUF temp builder + truth-referenced KL proxy triple.

- Rev14.20 combined IRIS carrier proxy (a K1% all8): truth KL T5 1.362->1.216 (-0.146), long256 2.153->1.838 (-0.316), multi-domain top64 .5934->.5768 (+0.99 top1). Carrier inflation C=+0.108 on long probe exceeds bound -> diagnostic only; next F32 carrier-free GGUF truth/orig/noise-floor decisive protocol.

- Rev14.20 carrier-free GGUF F32/Q8 protocol (a K1% all8): T5 truth KL .0306->.00466 (delta .0259), long256 .9855->.5777 (delta .4078), top1 70.3->78.5%; Q8 carrier control .9771->test .5843 (delta .393); carrier inflation negative/small; primary gate passes GGUF protocols. d comparison launched.

- Rev14.20 d comparison (GGUF F32/Q8 K1%): T5 d .00427/.00410 slightly better than a .00466/.00512; long256 d .6158/.6060 worse than a .5777/.5843. Formulation a selected (best long probe at same bytes). Combined GGUF top64 protocol a launched.

- Rev14.20 outlier offline COMPLETE: formulation a K1% GO. Combined GGUF top64 truth .01188->.00654 (f32), control_q8 .01154->.00651, top1 96.94->98.19%; T5 .0306->.00466; long .9855->.5777; noise floor 0 (N=3); ledger 8-target 2.19MB (+.108bpw), full42 55.6MB (+.095bpw). REPORT.md §7 + outlier_results.json written. Next: engine side-plane format implementation (needs critic review).

- Rev14.20 full-scope offline KL (294 tensors, 7 roles x42, a K1%, Q8-carrier GGUF): T5 truth 1.233->0.2076 (delta1.025), long256 1.883->0.934 (delta0.949), top1 53.5->62.5%. Full-scope top64 launched. Engine plan v2 approved by critic (AGREE); Rev14.21 prereg thresholds after top64.

- Rev14.20 full-scope top64: control .5189/top1 75.52 -> test .1732/top1 88.81 (delta .3457, +13.29 top1). Rev14.21 engine side-plane prereg written (scope 294 tensors, thresholds long>=.2371/top64>=.0864/T5>=.2563, top1 non-decrease, format U16=4 + out8/outidx, gather+quant+scalar q8+add, validation/fallback/gates).

- Rev14.21 engine side-plane implemented: U16 dtype + out8/outidx entries, loader validation, gather_cols + fused q4_side_apply (selftests PASS), fallback, IRIS_NO_Q4_SIDE; quantizer built nemotron-q4-out1.iris (294 side tensors, 55.59MB, base sha unchanged). Side pregate T2/5/8 bit-exact PASS; engine KL gate PASS (T5 .865, long .745, top64 .290, top1 non-decrease); base pregate/OOB PASS. Perf overhead >2% target (fused 3.6ms/token; side bytes floor 2.27%); side model opt-in, next multi-tensor batching; full D3A pending.

- Rev14.21 paired side perf: chat64 median ratio 1.1098 (+10.98% overhead; base2.91s vs side3.25s); q4_side_apply 3.6ms/token/294 dispatches; next fuse side into scalar Q4 decode kernel (T1) to remove gen overhead; prefill residual ~1.5%. Side model opt-in; base default unchanged; full D3A pending.

- Rev14.21 down_proj fix: gelu_mul_quant_q4 writes f32 b_mlp; KL gate PASS T5 .9492, long .6892, top64 .2976, top1 +0.2/+4.3/+7.65; side/base pregate PASS. Scalar fusion matmul_q4_side regressed (+22%, avg .297 vs .157ms) -> reverted; fused q4_side_apply remains; side opt-in; next multi-tensor batching.

- Final-build validation PASS after engine/down fixes: D3A_GATES_ALL PASS, D3_OOB_REGRESSION PASS, TEXT_SPEC_GATE PASS (logs/gate_*_final_side.log).

- Rev14.22 PREREG committed (docs-only, before any code): BM64/WG128 Q4 prefill kernel T17..64 all roles/layouts, full counter matrix 5 arms, IRIS_NO_Q4_BM64, counters_version=2, pregate producer T-extension + baseline sequencing, bit-exact stop-check before perf, paired gate floor-aware, safeguards/budget.

- Rev14.22 BM64 prefill kernel implemented: selftests PASS, old-vs-new bit-exact all T (q4/side/q8), base pregate/OOB PASS; paired chat64 prefill median 1.080x (BM128 .270/.270/.240/.250 vs BM64 .250/.250/.230/.220). P128 neutral/full D3A/durable gate script pending.

- Rev14.22 BM64 final validation PASS: D3A_GATES_ALL PASS, OOB PASS, TEXT_SPEC_GATE PASS. Durable scripts/d3_perf_bm64.py/.sh added; 8-pair chat64+P128 paired gate running detached (pair0 ratio 1.333). 4-pair chat64 prefill median 1.080x recorded.

- Rev14.22 BM64 gate P128 counter matrix fixed (critic AGREE), resumed same window reusing 8 chat64 pairs (median 1.156); P128 pair0 PASS 1.075 neutral, rest running. Glyph free-agent report: BM64 latency-bound; next candidate software-pipelined K-loop; side per-tensor K allocation needs offline KL re-pin.

- Rev14.22 BM64 durable gate FINAL PASS: chat64 median 1.1561, P128 median 1.0746, token identity/counters exact; archived results/state win20261224-111234. Rev14.23 prereg approved (critic v12): BM64 K-loop software pipeline, direct old-vs-new snapshot AB gate, fresh durable gate with both P128>=1.00.

- Rev14.23 batch1 committed: snapshot binary+shaders rev1422, comparator/parser tools, with_idle WAS audit, declared P128 floor 1.00 edit; pre-rewrite bit-exact PASS logged; old shaderstats VGPR160/spill0/LDS19456/subgroups6.

- Rev14.23 BM64 K-loop REG-prefetch candidate implemented + validation PASS/bit-exact/stats VGPR160 code12220, but AB chat64 median 0.979 (<1.00) => NO-PROMOTE; gate stopped gracefully, shader reverted/restored to Rev14.22 snapshot sha, AB tooling retained and docs updated.

- Rev14.24 offline per-tensor side-plane allocation ablation NO-PROMOTE: baseline all7 K1% remains best long256 (0.9342 vs cheaper 1.035-1.224); realloc_k128 improves T5 0.1636 vs 0.2076 but long worse; GO=[]; no engine/manifest change.

- Rev14.25 fresh full D3b benchmark latest code: base chat 20.00 t/s/P128 22.34 t/s match historical baseline/llama Q4 21.4; DFlash spec chat 19.20 (0.960 FAIL), P128 19.19 (0.859 FAIL; only notes_to_json PASS) -> low-tau/verify cost remains next perf target.

- Rev14.26 DFlash verify profile: story gen64 spec verify 5019ms/37cyc; q4_wmma16+_pf 64%, attention ~5%; hist accept0=19/37. nmax scout: nmax4 best median (P128 19.16, chat21.33); staged early verify next candidate.

- Rev14.27 DFlash staged early verify Phase A implemented (opt-in env) + exactness gate PASS all arms; calibration: staged always NO-PROMOTE (chat -22%, edit/notes -26/-29% slower high tau; story/json +22/+13% faster low tau); data for Phase B adaptive selector.

- Rev14.28 adaptive staged/batch selector prototype evaluated, auto exact arms PASS equality but chat64 entered staged 6/19 cycles; per critic trace/sim gate requirements unresolved -> reverted to HEAD, batch default retained, staged opt-in Rev14.27 remains.

- Rev14.29 PREREG committed: opt-in BM64xBN128 WG256 prefill prototype; default off, hard shaderstats fingerprint/occupancy abort, selftests opt-in, comparator distinct dumps, paired AB thresholds/neutral prompts, NORM/snapshot/revert protocol.

- Rev14.29 BM64xBN128 prototype: bit-exact/validation PASS, shaderstats LDS29696 VGPR128 spill0 sub8; AB medians chat1.093/P128 suite1.066 (active prompts 1.175/1.125/1.070 neutral1.0) but single-pair min_all 0.9545 <0.98 -> prereg NO-PROMOTE/reverted to baseline sha.

- Rev14.30 PREREG committed: fix gate/up side-plane wrong activation in fused add_rmsnorm_quant_q4 (write exact y binding6 to b_tmp2; gate/up apply_side uses b_tmp2; IRIS_NO_FUSE_ATTN_MLP debug; exactness/engine KL thresholds preserved; prior under-bug KL superseded).

- Rev14.30 gate/up side activation fix PASS: exactness fused-vs-unfused 768 KV/logits bitwise all T, side pregate PASS, base gates PASS; KL T5 .8342/long .9273/top64 .3879 PASS (improved long/top64); final side fused perf +12.0% vs base (earlier run +9.0%; pre-fix +10.98), fused 0.2% faster than NO_FUSE; side opt-in unchanged.

- Rev14.30 deviations/perf update: final named gate rerun PASS (768 KV/16 logits bitwise, tokens/markers, base canary); perf rerun 12 runs logged base2.880/fused3.225(+12.0%)/nofuse3.230(fused0.2% faster), earlier run +9.0%; overhead range9-12% vs old10.98; decode-logits/startup-selftest/frozen-shadow notes recorded.

- Rev14.30 provenance notes: post-edit named gate rerun JSON/summary PASS both; original gate logs gate_*_sidefix.log; perf script matches logged run order/format and recomputed medians/ratios exactly (live timings not replayable).

- Rev14.30 base bench parity check: chat20.17/P128 22.34 t/s match prior baseline (no regression from yn write); spec chat18.90/P128 19.60 still FAIL mix.

- Rev14.31 trace-only DFlash diagnostics: IRIS_DFLASH_SPEC_TRACE SEL_TRACE lines + direct checker PASS, staged gate PASS; baseline traces logging.

- Rev14.31 trace data TRACE_DATA PASS (8 logs, 16/39/61/76/34/31/3/22 cycles); tiled fallback rerun pregate PASS but TF_LOG FAIL due stale BM64 counters (pre-existing, deferred script refresh).

- Rev14.32 adaptive staged selector prereg DEFERRED (26 critic rounds, still wording CHANGES_REQUIRED; no code written, default batch unchanged); evidence/replay recorded in PERF_PLAN.

- Rev14.33 d3_gate_tiled_fallback counter gate fixed (dict counters_version=2, bm64/bm128 assertions): full gate PASS rc0, services restored; no source change.

- Rev14.33 post-fix health: d3_gate_all.sh PASS rc0 (FORCE/PMIN/DET3/D3A_GATES_ALL; services restored).

- Rev14.33 gate coverage: D3_OOB_REGRESSION PASS rc0 + TEXT_SPEC_GATE PASS rc0 under with_idle; services restored.

- Fresh head-to-head (clean idle): Iris prefill 488.46 vs llama 875.89 t/s (0.558x); P128 decode Iris 22.30 vs llama 21.59 t/s (1.033x); chat Iris 20.17 vs llama ~21.4; services restored.

## Current status (2026-12-25)
- HEAD 978d8cc; clean tree; services active; all durable gates green (D3A_GATES_ALL, tiled_fallback, OOB, TEXT_SPEC).
- Fresh clean-window measurement: Iris prefill 488.46 t/s vs llama.cpp 875.89 t/s (0.558x); P128 decode Iris 22.30 vs llama 21.59 t/s (1.033x); chat Iris 20.17 vs llama ~21.4.
- Prefill profile: matmul_q4_wmma (BM128) 55.4%, fa2_d512 22.5%, fa2_d256 7.3%, rmsnorm 4.2% at 4490 tokens.
- Next candidate Rev14.34: opt-in IRIS_USE_Q4_BM64_ALL prefill experiment (BM64 dispatch for tin>64); prereg v5 still CHANGES_REQUIRED (pass fixture contents not path; scope counter assertions to tiled fields; sha preflight); no code written.
- Deferred: adaptive staged selector auto (Rev14.32/34 prereg not approved); side-plane A0; BN128 re-prereg.

## Decode R4 — opt-in IRIS_BATCH_VERIFY_ATTN=1 (2026-12-30)
- Implemented strictly opt-in `IRIS_BATCH_VERIFY_ATTN=1` (default OFF) on `feat/decode-r4-batch-verify-attn`:
  - `decode_attn_tbatch_d256/d512.comp` (`decode_attn_tbatch_common.glsl`, WG=256 = 4 GQA heads x 2 token halves, BT=4 for D=256 / BT=2 for D=512, `unpackHalf2x16`, union KV loop) + `decode_attn_combine_tbatch.comp` (per-token `splits_t` recompute at stride `splits_max`). Every token keeps its EXACT legacy split-K bounds; verify block dispatches `decode_attn_tbatch + combine_tbatch` in 2 dispatches instead of `cur_T` serial `decode_attn + combine` pairs (`cur_T <= 8`).
  - `draft_attn_d128_v2.comp` (WG=128 = 4 GQA waves, 4 tokens in regs per lane, `uvec2` 64-bit loads + `unpackHalf2x16`, 16x KV reuse) for `T in [1,8], NH=32, NKV=8`.
  - `b_dec_o`/`b_dec_ml` expanded 64 -> `8*64` splits only when the flag is ON (default-OFF memory unchanged); `f16_unpack_hw_ok` now also runs under the flag; new startup selftests `decode_attn_tbatch` (T in {2,5,8}, split-boundary crossings pos0=30/62/1020, sliding edge 510..514, seq clamp, empty klen) and `draft_attn_d128_v2` (T in {1,2,3,5,8}, SWA edge pos0=1022..1026, ctx_min poison, pos0=0) assert `bitdiff=0` vs legacy; fail-closed fallback when pipelines/selftests unavailable.
- Verification (sandbox rule — no GPU binaries while `:8081` serves): full `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target iris-shaders iris-serve iris-run iris-bench iris-quantize iris-tokenize -j4` PASS, 0 warnings; 91/91 shaders `glslc + spirv-val` PASS. **GPU selftests + clean-window A/B pending until `athena-llm.service` is stopped** (plan: run `iris-run` selftests for `bitdiff=0`, then `:18081` 50-cycle DFlash A/B at `ctx=4096`, PASS if cycle latency -7.0 ms/cycle with bit-identical greedy tokens).

## Roofline Audit Validation & Follow-Up Fixes (2026-12-31)
- Validated why `logs/audits/decode_opt/gfx1103_decode_roofline_audit.md` projections missed on `gfx1103` (see §4 of that file): R2 `matmul_q8_tbatch_fast` regressed `+71.9 ms/cyc` vs WMMA16; `IRIS_FAST_PHASE_GATE=1` (`verify_small`) disabled all bit-exact fusions on verify `T<=16`; `b_spec_out` missed `prefer_cached=true`; `IRIS_DFLASH_ADAPTIVE_NMAX=1` was disabled on fast-cycle greedy and stuck at `cap=4` (`kPromote7=3.00`, cold-start `cap=2`).
- Changes (all behind opt-in `IRIS_*` env vars, default OFF):
  - New shaders: `matmul_q8_wmma16_pf.comp` (register-prefetched BM=16/BN=64 WMMA16, `T=1..16`, hw `unpackHalf2x16`), `rmsnorm_quant_q8.comp`, `add_scale_rmsnorm_quant_q8.comp` (`IRIS_Q8_VERIFY_FAST=1`).
  - `IRIS_VERIFY_FUSE=0|1` decouples `verify_small` from disabling bit-exact norm/quant/QKV fusions on verify `T<=16`; guarded `fuse_gu_now` against firing BM=128 prefill gate+up on verify `T=16`.
  - Sibling `sync=false` overlap in `mm_q8`, `draft_inject_features`, and `draft_block_forward_nolh`; `b_spec_out` marked `prefer_cached=true`.
  - `argmax_rows.comp` optional `margin_off` top1-top2 margin output (`argmax_rows top1+margin selftest PASS`); enabled `gpu_adaptive_greedy` in `serve.cpp`; tuned `NmaxEma` (`kInitialCap=4`, `kPromote4=1.10`, `kPromote7=2.05`, `kProbe7AfterStuck=8`).
- Verification: `cmake` Release build + `spirv-val` (0 warnings, 98 `.comp` / 104 `.spv`), `test_dflash_adaptive.cpp` (`2361 passed, 0 failed`), read-only diff review (no P0–P2 bugs), and clean-window `gfx1103` A/B on `:18081` (`nemotron-q4mix-s2.iris` + `dflash-q8.iris`, `max_tokens=200`, `--max-seq 4096`). All GPU startup selftests PASS (`bitdiff=0`): `wmma16_pf`, `rmsnorm_quant_q8`, `add_scale_rmsnorm_quant_q8`, `argmax_rows top1+margin`, `spec sample`, `q4 wmma16_pf_bn32`.
- Clean-window numbers (`t/s` | `cycle_ms`, `tau` identical across all 4 new arms: `code_s=3.32`, `code_g=2.93`, `prose_s=2.58`, `long3k_s=4.29`):
  - `prev_stack` (fixed R5 + `b_spec_out` cached, `Q8_VERIFY_FAST=0`, `VERIFY_FUSE=0`): `code_s 47.68` (`69.75ms`), `code_g 43.95` (`66.79ms`), `prose_s 37.29` (`69.51ms`), `long3k_s 45.54` (`77.67ms`).
  - `verify_fuse_only` (`IRIS_VERIFY_FUSE=1`): `code_s 48.60` (`68.44ms`), `code_g 44.85` (`65.46ms`), `prose_s 38.00` (`68.20ms`), `long3k_s 46.02` (`76.33ms`).
  - `q8_fast_only` (`IRIS_Q8_VERIFY_FAST=1`, `VERIFY_FUSE=0`): `code_s 49.55` (`67.12ms`), `code_g 45.85` (`64.04ms`), `prose_s 38.75` (`66.90ms`), `long3k_s 47.03` (`75.47ms`).
  - `full_stack` (`IRIS_Q8_VERIFY_FAST=1` + `IRIS_VERIFY_FUSE=1`): **`code_s 50.48` (`65.91ms`)**, **`code_g 46.92` (`62.57ms`)**, **`prose_s 39.74` (`65.23ms`)**, **`long3k_s 47.82` (`73.41ms`)** (`-3.84` to `-4.28 ms/cyc` vs `prev_stack`; `+5.62 t/s` on `code_s` and `+7.99 t/s` on `long3k_s` vs prior `final_run.log` `r1_r3_r4_r5_lc`).
- Production `athena-llm.service` + timers restarted cleanly (`active`).

## Top-3 Post-Audit Decode Optimizations (2027-01-01)
- Implemented all 3 post-audit top-ROI optimizations (opt-in behind `IRIS_*`, default OFF; reviewed & approved by two independent blind reviewers prior to coding):
  1. **`IRIS_BATCH_VERIFY_ATTN_V2=1`** (`src/shaders/decode_attn_tbatch_d512_v2.comp`, updated `decode_attn_combine_tbatch.comp` 32 B PC): `WG=512` (16 waves = 4 GQA heads × 4 token quarters, `nchunks=1` for `T <= 8`), `8 KB` cooperative `BK=4` KV LDS staging with workgroup-uniform `[wg_kv_lo, wg_kv_hi)` and guarded tail loads, `max_splits=16` keeping `b_dec_o <= 1.57 MB` (L2-resident), startup dual-split selftest (`bitdiff=0` at `msp=64` and `msp=16`, `err64 <= 2e-4`).
  2. **`IRIS_DRAFT_Q4=1`** (`src/quantize.cpp --repack-draft-q4`, `src/draft.hpp`/`src/draft.cpp`, `src/shaders/silu_mul_quant_q4.comp`, `Model::draft_gemm()`): repacked `models/iris/dflash-q4mlp.iris` (`383.11 MB → 278.66 MB` on disk, `-116.74 MB` GPU VRAM), strict Q4 validation + `in <= 10240` scalar Q4 guard + `silu_mul_quant_q4` startup `bitdiff=0` selftest.
  3. **`IRIS_GPU_SPEC_FAST_STATS=1` + `IRIS_DFLASH_GREEDY_CONF_MIN`** (`src/shaders/spec_row_stats_v2.comp` `8 KB` LDS + `src/shaders/spec_row_stats_v2_finalize.comp` `32 KB` LDS, dedicated `o_hist`/`o_bucket` in `SpecLayout`, `src/serve.cpp`, `src/dflash_adaptive.hpp`): 2-pass multi-WG 11-bit bucket top-K (`8 → 2` DRAM streams) with in-shader `overflow == 1` exact radix fallback, fixed stale comment in `dflash_adaptive.hpp:163-164`, and added greedy-only threshold override.
- Verification (clean-window `gfx1103` A/B on `:18081`, `--max-seq 8192`, `max_tokens=200` on all 4 prompts, `logs/audits/decode_opt/top3_run.log`):
  - **All GPU startup selftests PASS (`bitdiff=0`):** `decode_attn_tbatch_d512_v2` (8/8 cases `bitdiff=0 err64=0`), `silu_mul_quant_q4` (3/3 cases `qd=0 qm=0`), `spec sample v2` (41/41 rows incl. `overflow-bucket`).
  - `full_stack` (prod baseline, `dflash-q8.iris`): `code_s 50.50` (`65.88ms`, `τ=3.32`), `code_g 46.31` (`63.38ms`, `τ=2.93`), `prose_s 39.45` (`65.72ms`, `τ=2.58`), `long3k_s 42.33` (`76.07ms`, `τ=3.21`).
  - `attn_v2_only` (`+IRIS_BATCH_VERIFY_ATTN_V2=1`): `code_s 50.26` (`66.19ms`), `code_g 46.53` (`63.09ms`), `prose_s 39.38` (`65.83ms`), `long3k_s 41.90` (`74.46ms`, `verify -1.47ms/cyc`, `τ=3.11`).
  - `fast_stats_only` (`+IRIS_GPU_SPEC_FAST_STATS=1`, identical `τ` across all 4 prompts): `code_s 51.33` (`64.81ms`, **`-1.07ms`**), `code_g 46.47` (`63.17ms`), `prose_s 40.29` (`64.35ms`, **`-1.37ms`**), `long3k_s 43.69` (`73.70ms`, **`-2.37ms`**).
  - `draft_q4_only` (`+IRIS_DRAFT_Q4=1` `dflash-q4mlp.iris`): `draft -1.08` to `-1.28ms/cyc` on all 4 prompts; `code_s 46.87` (`64.52ms`, `τ=3.03`), `code_g 53.61` (`62.05ms`, `τ=3.32`), `prose_s 42.97` (`64.51ms`, `τ=2.79`), `long3k_s 40.70` (`73.22ms`, `τ=3.03`).
  - `top3_all` (all 3 ON): `code_s 47.76` (**`63.31ms`**), `code_g 53.55` (**`62.12ms`**), `prose_s 43.57` (**`63.62ms`**), `long3k_s 51.81` (**`72.71ms`**, `τ=3.77`).
  - `top3_all_greedy_loose` (`+IRIS_DFLASH_GREEDY_CONF_MIN=0.10,0.03,0.06`): `code_g 53.99` (`62.65ms`, `τ=3.37`).
  - Production `athena-llm.service` + timers restarted cleanly (`active`).
