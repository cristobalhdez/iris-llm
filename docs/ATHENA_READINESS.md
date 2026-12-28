# Athena Readiness — Quantization Quality Diagnostic & Mixed-Precision Plan

**Wave15-C · 2026-12-27 · worktree `wt/t_d7b59065` (base: `feat/wave15b-serve-tools`, merged at 30e8e26)**

Goal: explain why `models/iris/nemotron-q4.iris` is noisy (meanKL 1.395 vs Q8 ref) while Athena's
`UD-Q4_K_XL` reaches KLD 0.025 at a similar ~5.9 bpw, and define the exact mixed-precision recipe to
close the gap while staying faster than llama-server.

**Headline findings**

1. **90.4% of the Q4 weight error sits in one tensor family**: the PLE `per_layer_projection`
   (42 × [2560, 256]). A further 7.9% is `attn.q_proj`. Everything else (FFN, norms, embed, output)
   is <0.4% each. This is the same "dynamic per-tensor precision allocation" effect that makes
   `UD-Q4_K_XL` good — but our allocation happens to be uniform Q4 exactly where it hurts most.
2. **The 1.395 vs 0.0249 comparison in the task body mixes two protocols.** Our meanKL=1.395 is the
   engine T=5 single-prompt logit KL; Athena's 0.0249 was measured with `llama-perplexity
   --kl-divergence-base` over 100×512 wikitext chunks (`docs/PERF_PROFILE.md` §3). Not directly
   comparable. A corpus-KL harness for `.iris` exports is a required follow-up before any ≤0.05 gate
   can be claimed apples-to-apples.
3. **Two existing variants already fix complementary halves**: `q4-out1.iris` (5.98 bpw) repairs the
   PLE projection (T5 KL 1.399 → 0.574); `q4bal.iris` (6.92 bpw) repairs attn_q/attn_output/ffn_down
   (→ 0.971). Combining both repairs is the recipe below.

---

## 1. Variant table (all measured in this run)

Disk sizes from `models/iris/`; params 7,463M (7,515M for out1 split-tensor variant); bpw =
8×bytes/params from the load ledger (`logs_kl/ledgers.json` → `logs_kl/variant_table.json`).
Decode t/s from the v1 eval sweep (temp 0.6, iris-serve HTTP, GPU shared with prod-llm + the
concurrent eval processes — same conditions for every variant, so the *relative* ordering is sound;
clean-window records are ~22–23 t/s for our Q4 vs llama.cpp UD-Q4_K_XL 21.4 / Q8 15.8).

| variant | disk GB | bpw | decode t/s (this sweep) | T5 KL vs q8 | T64 KL vs q8 | notes |
|---|---|---|---|---|---|---|
| nemotron-q4.iris | 5.564 | 5.96 | 22.9–23.4 | **1.399** | 5.23 | uniform Q4 G128 core, PLE embed+proj high-prec |
| nemotron-q4-out1.iris | 5.619 | 5.98 | 20.6–21.2 | **0.574** | 4.81 | PLE projection at ~Q8 fidelity (WERR 656 ≈ q8 992) |
| nemotron-q4emb.iris | 5.920 | 6.35 | 20.3–20.6 | 1.395 | 4.39 | embed upgraded — **no KL benefit** (embedding precision is not a driver) |
| nemotron-q4bal.iris | 6.456 | 6.92 | 17.6–17.7 | **0.971** | 3.95 | attn_q/attn_output/ffn_down/k/v Q8; PLE proj still Q4 |
| nemotron-q8.iris | 8.012 | 8.59 | 12.2–12.2 | 0.0 (ref) | 0.0 | reference |

(`nemotron-q4allemb.iris`, 6.81 GB, exists but was not part of this sweep.)
Per-task accuracy (classify / Spanish / math / tool-call) for these five variants: §3.

Family byte budget (GB) — `ple_embed` [262144, 10752] is 2.995 GB = **53.8% of the Q4 file** in
*every* variant (stored Q8 everywhere, incl. q8): ple_proj 0.015→0.029 (q8), attn_q 0.136→0.273,
attn_output 0.136→0.273, attn_k/v 0.022→0.039 each, ffn 0.585→1.170 each, embed 0.357→0.713.

## 2. Highest-KL/error tensors in `nemotron-q4.iris` (vs q4bal / q8)

Weight-reconstruction error (WERR, sum |w_dequant − w_ref|, from `logs_kl/tensor_werr*.json`;
sweep over all 665 tensors vs the q8.iris reference weights, 60 s):

| family (42 tensors each unless noted) | WERR q4 | WERR q8 | share of q4 total | q4bal | q4-out1 |
|---|---|---|---|---|---|
| **per_layer_projection (PLE proj)** | **386,861** | 992 | **90.4%** | = q4 (still Q4) | **656** |
| **attn.q_proj** | **33,869** | 101 | **7.9%** | **101** (Q8) | 11,276 (still Q4) |
| ffn_up | 1,619 | 4.6 | 0.38% | = q4 | 1,275 |
| ffn_gate | 1,616 | 4.5 | 0.38% | = q4 | 1,276 |
| inp_gate | 1,483 | 4.1 | 0.35% | = q4 | 313 |
| ffn_down | 846 | 2.4 | 0.20% | **2.4** (Q8) | 490 |
| attn_output | 452 | 1.3 | 0.11% | **1.3** (Q8) | 349 |
| norms / embed / lm_head | ~0 | ~0 | ~0% | — | — |

Top-10 single tensors (all PLE proj unless noted): layers **30** (47,977), **34** (41,741),
**40** (28,557), **41** (27,986), **31** (26,721), **36** (25,492), **32** (23,365), **11** (19,967),
**25** (18,354), **33** (15,107); plus `blk.41.attn_q` (13,605), `blk.0.attn_q` (6,977).
Depth profile: first-6 layers 13,707 (3.2%), mid 287,125 (67.1%), **last-6 layers 125,915 (29.4%)**
— the deep layers concentrate the error, matching the KL growth over positions.

KV/PLE structure: 42 layers, KV shared on the last 18; first 24 = 4 full-attention (512-dim K/V)
+ 20 sliding (256-dim). Norm tensors are unquantized (no error contribution) — confirmed by the
sweep (no norm tensor in top-30). First/last embed/lm_head are already Q8/F32 — **not** drivers.

Cross-variant KL confirmation (T=5 prompt): q4 1.399 / q4bal 0.971 / q4emb 1.395 / q4-out1 0.574 /
q8 0. Over T=64 the KL of *every* variant compounds to 3.95–5.23 with 21–28/64 top-1 agreement —
long-generation parity cannot be judged from this metric; use the corpus harness (§5).

## 3. Objective accuracy comparison (Athena-style tasks, temp 0.6)

Tasks: 3-way classify ×3, Spanish translation, step-by-step math (ANSWER: 3901), tool-call
(`query_water_bill{project,query}`), served over HTTP by `iris-serve`.
Two harness defects had to be fixed first (both findings in their own right):

- **v1 sweep (max_tokens 256–800): every variant, *including the q8 reference*, hit
  `finish_reason=length`** — thinking consumed the budget before any answer was emitted, so the
  sweep was ungradable. v2 re-run with max_tokens=2048 lets thinking complete (`finish=stop`).
- **The tool was never rendered into the prompt by the pre-Wave15-B build** (prompt_tokens=38, the
  model reasoned "no tool definition provided"). The follow-up re-run (this card) merged the
  reviewed Wave15-B fix `2dba0c3` (multi-round tool reasoning + parser depth cap + gate coverage)
  on top (`5b1b6de` in this worktree) and re-ran the full v2 sweep plus the tool-call probes
  (`eval3`) on that build; the table below is entirely from the `2dba0c3` build.
- Marker-leak check (single-turn `<|channel>thought` / `<turn|>` into `content` with
  `reasoning_len=0`): **verified gone** on the `2dba0c3` build. Old pre-15B v2 logs contain 31
  `<|channel>thought` + 65 `<channel|>` + 43 `<turn|>` occurrences in `content`; all five new
  v2 runs and all 15 eval3 probes contain **zero** marker occurrences in `content`, and
  `reasoning_len>0` wherever thinking occurs (0 only on no-think short answers such as classify-3
  / the Spanish translation). Answers now surface via `reasoning_content` + clean `content`.

Results (v2 + eval3, all on the `2dba0c3` build, 2048-token budget; per-variant JSON in
`logs_eval2/<tag>/tasks_v2.json`, summary `logs_eval2/regrade_summary.json`; tool-call probes
×3 per variant in `logs_eval3/<tag>/toolcall.jsonl`):

| variant | classify (3) | Spanish hits/5 | math (expect 3901) | tool-call (3 probes) |
|---|---|---|---|---|
| q4 | **3/3** (all `stop`) | **5/5** (`stop`) | **3901 ✓** (`stop`) | 3/3 calls; JSON args 3/3; faithful **1/3** |
| q4-out1 | **3/3** (`stop`) | **5/5** (`stop`) | **3901 ✓** (`stop`) | 3/3 calls; JSON args 3/3; faithful **3/3** |
| q4bal | **3/3** (`stop`) | **5/5** (`stop`) | **3901 ✓** (`stop`) | 3/3 calls; JSON args 3/3; faithful **3/3** |
| q4emb | **3/3** (`stop`) | **5/5** (`stop`) | **3901 ✓** (`stop`) | 3/3 calls; JSON args 3/3; faithful **1/3** |
| q8 (ref) | **3/3** (`stop`) | **5/5** (`stop`) | **3901 ✓** (`stop`) | 3/3 calls; JSON args 3/3; faithful **3/3** |

Notes on this table, so the numbers are read honestly:

- **Tool-call accuracy is now measurable** (`prompt_tokens=123` — tools rendered). Across all 15
  eval3 probes: `finish_reason=tool_calls` and a `tool_calls[0]` emitted **15/15**; the
  `arguments` string parses to a JSON object with `project` **15/15** (JSON validity 100%).
  "Faithful" additionally requires the args to reflect the request: `project=athena` **and**
  "Manville WSC" captured in `query` — **11/15** (q4-out1/q4bal/q8 3/3; q4/q4emb 1/3, where the
  model dropped the utility name and sent `"query": "from last month"` / `"bill from last month"` —
  still a plausible tool invocation, arguably a pass for Athena's retrieval layer, but not the
  full-fidelity arg we score). v2's single probe (also on the new build) agrees with eval3 rep 1
  for all five variants.
- **Every task completes with `finish=stop` on the 2048-token budget** across all five variants —
  no `length` truncations in v2 at all (the old run's q4bal `length` cells were from the killed
  pre-15B loop on the old build; the re-run is uniformly clean).
- **The five variants are indistinguishable on task accuracy** (n=6 tasks/variant, all pass; and
  15/15 tool-call invocations). The discriminating signal remains KL/WERR (§2); the only split we
  see is the q4/q4emb arg-faithfulness drop (2/15 probes with a lossy `query` string) — plausibly
  a 4-bit-precision effect on span copying, but n is far too small to claim it as a finding.

## 4. `--max-seq 16384` memory headroom on 780M UMA

- KV cache: **56 KiB/token** (4 full-attn layers × 512-dim K/V + 20 sliding × 256-dim, 2 KV heads,
  f16, K+V; last 18 layers share KV). At `--max-seq 16384`: **0.88 GiB** KV arenas
  (8192 → 0.44 GiB, 32768 → 1.75 GiB). FA2 score scratch per decode step: 0.5 MiB/token-row
  (T=64 rows → 0.03 GiB). Logits 262144 × f32 ≈ 1 MB.
- Weights: q4 5.56 GB / q8 8.01 GB GPU-visible.
- Host: 22 GiB RAM UMA; current state with prod-llm co-running: 5 used / 17 available, 7 GiB swap.
- **Verdict**: `--max-seq 16384` with q4-family weights costs ≈ 5.6 (weights) + 0.9 (KV) + ~1
  (runtime scratch) ≈ **7.5 GiB** — comfortable even co-resident with prod-llm (~5 GiB) and
  desktop; q8 (≈10.5 GiB) fits alone but gets tight when Athena's own engine is resident.
  Recommendation: ship the mixed-precision model (§5) for Athena co-residency; 16384 is safe.

## 5. Mixed-precision recipe → `nemotron-q4mix.iris` (gated, staged)

Principle: buy back exactly the tensors that carry the error, keep everything else Q4 G128.
Stage gating: after each stage, measure T5 KL + build the corpus-KL gate (below) and stop as soon
as the target is met — every stage costs decode t/s.

| stage | change | size | bpw | est. decode (this-sweep conditions) | expected T5 KL |
|---|---|---|---|---|---|
| 0 = q4.iris | — | 5.564 GB | 5.96 | 22.9–23.4 t/s | 1.399 (measured) |
| **1 = q4mix** | PLE proj → Q8 (+14 MB); attn_q → Q8 (+137 MB); attn_k/v → Q8 (+34 MB) | **5.75 GB** | **6.17** | ~19–21 t/s | ~0.2–0.4 (est) |
| 2 | + attn_output → Q8 (+137 MB) | 5.89 GB | 6.32 | ~18–20 t/s | ~0.1–0.3 (est) |
| 3 = q4bal-class + mix | + ffn_down → Q8 (+585 MB) | 6.47 GB | 6.93 | ~17.6 t/s (measured, q4bal) | ≤0.1 plausible |
| escape | Q5/Q6-style uniform bump (llama sweep: Q5_K_M 0.109, Q6_K 0.0366 at 5.74/6.50 bpw) | — | ≥6.5 | — | ≤0.05 |

Evidence for the estimates: out1 fixed PLE proj alone → KL 1.399→0.574 (−59%); bal fixed the attn
side alone → 0.971 (−31%); the two fixes are near-orthogonal in the WERR table. Stage 1+2 leaves
only ffn_up/gate/inp_gate/down/output in Q4 (residual WERR ~6.5k, ~6× the entire q8 error), which
is why ≤0.05 may require stage 3. **Honest caveat: no existing variant is anywhere near 0.05
(best 0.574 at T5) — the KL≤0.05 target should be treated as a gated R&D outcome, not a commitment;
stage 3 + corpus verification is the most likely configuration to meet it while still streaming
less than q8 (6.93 vs 8.59 bpw) and beating llama.cpp's UD-Q4_K_XL speed only with DFlash
speculation (52.9 vs 46.0 t/s measured).**

Practical notes: reuse `q4-out1`'s PLE-proj representation (already proven: WERR 656 vs q8's 992,
+3 MB over plain Q4); keep `ple_embed` Q8 as-is; norms/embed already fine. Decode cost of Q8
attention is the q4bal effect (23 → 17.6 t/s for attn_q+output+down+kv Q8); stages 1–2 are a subset.

**Required verification gate** (new, before any ≤0.05 claim):
1. T5/T64 engine KL vs q8 (existing harness, `scripts/w15c_kl_capture.sh`) — smoke level.
2. **Corpus KLD, apples-to-apples with Athena**: export the mixed model to GGUF (or capture
   engine logits over the same 100×512 wikitext chunks) and run the llama-perplexity
   `--kl-divergence-base baselines/quality/q8_logits.bin` protocol (assets already exist in
   `baselines/quality/`). Gate: Mean KLD ≤ 0.05, Same-top-p ≥ 90%.
3. Accuracy re-run of §3 (all five tasks + tool-call ×3) on the mixed build.

## 6. Follow-ups flagged during this diagnostic

- ~~**Tool-call accuracy re-run** (deliverable 1 gap)~~ — **done** (this card): merged `2dba0c3`
  (`5b1b6de` in this worktree), re-ran `scripts/w15c_serve_eval3.sh` (×3 probes ×5 variants) and
  the full v2 sweep; §3 tool-call column filled (15/15 calls, 15/15 JSON args, 11/15 faithful).
- ~~**Serve: single-turn marker leak**~~ — **verified fixed** on the `2dba0c3` build: zero
  `<|channel>`/`<turn|>` occurrences in `content` across all new runs, `reasoning_len>0` where
  thinking occurs (§3).
- **Eval harness**: keep `max_tokens ≥ 2048` for thinking-on evals; 512 truncates thinking for
  *every* variant including Q8 and makes quality look uniformly bad.
- **Tool rendering**: any accuracy eval with `tools` must use a Wave15-B build; the pre-tools build
  silently drops tools from the rendered prompt. (`scripts/w15c_serve_eval2.sh` was itself serving
  from the main-repo build — fixed to serve from this worktree's build and to accept a
  `VARIANTS=` subset.)
- **Tool-call fidelity follow-up**: q4/q4emb dropped the utility name from `query` in 2/15 probes
  (still valid tool calls). Worth a larger probe set (n≥10/variant) if Athena's retrieval layer
  turns out to be sensitive to `query` fidelity.
- **Metric debt**: build the corpus-KL gate for `.iris` (§5.2) — until then "KLD ≤ 0.05" is not a
  well-defined claim across engines.

*Artifacts: `logs_kl/{kl_summary,tensor_werr_summary,variant_table}.json`, `logs_eval/` (v1),
`logs_eval2/` (v2 + regrade), `logs_eval3/` (tool-call, Wave15-B build), scripts `w15c_*`.*
