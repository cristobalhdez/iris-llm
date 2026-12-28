#!/bin/bash
# IRIS_SPARSE_UP_GATE=1 gate (default OFF): gate-predicated sparse-UP decode GEMV.
# Checks:
#   1. Exact bit-exact mode (IRIS_SPARSE_UP_GATE=1, no IRIS_SPARSE_UP_EPS):
#      >=8 diverse prompts (lengths ~8/~64/~512 tokens) with --temp 0
#      --repeat-penalty 1 --n-predict 64: flag-on OUTPUT/token IDs identical to the
#      flag-off baseline; stderr proves the sparse path is active on flag-on runs
#      (IRIS_SPARSE_UP_GATE=1 active + sparse_up counters dispatches>0) and never on
#      flag-off runs. Plus a raw decode-logits BIT-EXACT check (IRIS_DUMP_DECODE_LOGITS
#      byte compare, bitdiff=0) and an IRIS_DFLASH=1 greedy spec pair identity.
#   2. Approx modes (IRIS_SPARSE_UP_EPS=0.05 / 0.10): decode logits dumps vs baseline;
#      KL is computed per step and gated ONLY over same-context steps (steps where the
#      two runs still sample identical tokens — after trajectory divergence KL measures
#      context drift, not threshold impact). Report actual skip% from the shader-side
#      atomic counters (sparse_up counters skips/waves skip_pct).
#   3. Paired T=1 decode t/s delta for exact / eps=0.05 / eps=0.10 vs baseline
#      (informational — GPU contention on this host halves absolute t/s).
#   4. d3_gate_oob.sh and d3_text_spec_gate.sh PASS.
set -uo pipefail
cd "$(dirname "$0")/.."
unset IRIS_FAST IRIS_NO_FAST IRIS_SPARSE_UP_GATE IRIS_SPARSE_UP_EPS IRIS_DFLASH IRIS_DFLASH_TRACE IRIS_DUMP_DECODE_LOGITS IRIS_DFLASH_SPEC IRIS_NO_DFLASH_SPEC
MODEL=models/iris/nemotron-q4.iris
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
mkdir -p logs
fails=0

logits_cmp() { # name file_a file_b -> bitdiff count
  .venv/bin/python - "$1" "$2" "$3" <<'PY'
import sys
a = open(sys.argv[2], 'rb').read()
b = open(sys.argv[3], 'rb').read()
if len(a) != len(b):
    print(f"  SPARSE_LOGITS {sys.argv[1]}: FAIL (size {len(a)} vs {len(b)})"); sys.exit(1)
diff = sum(1 for x, y in zip(a, b) if x != y)
print(f"  SPARSE_LOGITS {sys.argv[1]}: {'PASS' if diff == 0 else 'FAIL'} (bitdiff={diff} bytes={len(a)})")
sys.exit(0 if diff == 0 else 1)
PY
}

echo "== 1. exact bit-exact mode identity across 9 prompts (lengths ~8/64/512) =="
# Build the ~512-token raw long prompts programmatically (same recipe as greedy_gpu_argmax_gate.sh).
.venv/bin/python - <<'PY'
import pathlib
sent = ("The lighthouse keeper counted every wave that broke against the northern rocks, "
        "wondering whether the storm would reach the village before midnight. ")
pathlib.Path("logs/greedy_gpu_long1.txt").write_text(sent * 26, encoding="utf-8")
sent2 = ("A cartographer tracing the old mountain roads found that every map drawn before "
         "the war had quietly rotated the river by two degrees, and nobody had ever noticed. ")
pathlib.Path("logs/greedy_gpu_long2.txt").write_text(sent2 * 26, encoding="utf-8")
PY
run_passes=0
run_pair() {
  local name="$1"; shift
  env -u IRIS_SPARSE_UP_GATE ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/spu_base_$name.out" 2> "logs/spu_base_$name.err"
  env IRIS_SPARSE_UP_GATE=1 IRIS_SPARSE_UP_STATS=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/spu_on_$name.out" 2> "logs/spu_on_$name.err"
  if grep -q "IRIS_SPARSE_UP_GATE=1 active" "logs/spu_base_$name.err"; then
    echo "  FAIL $name: active log on flag-off baseline"; fails=$((fails+1)); return
  fi
  if ! grep -q "IRIS_SPARSE_UP_GATE=1 active" "logs/spu_on_$name.err"; then
    echo "  FAIL $name: missing active log on flag-on run"; fails=$((fails+1)); return
  fi
  if ! grep -Eq "sparse_up counters dispatches=[1-9]" "logs/spu_on_$name.err"; then
    echo "  FAIL $name: sparse_up dispatches=0 on flag-on run (path never taken)"; fails=$((fails+1)); return
  fi
  if ! .venv/bin/python - "$name" <<'PY'
import sys
name = sys.argv[1]
def norm(p):
    return [l for l in open(p).read().splitlines() if not l.startswith(('TIMINGS', 'LOAD'))]
a, b = norm(f'logs/spu_base_{name}.out'), norm(f'logs/spu_on_{name}.out')
ok = a == b and any(l.startswith('OUTPUT:') for l in b)
if not ok:
    print(f"  FAIL {name}: OUTPUT/token mismatch")
    for x, y in zip(a, b):
        if x != y: print(f"   base: {x[:80]!r}\n   on:   {y[:80]!r}"); break
sys.exit(0 if ok else 1)
PY
  then fails=$((fails+1)); return; fi
  run_passes=$((run_passes+1))
  echo "  PASS $name ($(grep -o 'prompt_n=[0-9]*' "logs/spu_on_$name.out" | head -1))"
}
run_pair s1_chat  --chat-user "Write a haiku about rain."
run_pair s2_raw   --raw 1 --raw-prompt "Explain what a prime number is in one short sentence."
run_pair s3_raw   --raw 1 --raw-prompt "Name three colors:"
run_pair m1_chat  --chat-user "Summarize the plot of Romeo and Juliet in one paragraph, then list the main characters."
run_pair m2_raw   --raw 1 --raw-prompt "Describe how bread is made, from mixing flour and water to pulling a finished loaf out of the oven, in about sixty words."
run_pair m3_chat  --chat-user "Give me ten practical uses for a paperclip, one per line."
run_pair l1_raw   --raw 1 --prompt-file logs/greedy_gpu_long1.txt
run_pair l2_chat  --chat-user "Write a detailed product review of a budget mechanical keyboard: build quality, typing sound, software, and whether you would recommend it after six months of daily use. Be specific and opinionated."
run_pair l3_raw   --raw 1 --prompt-file logs/greedy_gpu_long2.txt

echo "== 2. exact mode decode logits BIT-EXACT (bitdiff=0) =="
KL_PROMPT="Summarize the plot of Romeo and Juliet in one paragraph, then list the main characters."
env -u IRIS_SPARSE_UP_GATE IRIS_DUMP_DECODE_LOGITS="$PWD/logs/spu_base_logits.bin" ./build/iris-run \
    --model "$MODEL" --tokenizer "$TOK" --chat-user "$KL_PROMPT" --temp 0 --repeat-penalty 1 \
    --n-predict 48 --ignore-eos 1 > logs/spu_kl_base.out 2> logs/spu_kl_base.err
env IRIS_DUMP_DECODE_LOGITS="$PWD/logs/spu_exact_logits.bin" IRIS_SPARSE_UP_GATE=1 ./build/iris-run \
    --model "$MODEL" --tokenizer "$TOK" --chat-user "$KL_PROMPT" --temp 0 --repeat-penalty 1 \
    --n-predict 48 --ignore-eos 1 > logs/spu_kl_exact.out 2> logs/spu_kl_exact.err
logits_cmp exact logs/spu_base_logits.bin logs/spu_exact_logits.bin || fails=$((fails+1))
if ! diff -q <(grep -vE '^(TIMINGS|LOAD)' logs/spu_kl_base.out) <(grep -vE '^(TIMINGS|LOAD)' logs/spu_kl_exact.out) >/dev/null; then
  echo "  FAIL exact tokens differ (dump run)"; fails=$((fails+1))
else
  echo "  PASS exact tokens identical (dump run)"
fi

echo "== 3. exact mode IRIS_DFLASH=1 greedy spec pair identity =="
env -u IRIS_DFLASH_SPEC_TRACE -u IRIS_SPARSE_UP_GATE IRIS_DFLASH=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
    --chat-user "Write a short story about a robot." --temp 0 --repeat-penalty 1 --n-predict 16 --ignore-eos 1 \
    > logs/spu_df_base.out 2> logs/spu_df_base.err
env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_SPARSE_UP_GATE=1 ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
    --chat-user "Write a short story about a robot." --temp 0 --repeat-penalty 1 --n-predict 16 --ignore-eos 1 \
    > logs/spu_df_on.out 2> logs/spu_df_on.err
if ! diff -q <(grep -vE '^(TIMINGS|LOAD)' logs/spu_df_base.out) <(grep -vE '^(TIMINGS|LOAD)' logs/spu_df_on.out) >/dev/null; then
  echo "  FAIL dflash pair output differs"; fails=$((fails+1))
elif ! grep -q "IRIS_SPARSE_UP_GATE=1 active" logs/spu_df_on.err; then
  echo "  FAIL dflash pair: active log missing"; fails=$((fails+1))
else
  echo "  PASS dflash pair identical + active"
fi

echo "== 4. approx modes (IRIS_SPARSE_UP_EPS) KL + skip% =="
for eps in 0.05 0.10; do
  env IRIS_DUMP_DECODE_LOGITS="$PWD/logs/spu_eps${eps}_logits.bin" IRIS_SPARSE_UP_GATE=1 IRIS_SPARSE_UP_STATS=1 IRIS_SPARSE_UP_EPS=$eps ./build/iris-run \
      --model "$MODEL" --tokenizer "$TOK" --chat-user "$KL_PROMPT" --temp 0 --repeat-penalty 1 \
      --n-predict 48 --ignore-eos 1 > "logs/spu_eps$eps.out" 2> "logs/spu_eps$eps.err"
  grep "sparse_up counters" "logs/spu_eps$eps.err"
done
.venv/bin/python - <<'PY' || fails=$((fails+1))
import sys
import numpy as np
V = None
base = np.fromfile('logs/spu_base_logits.bin', dtype=np.float32)
V = base.size // 48
base = base.reshape(48, V)
def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))
pl = logsoftmax(base.astype(np.float64))
topb = base.argmax(axis=-1)
ok = True
for eps in ('0.05', '0.10'):
    b = np.fromfile(f'logs/spu_eps{eps}_logits.bin', dtype=np.float32).reshape(48, V)
    q = logsoftmax(b.astype(np.float64))
    kl = (np.exp(pl) * (pl - q)).sum(axis=-1)
    topq = b.argmax(axis=-1)
    same = topb == topq
    # same-context KL: only steps where both runs still produced the same token
    c = np.cumprod(same.astype(np.float64))  # 1 up to first divergence
    ctx = kl[c > 0]
    nmatch = int(same.sum())
    print(f"  eps={eps}: mean_same_ctx_KL={ctx.mean() if len(ctx) else float('nan'):.4f} "
          f"max_same_ctx_KL={ctx.max() if len(ctx) else float('nan'):.4f} "
          f"top1_match={100.0 * nmatch / len(same):.1f}% ({nmatch}/{len(same)})")
    good = len(ctx) > 0 and ctx.mean() < 0.10 and ctx.max() < 1.0 and nmatch / len(same) >= 0.30
    print(f"  eps={eps}: {'PASS' if good else 'FAIL'}")
    ok = ok and good
sys.exit(0 if ok else 1)
PY

echo "== 5. paired T=1 decode t/s (informational; GPU contention halves absolute t/s) =="
TPROMPT="Write a detailed product review of a budget mechanical keyboard: build quality, typing sound, software, and whether you would recommend it after six months of daily use. Be specific and opinionated."
tp() { # tag, env-args... -> "tag <gen_tps>"
  local tag="$1"; shift
  echo "$tag $(env "$@" ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --chat-user "$TPROMPT" \
      --temp 0 --repeat-penalty 1 --n-predict 96 --ignore-eos 1 2>&1 | grep -o 'gen_tps=[0-9.]*' | head -1 | cut -d= -f2)"
}
bt=$(tp base -u IRIS_SPARSE_UP_GATE)
et=$(tp exact IRIS_SPARSE_UP_GATE=1)
e5=$(tp eps005 IRIS_SPARSE_UP_GATE=1 IRIS_SPARSE_UP_EPS=0.05)
e10=$(tp eps010 IRIS_SPARSE_UP_GATE=1 IRIS_SPARSE_UP_EPS=0.10)
.venv/bin/python - "$bt" "$et" "$e5" "$e10" <<'PY'
import sys
vals = {}
for a in sys.argv[1:]:
    tag, v = a.split()
    vals[tag] = float(v)
b = vals.get('base', 0.0)
for tag in ('exact', 'eps005', 'eps010'):
    if tag in vals and b > 0:
        print(f"  decode_tps {tag}={vals[tag]:.2f} vs base={b:.2f} delta={100.0 * (vals[tag] - b) / b:+.1f}%")
PY

echo "== 6. regression gates =="
if bash scripts/d3_gate_oob.sh; then echo "  PASS d3_gate_oob"; else echo "  FAIL d3_gate_oob"; fails=$((fails+1)); fi
if bash scripts/d3_text_spec_gate.sh; then echo "  PASS d3_text_spec"; else echo "  FAIL d3_text_spec"; fails=$((fails+1)); fi

echo "== summary =="
if [ "$run_passes" -ge 8 ] && [ "$fails" -eq 0 ]; then
  echo "SPARSE_UP_GATE PASS (exact_pairs=$run_passes fails=$fails)"
  exit 0
fi
echo "SPARSE_UP_GATE FAIL (exact_pairs=$run_passes/9 fails=$fails)"
exit 1
