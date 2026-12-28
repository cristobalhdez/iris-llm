#!/bin/bash
# IRIS_GREEDY_GPU_ARGMAX=1 gate (default OFF): zero-logit-readback greedy decode.
# Checks (both iris-run and iris-serve):
#   1. >=8 diverse prompts (lengths ~8/~64/~512 tokens) with --temp 0
#      --repeat-penalty 1 --n-predict 64: flag-on OUTPUT/token IDs are identical
#      to the host-sampler flag-off baseline, and stderr proves the GPU argmax
#      path is active on flag-on runs and never on flag-off runs.
#   2. Non-greedy requests (--temp 0.6, and --temp 0 --repeat-penalty 1.1) skip
#      the GPU argmax path and stay byte-identical flag-off vs flag-on.
#   3. iris-serve: temp 0 and temp 0.6 completions match flag-off vs flag-on;
#      only the temp-0 request logs GREEDY_GPU_ARGMAX=1 active.
set -uo pipefail
cd "$(dirname "$0")/.."
unset IRIS_FAST IRIS_NO_FAST IRIS_GREEDY_GPU_ARGMAX IRIS_DFLASH_SPEC IRIS_NO_DFLASH_SPEC IRIS_DFLASH IRIS_DFLASH_TRACE IRIS_DUMP_DECODE_LOGITS
MODEL=models/iris/nemotron-q4.iris
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
mkdir -p logs
GG="IRIS_GREEDY_GPU_ARGMAX=1"
run_passes=0; run_fails=0

# Build the ~512-token raw long prompts programmatically (varied sentences, not
# one repeated line, so the tokenizer produces ~512 real tokens).
.venv/bin/python - <<'PY'
import pathlib
sent = ("The lighthouse keeper counted every wave that broke against the northern rocks, "
        "wondering whether the storm would reach the village before midnight. ")
p512 = pathlib.Path("logs/greedy_gpu_long1.txt"); p512.write_text(sent * 26, encoding="utf-8")
sent2 = ("A cartographer tracing the old mountain roads found that every map drawn before "
         "the war had quietly rotated the river by two degrees, and nobody had ever noticed. ")
p512b = pathlib.Path("logs/greedy_gpu_long2.txt"); p512b.write_text(sent2 * 26, encoding="utf-8")
PY

# run_pair <name> <mode-run-args...>: flag-off baseline vs flag-on; requires
# identical OUTPUT text (token IDs), active-log on flag-on only.
run_pair() {
  local name="$1"; shift
  env -u IRIS_GREEDY_GPU_ARGMAX ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/gg_base_$name.out" 2> "logs/gg_base_$name.err"
  env $GG ./build/iris-run --model "$MODEL" --tokenizer "$TOK" \
      --temp 0 --repeat-penalty 1 --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/gg_on_$name.out" 2> "logs/gg_on_$name.err"
  if grep -q "GREEDY_GPU_ARGMAX=1 active" "logs/gg_base_$name.err"; then
    echo "  FAIL $name: active log on flag-off baseline"; run_fails=$((run_fails+1)); return 1
  fi
  if ! grep -q "GREEDY_GPU_ARGMAX=1 active" "logs/gg_on_$name.err"; then
    echo "  FAIL $name: missing active log on flag-on run"; run_fails=$((run_fails+1)); return 1
  fi
  if ! .venv/bin/python - "$name" <<'PY'
import sys
name = sys.argv[1]
def norm(p):
    return [l for l in open(p).read().splitlines() if not l.startswith(('TIMINGS', 'LOAD'))]
ok = True
a, b = norm(f'logs/gg_base_{name}.out'), norm(f'logs/gg_on_{name}.out')
if a != b or not any(l.startswith('OUTPUT:') for l in b):
    print(f"  FAIL {name}: OUTPUT/token mismatch")
    for x, y in zip(a, b):
        if x != y: print(f"   base: {x[:80]!r}\n   on:   {y[:80]!r}"); break
    ok = False
sys.exit(0 if ok else 1)
PY
  then run_fails=$((run_fails+1)); return 1; fi
  run_passes=$((run_passes+1))
  echo "  PASS $name ($(grep -o 'prompt_n=[0-9]*' "logs/gg_on_$name.out" | head -1))"
}

echo "== 1. greedy temp=0 rp=1 identity across 9 prompts (lengths ~8/64/512) =="
run_pair s1_chat  --chat-user "Write a haiku about rain."
run_pair s2_raw   --raw 1 --raw-prompt "Explain what a prime number is in one short sentence."
run_pair s3_raw   --raw 1 --raw-prompt "Name three colors:"
run_pair m1_chat  --chat-user "Summarize the plot of Romeo and Juliet in one paragraph, then list the main characters."
run_pair m2_raw   --raw 1 --raw-prompt "Describe how bread is made, from mixing flour and water to pulling a finished loaf out of the oven, in about sixty words."
run_pair m3_chat  --chat-user "Give me ten practical uses for a paperclip, one per line."
run_pair l1_raw   --raw 1 --prompt-file logs/greedy_gpu_long1.txt
run_pair l2_chat  --chat-user "Write a detailed product review of a budget mechanical keyboard: build quality, typing sound, software, and whether you would recommend it after six months of daily use. Be specific and opinionated."
run_pair l3_raw   --raw 1 --prompt-file logs/greedy_gpu_long2.txt
echo "greedy pairs: pass=$run_passes fail=$run_fails"

echo "== 2. non-greedy requests skip the GPU path and stay identical =="
ng_pass=0; ng_fail=0
check_ng() {
  local name="$1"; shift
  env -u IRIS_GREEDY_GPU_ARGMAX ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/gg_ng_base_$name.out" 2> "logs/gg_ng_base_$name.err"
  env $GG ./build/iris-run --model "$MODEL" --tokenizer "$TOK" --n-predict 64 --ignore-eos 1 "$@" \
      > "logs/gg_ng_on_$name.out" 2> "logs/gg_ng_on_$name.err"
  if grep -q "GREEDY_GPU_ARGMAX=1 active" "logs/gg_ng_on_$name.err"; then
    echo "  FAIL $name: greedy_gpu active on non-greedy request"; ng_fail=$((ng_fail+1)); return
  fi
  if ! .venv/bin/python - "$name" <<'PY'
import sys
name = sys.argv[1]
def norm(p):
    return [l for l in open(p).read().splitlines() if not l.startswith(('TIMINGS', 'LOAD'))]
ok = norm(f'logs/gg_ng_base_{name}.out') == norm(f'logs/gg_ng_on_{name}.out')
sys.exit(0 if ok else 1)
PY
  then
    echo "  FAIL $name: non-greedy output differs flag-off vs flag-on"; ng_fail=$((ng_fail+1)); return
  fi
  ng_pass=$((ng_pass+1)); echo "  PASS $name (skipped + identical)"
}
check_ng t06 --temp 0.6 --seed 7  --chat-user "Write a short poem about a river at dawn."
check_ng rp11 --temp 0 --repeat-penalty 1.1 --seed 7 --chat-user "Write a short poem about a river at dawn."
echo "non-greedy checks: pass=$ng_pass fail=$ng_fail"

echo "== 3. iris-serve temp 0 / temp 0.6 =="
serve_port=18081
serve_req() { # outfile, temperature, repeat_penalty, max_tokens
  .venv/bin/python - "$1" "$2" "$3" "$4" "$serve_port" <<'PY'
import json, sys, urllib.request
out, temp, rp, mt, port = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
body = json.dumps({"messages": [{"role": "user", "content": "Explain the water cycle in exactly three short sentences."}],
                   "max_tokens": mt, "temperature": temp, "repeat_penalty": rp, "stream": False}).encode()
r = urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=120)
open(out, "wb").write(r.read())
PY
}
serve_run() { # tag, env-args for `env` (e.g. -u IRIS_GREEDY_GPU_ARGMAX / IRIS_GREEDY_GPU_ARGMAX=1)
  local tag="$1"; shift
  ( env "$@" ./build/iris-serve --model "$MODEL" --tokenizer "$TOK" --port "$serve_port" \
      > "logs/gg_serve_$tag.out" 2> "logs/gg_serve_$tag.err" & echo $! > "logs/gg_serve_$tag.pid" )
  for i in $(seq 1 60); do
    grep -q SERVE_READY "logs/gg_serve_$tag.err" && break
    sleep 1
  done
  grep -q SERVE_READY "logs/gg_serve_$tag.err" || { echo "  FAIL serve $tag: not ready"; kill "$(cat logs/gg_serve_$tag.pid)" 2>/dev/null; return 1; }
  serve_req "logs/gg_serve_${tag}_t0.json" 0 1 32
  serve_req "logs/gg_serve_${tag}_t06.json" 0.6 1 32
  kill "$(cat "logs/gg_serve_$tag.pid")" 2>/dev/null
  wait "$(cat "logs/gg_serve_$tag.pid")" 2>/dev/null
}
sv_pass=0; sv_fail=0
serve_run off -u IRIS_GREEDY_GPU_ARGMAX
serve_run on IRIS_GREEDY_GPU_ARGMAX=1
if ! grep -c "GREEDY_GPU_ARGMAX=1 active" "logs/gg_serve_on.err" | grep -qx 1; then
  echo "  FAIL serve: active log count $(grep -c 'GREEDY_GPU_ARGMAX=1 active' logs/gg_serve_on.err 2>/dev/null) != 1 (temp0 only)"; sv_fail=$((sv_fail+1))
else
  echo "  PASS serve: active logged exactly once (temp-0 request only)"; sv_pass=$((sv_pass+1))
fi
.venv/bin/python - <<'PY' && sv_pass=$((sv_pass+1)) || sv_fail=$((sv_fail+1))
import json, sys
def content(p):
    return json.load(open(p))["choices"][0]["message"]["content"]
ok = True
for tag, label in (("t0", "temp 0"), ("t06", "temp 0.6")):
    a, b = content(f'logs/gg_serve_off_{tag}.json'), content(f'logs/gg_serve_on_{tag}.json')
    if a != b: print(f"  FAIL serve {label}: content differs"); ok = False
    else: print(f"  PASS serve {label}: content identical")
sys.exit(0 if ok else 1)
PY

echo "== summary =="
total_fail=$((run_fails + ng_fail + sv_fail))
if [ "$run_passes" -ge 8 ] && [ "$ng_pass" -eq 2 ] && [ "$sv_pass" -eq 2 ] && [ "$total_fail" -eq 0 ]; then
  echo "GREEDY_GPU_ARGMAX_GATE PASS (greedy_pairs=$run_passes non_greedy=$ng_pass serve=$sv_pass)"
  exit 0
fi
echo "GREEDY_GPU_ARGMAX_GATE FAIL (greedy_pairs=$run_passes/$((run_passes+run_fails)) non_greedy=$ng_pass/2 serve=$sv_pass/2 fails=$total_fail)"
exit 1
