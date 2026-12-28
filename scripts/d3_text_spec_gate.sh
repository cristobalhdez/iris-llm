#!/bin/bash
# D3b text-mode greedy DFlash spec gate: spec outputs match greedy baseline (temp=0 repeat-penalty=1).
set -euo pipefail
cd "$(dirname "$0")/.."
unset IRIS_FAST IRIS_NO_FAST
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
PROMPTS=("Write a short story about a robot." "List three prime numbers.")
for i in "${!PROMPTS[@]}"; do
  p="${PROMPTS[$i]}"
  env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 ./build/iris-run --model models/iris/nemotron-q4.iris --tokenizer "$TOK" --chat-user "$p" --temp 0 --repeat-penalty 1 --n-predict 16 --ignore-eos 1 >logs/text_spec_base_$i.out 2>logs/text_spec_base_$i.err
  env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 ./build/iris-run --model models/iris/nemotron-q4.iris --tokenizer "$TOK" --chat-user "$p" --temp 0 --repeat-penalty 1 --n-predict 16 --ignore-eos 1 >logs/text_spec_$i.out 2>logs/text_spec_$i.err
done
.venv/bin/python - <<'PY'
import re,sys
ok=True
for i in range(2):
 a=open(f'logs/text_spec_base_{i}.out').read().splitlines()
 b=open(f'logs/text_spec_{i}.out').read().splitlines()
 aa=[l for l in a if not l.startswith('TIMINGS') and not l.startswith('LOAD')]
 bb=[l for l in b if not l.startswith('TIMINGS') and not l.startswith('LOAD')]
 good=(aa==bb and any(l.startswith('OUTPUT:') for l in aa))
 st=open(f'logs/text_spec_{i}.err').read()
 stats=re.search(r'SPEC_STATS .*',st)
 good=good and stats is not None
 ok=ok and good
 print(f'TEXT_SPEC {i}: {"PASS" if good else "FAIL"} out_equal={aa==bb}')
 if stats: print(' ',stats.group(0)[:120])
print('TEXT_SPEC_GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
