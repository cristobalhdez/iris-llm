#!/bin/bash
# Fast-cycle gate (IRIS_DFLASH_FAST_CYCLE=1).
# Checks:
#  1. 100% bit-exact 128-token output identity FAST_CYCLE=0 vs =1 across all 5
#     prompts in logs/d3_multi5_tokens.txt (tokens --gen spec loop, batch verify).
#  2. Same identity with IRIS_DFLASH_STAGED_AUTO=1 (fast cycle composes with the
#     causal staged/batch selector, batch + staged + auto arms).
#  3. MULTI_FILE harness identity FAST_CYCLE=0 vs =1 on all 5 prompts (gen 128).
#  4. Guards: ignored with IRIS_DFLASH_PMIN>0, with IRIS_DUMP_DECODE_LOGITS set,
#     and without IRIS_DFLASH_SPEC.
set -euo pipefail
cd "$(dirname "$0")/.."
D=logs/fast_cycle; rm -rf "$D"; mkdir -p "$D"
SCRUB=(-u IRIS_DFLASH -u IRIS_DFLASH_SPEC -u IRIS_DFLASH_PMIN -u IRIS_DFLASH_SPEC_NMAX -u IRIS_SPEC_FORCE_ROUNDS \
  -u IRIS_DFLASH_STAGED_VERIFY -u IRIS_DFLASH_STAGED_AUTO -u IRIS_DFLASH_FAST_CYCLE -u IRIS_DFLASH_SPEC_TRACE \
  -u IRIS_D3_PERF_ASSERT -u IRIS_D3_DUMP_KV -u IRIS_D3_MULTI_FILE -u IRIS_D3_MULTI_GEN \
  -u IRIS_REF_ATTN -u IRIS_REF_DECODE_ATTN -u IRIS_NO_DFLASH_SPEC -u IRIS_NO_DFLASH_BLOCK \
  -u IRIS_PROFILE -u IRIS_DUMP_DECODE_LOGITS)

run_arm() { # tag tokens gen extra_env...
  local tag=$1 toks=$2 gen=$3; shift 3
  env "${SCRUB[@]}" IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_DFLASH_SPEC_NMAX=4 "$@" \
    ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$toks" --gen "$gen" --ignore-eos 1 \
    >"$D/${tag}.out" 2>"$D/${tag}.err"
}

# ---- 1) token identity FAST off/on, all 5 prompts (gen 128, batch verify) ----
LINE=1
while [ $LINE -le 5 ]; do
  T=$(sed -n "${LINE}p" logs/d3_multi5_tokens.txt)
  run_arm "p${LINE}_base" "$T" 128
  run_arm "p${LINE}_fast" "$T" 128 IRIS_DFLASH_FAST_CYCLE=1
  LINE=$((LINE+1))
done

# ---- 2) composition with STAGED_AUTO (batch/staged/auto arms, fast on) ----
T1=$(sed -n "1p" logs/d3_multi5_tokens.txt)
run_arm "c1_base" "$T1" 128
run_arm "c1_fast_batch" "$T1" 128 IRIS_DFLASH_FAST_CYCLE=1
run_arm "c1_fast_staged" "$T1" 128 IRIS_DFLASH_FAST_CYCLE=1 IRIS_DFLASH_STAGED_VERIFY=1
run_arm "c1_fast_auto" "$T1" 128 IRIS_DFLASH_FAST_CYCLE=1 IRIS_DFLASH_STAGED_AUTO=1

# ---- 3) MULTI_FILE harness identity (gen 128, all 5 prompts) ----
env "${SCRUB[@]}" IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_DFLASH_SPEC_NMAX=4 \
  IRIS_D3_MULTI_FILE=logs/d3_multi5_tokens.txt IRIS_D3_MULTI_GEN=128 \
  ./build/iris-run --model models/iris/nemotron-q4.iris --tokens 2 --ignore-eos 1 \
  >"$D/multi_base.out" 2>"$D/multi_base.err"
env "${SCRUB[@]}" IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_DFLASH_SPEC_NMAX=4 IRIS_DFLASH_FAST_CYCLE=1 \
  IRIS_D3_MULTI_FILE=logs/d3_multi5_tokens.txt IRIS_D3_MULTI_GEN=128 \
  ./build/iris-run --model models/iris/nemotron-q4.iris --tokens 2 --ignore-eos 1 \
  >"$D/multi_fast.out" 2>"$D/multi_fast.err"

# ---- 4) guards (short gens) ----
set +e
run_arm "guard_pmin" "2" 8 IRIS_DFLASH_FAST_CYCLE=1 IRIS_DFLASH_PMIN=0.5
run_arm "guard_dump" "2" 8 IRIS_DFLASH_FAST_CYCLE=1 IRIS_DUMP_DECODE_LOGITS=logs/fast_cycle/dump_logits.bin
env "${SCRUB[@]}" IRIS_DFLASH=1 IRIS_DFLASH_FAST_CYCLE=1 \
  ./build/iris-run --model models/iris/nemotron-q4.iris --tokens 2 --gen 8 --ignore-eos 1 \
  >"$D/guard_nospec.out" 2>"$D/guard_nospec.err"
set -e

.venv/bin/python - <<'PY'
import os,re,sys
D='logs/fast_cycle'; ok=True
def toks(p):
    for l in open(p):
        m=re.match(r'^generated \d+ tokens .*?: (.*)$',l)
        if m: return m.group(1).split()
    return None
def err(p): return open(f'{D}/{p}.err').read()
# 1) per-prompt fast vs base identity + SPEC_STATS delta
stats=[]
for i in range(1,6):
    b=toks(f'{D}/p{i}_base.out'); f=toks(f'{D}/p{i}_fast.out')
    g=(b is not None and f is not None and b==f and len(f)==128)
    ok=ok and g
    print(f'FAST_IDENT_p{i} {"PASS" if g else "FAIL"} n={len(b) if b else 0} eq={b==f}')
    e=err(f'p{i}_fast')
    g2=('FAST_CYCLE=1' in e)
    ok=ok and g2
    m=re.search(r'SPEC_STATS cycles=(\d+) drafted=(\d+) accepted_drafts=(\d+) tau=([0-9.]+) draft_ms=([0-9.]+) verify_ms=([0-9.]+)',e)
    if m: stats.append((int(m.group(1)),float(m.group(5)),float(m.group(6))))
    print(f'FAST_BANNER_p{i} {"PASS" if g2 else "FAIL"}')
    mb=re.search(r'SPEC_STATS cycles=(\d+) drafted=(\d+) accepted_drafts=(\d+) tau=([0-9.]+) draft_ms=([0-9.]+) verify_ms=([0-9.]+)',err(f'p{i}_base'))
    if m and mb:
        print(f'  p{i} base draft_ms={float(mb.group(5)):.1f} verify_ms={float(mb.group(6)):.1f} | fast draft_ms={float(m.group(5)):.1f} verify_ms={float(m.group(6)):.1f}')
# 2) composition arms
b=toks(f'{D}/c1_base.out'); fb=toks(f'{D}/c1_fast_batch.out'); fs=toks(f'{D}/c1_fast_staged.out'); fa=toks(f'{D}/c1_fast_auto.out')
g=(b is not None and b==fb==fs==fa and len(b)==128)
ok=ok and g
print(f'FAST_COMPOSE {"PASS" if g else "FAIL"} eq_bfb={b==fb} eq_bfs={b==fs} eq_bfa={b==fa}')
# 3) MULTI_FILE harness
def multi(p):
    xs=[]
    for l in open(p):
        m=re.match(r'^MULTI prompt=(\d+) ident=(\d+) match=(\d+)/(\d+) firstdiff=(-?\d+)$',l)
        if m: xs.append((int(m.group(2)),int(m.group(3)),int(m.group(4))))
    s=re.search(r'^MULTI_SUMMARY prompts=(\d+) all_ident=(\d+) token_identity=([0-9.]+)%',open(p).read(),re.M)
    return xs,s
xb,sb=multi(f'{D}/multi_base.out'); xf,sf=multi(f'{D}/multi_fast.out')
g=(len(xb)==5 and len(xf)==5 and all(i==1 for i,_,_ in xf) and sb is not None and sf is not None
   and sb.group(2)=='1' and sf.group(2)=='1')
ok=ok and g
print(f'FAST_MULTI {"PASS" if g else "FAIL"} all_ident_base={sb.group(2) if sb else "?"} all_ident_fast={sf.group(2) if sf else "?"}')
# 4) guards
gp=err('guard_pmin'); g=('IRIS_DFLASH_FAST_CYCLE ignored with IRIS_DFLASH_PMIN>0' in gp and 'FAST_CYCLE=1\n' not in gp)
ok=ok and g; print(f'FAST_GUARD_PMIN {"PASS" if g else "FAIL"}')
gd=err('guard_dump'); g=('IRIS_DFLASH_FAST_CYCLE ignored with debug logits dump active' in gd and 'FAST_CYCLE=1\n' not in gd)
ok=ok and g; print(f'FAST_GUARD_DUMP {"PASS" if g else "FAIL"}')
gn=err('guard_nospec'); g=('FAST_CYCLE=1' not in gn)
ok=ok and g; print(f'FAST_GUARD_NOSPEC {"PASS" if g else "FAIL"}')
if stats:
    cd=sum(s[1] for s in stats)/len(stats); cv=sum(s[2] for s in stats)/len(stats)
    print(f'FAST_STATS fast avg draft_ms={cd:.1f} verify_ms={cv:.1f}')
print('FAST_CYCLE_GATE','PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
