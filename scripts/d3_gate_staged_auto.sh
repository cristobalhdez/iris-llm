#!/bin/bash
# Opt-in causal adaptive DFlash staged/batch verify selector gate (IRIS_DFLASH_STAGED_AUTO=1).
# Checks:
#  1. Greedy token identity across batch / forced-staged / auto arms on all 5 prompts (gen 128).
#  2. SEL_TRACE staged= formula oracle under auto: cycle 0 (and <3 history) batch;
#     staged iff the last 3 completed cycles all accepted<=1.
#  3. Guards: auto requires decode-exact verify config; auto ignored with forced staged;
#     auto ignored without IRIS_DFLASH_SPEC; STAGED_AUTO_SUMMARY emitted under auto.
set -euo pipefail
cd "$(dirname "$0")/.."
D=logs/staged_auto; rm -rf "$D"; mkdir -p "$D"
SCRUB=(-u IRIS_DFLASH -u IRIS_DFLASH_SPEC -u IRIS_DFLASH_PMIN -u IRIS_DFLASH_SPEC_NMAX -u IRIS_SPEC_FORCE_ROUNDS \
  -u IRIS_DFLASH_STAGED_VERIFY -u IRIS_DFLASH_STAGED_AUTO -u IRIS_DFLASH_SPEC_TRACE -u IRIS_D3_PERF_ASSERT \
  -u IRIS_D3_DUMP_KV -u IRIS_D3_MULTI_FILE -u IRIS_D3_MULTI_GEN -u IRIS_REF_ATTN -u IRIS_REF_DECODE_ATTN \
  -u IRIS_NO_DFLASH_SPEC -u IRIS_NO_DFLASH_BLOCK -u IRIS_PROFILE -u IRIS_DUMP_DECODE_LOGITS)

run_arm() { # tag tokens gen extra_env...
  local tag=$1 toks=$2 gen=$3; shift 3
  env "${SCRUB[@]}" IRIS_DFLASH=1 IRIS_DFLASH_SPEC=1 IRIS_DFLASH_SPEC_NMAX=4 "$@" \
    ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$toks" --gen "$gen" --ignore-eos 1 \
    >"$D/${tag}.out" 2>"$D/${tag}.err"
}

# ---- 1) token identity across arms on all 5 prompts (gen 128) ----
LINE=1
IDENT=1
while [ $LINE -le 5 ]; do
  T=$(sed -n "${LINE}p" logs/d3_multi5_tokens.txt)
  run_arm "p${LINE}_batch" "$T" 128
  run_arm "p${LINE}_staged" "$T" 128 IRIS_DFLASH_STAGED_VERIFY=1
  run_arm "p${LINE}_auto" "$T" 128 IRIS_DFLASH_STAGED_AUTO=1
  LINE=$((LINE+1))
done

# ---- 2) SEL_TRACE formula oracle under auto (gen 64, line 1) ----
T1=$(sed -n "1p" logs/d3_multi5_tokens.txt)
run_arm "oracle_auto" "$T1" 64 IRIS_DFLASH_STAGED_AUTO=1 IRIS_DFLASH_SPEC_TRACE=1
# same prompt forced-staged with trace: staged must be 1 on every cycle
run_arm "oracle_staged" "$T1" 64 IRIS_DFLASH_STAGED_VERIFY=1 IRIS_DFLASH_SPEC_TRACE=1
# same prompt batch with trace: staged must be 0 on every cycle
run_arm "oracle_batch" "$T1" 64 IRIS_DFLASH_SPEC_TRACE=1

# ---- 3) guards (short gens) ----
set +e
run_arm "guard_ref" "2" 8 IRIS_REF_ATTN=1 IRIS_DFLASH_STAGED_AUTO=1
GUARD_REF_RC=$?
run_arm "guard_forced" "2" 8 IRIS_DFLASH_STAGED_VERIFY=1 IRIS_DFLASH_STAGED_AUTO=1
env "${SCRUB[@]}" IRIS_DFLASH=1 IRIS_DFLASH_STAGED_AUTO=1 \
  ./build/iris-run --model models/iris/nemotron-q4.iris --tokens 2 --gen 8 --ignore-eos 1 \
  >"$D/guard_nospec.out" 2>"$D/guard_nospec.err"
set -e

.venv/bin/python - <<'PY'
import os,re,sys
D='logs/staged_auto'; ok=True
def toks(p):
    for l in open(p):
        m=re.match(r'^generated \d+ tokens .*?: (.*)$',l)
        if m: return m.group(1).split()
    return None
def traces(p):
    xs=[]
    for l in open(p):
        if l.startswith('SEL_TRACE '):
            xs.append({k:float(v) for k,v in re.findall(r'(\w+)=([-0-9.]+)',l)})
    return xs
# 1) identity across arms
for i in range(1,6):
    b=toks(f'{D}/p{i}_batch.out'); s=toks(f'{D}/p{i}_staged.out'); a=toks(f'{D}/p{i}_auto.out')
    g=(b is not None and b==s and s==a and len(a)==128)
    ok=ok and g
    print(f'STAUTO_IDENT_p{i} {"PASS" if g else "FAIL"} n={len(b) if b else 0} eq_bs={b==s} eq_ba={b==a}')
    # auto summary present
    e=open(f'{D}/p{i}_auto.err').read()
    sm=re.search(r'STAGED_AUTO_SUMMARY cycles=(\d+) staged=(\d+) batch=(\d+)',e)
    g2=(sm is not None and int(sm.group(2))+int(sm.group(3))==int(sm.group(1)))
    ok=ok and g2
    print(f'STAUTO_SUMMARY_p{i} {"PASS" if g2 else "FAIL"} '+ (sm.group(0) if sm else 'missing'))
# 2) formula oracle
def oracle(tag,expect_all=None):
    global ok
    xs=traces(f'{D}/{tag}.err'); t=toks(f'{D}/{tag}.out')
    g=len(xs)>0 and t is not None
    if g:
        acc=[int(x['accepted']) for x in xs]
        for j,x in enumerate(xs):
            want = 1 if (j>=3 and acc[j-1]<=1 and acc[j-2]<=1 and acc[j-3]<=1) else 0
            if expect_all is not None: want=expect_all
            if int(x['staged'])!=want: g=False; break
        if expect_all is None and int(xs[0]['staged'])!=0: g=False
        # staged tokens must equal batch tokens (verify mode must not change output)
    ok=ok and g
    print(f'STAUTO_ORACLE_{tag} {"PASS" if g else "FAIL"} cycles={len(xs)}')
oracle('oracle_auto')
oracle('oracle_staged',expect_all=1)
oracle('oracle_batch',expect_all=0)
g=(toks(f'{D}/oracle_auto.out')==toks(f'{D}/oracle_batch.out')==toks(f'{D}/oracle_staged.out'))
ok=ok and g; print(f'STAUTO_ORACLE_TOKEN_EQ {"PASS" if g else "FAIL"}')
# 3) guards
def err(p): return open(f'{D}/{p}.err').read()
g=(os.system('true')==0)
gr=err('guard_ref')
g=('IRIS_DFLASH_STAGED_AUTO requires decode-exact verify config' in gr)
ok=ok and g; print(f'STAUTO_GUARD_REF {"PASS" if g else "FAIL"} rc={open(f"{D}/guard_ref_rc").read().strip() if os.path.exists(f"{D}/guard_ref_rc") else "n/a"}')
gf=err('guard_forced')
g=('IRIS_DFLASH_STAGED_AUTO ignored with explicit IRIS_DFLASH_STAGED_VERIFY=1' in gf
   and re.search(r'^STAGED_VERIFY=1$', gf, re.M) is not None
   and re.search(r'^STAGED_AUTO=1$', gf, re.M) is None)
ok=ok and g; print(f'STAUTO_GUARD_FORCED {"PASS" if g else "FAIL"}')
gn=err('guard_nospec')
g=('IRIS_DFLASH_STAGED_AUTO ignored without IRIS_DFLASH_SPEC' in gn
   and re.search(r'^STAGED_AUTO=1$', gn, re.M) is None)
ok=ok and g; print(f'STAUTO_GUARD_NOSPEC {"PASS" if g else "FAIL"}')
# forced arm output identical to plain forced staged arm (p1_staged) is covered by identity;
# guard_forced vs guard_nospec spec-on check: forced arm must have run spec (STAGED_VERIFY=1 banner) - covered above.
print('STAGED_AUTO_GATE','PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
