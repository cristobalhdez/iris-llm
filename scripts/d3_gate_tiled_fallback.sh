#!/bin/bash
# D3b hybrid-Q4 gate: default (pre-promo rowmajor) / hybrid (USE_Q4_TILED=1) / forced fallback / NO_Q4_TILED rowmajor.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE_ENV=(IRIS_D3_PREGATE_DIR= IRIS_DFLASH= IRIS_DFLASH_SPEC= IRIS_DFLASH_PMIN= IRIS_DFLASH_SPEC_NMAX= IRIS_SPEC_FORCE_ROUNDS= IRIS_DFLASH_STAGED_VERIFY= IRIS_DFLASH_STAGED_AUTO= IRIS_DFLASH_FAST_CYCLE= IRIS_DFLASH_SPEC_TRACE= IRIS_D3_DUMP_KV= IRIS_D3_MULTI_FILE= IRIS_D3_MULTI_GEN= IRIS_REF_ATTN= IRIS_REF_DECODE_ATTN= IRIS_PROFILE= IRIS_DUMP_DECODE_LOGITS= IRIS_NO_Q4_TILED= IRIS_NO_Q4_WMMA= IRIS_NO_Q4_TBATCH= IRIS_NO_Q8_TBATCH= IRIS_NO_WMMA= IRIS_NO_VERIFY_DECODE_ATTN= IRIS_NO_DFLASH_BLOCK= IRIS_NO_DFLASH_SPEC= IRIS_USE_Q4_TBATCH= IRIS_USE_WMMA16_PREFETCH= IRIS_USE_WMMA16_BN128= IRIS_TILED_Q4_FORCE_BASE= IRIS_TILED_Q4_FORCE_PF= IRIS_TILED_Q4_FORCE_FALLBACK= IRIS_D3_PERF_ASSERT= IRIS_USE_Q4_TILED= IRIS_Q4_GENERIC_TILED= IRIS_NO_Q4_BM64= IRIS_NO_Q4_SIDE= IRIS_USE_Q4_PREFILL_BN128= IRIS_FUSE_NORM_ADD= IRIS_PREFILL_FLUSH_STRIDE= IRIS_FAST= IRIS_NO_FAST=)
normalize() { for kv in "${BASE_ENV[@]}"; do export "$kv"; done; }
TOK="2,100,200,300,400,500,600,700,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700,17,33,64,65,128,256,512,1024,2,100,200,300,400,500,600,700"
CHAT=$(cat logs/d3_chat_tokens.txt)
for arm in default hybrid fallback row; do rm -rf logs/d3_tf_$arm; mkdir -p logs/d3_tf_$arm; done
run_arm() {
  local arm=$1 extra=$2 dir=logs/d3_tf_$1
  normalize; local e=()
  case "$extra" in
    hybrid) e+=(IRIS_USE_Q4_TILED=1);; # explicit no-op post-promotion
    fallback) e+=(IRIS_TILED_Q4_FORCE_FALLBACK=1);;
    row) e+=(IRIS_NO_Q4_TILED=1);;
    default) :;;
  esac
  env IRIS_D3_PREGATE_DIR="$dir" "${e[@]}" ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$TOK" --gen 1 --ignore-eos 1 >logs/tf_${arm}_pre.out 2>logs/tf_${arm}_pre.err
  env "${e[@]}" ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$CHAT" --gen 24 --ignore-eos 1 >logs/tf_${arm}_chat.out 2>logs/tf_${arm}_chat.err
  env "${e[@]}" ./build/iris-run --model models/iris/nemotron-q4.iris --tokens 2 --gen 4 --ignore-eos 1 >logs/tf_${arm}_t1.out 2>logs/tf_${arm}_t1.err
}
run_arm default default
run_arm hybrid hybrid
run_arm fallback fallback
run_arm row row
.venv/bin/python - <<'PY'
import numpy as np, os, re, sys
ok=True
def toks(p):
    m=re.search(r':(.*)$',open(p).read().strip()); return m.group(1).strip() if m else ''
def readnewline(p): return open(p).read()
arms=['default','hybrid','fallback','row']
# per-arm logs
for arm in arms:
    pre=readnewline(f'logs/tf_{arm}_pre.err'); chat=readnewline(f'logs/tf_{arm}_chat.err')
    d=f'logs/d3_tf_{arm}'
    for T in [2,5,8,17,33,64,65,128]:
        b=np.fromfile(f'{d}/batch_{T}.logits',dtype=np.float32); s=np.fromfile(f'{d}/seq_{T}.logits',dtype=np.float32)
        mlog=float(np.abs(b-s).max()); kvbit=0
        for l in range(42):
            for kv in ['k','v']:
                pb=f'{d}/batch_{T}/tgt_kv_{kv}{l}.bin'; ps=f'{d}/seq_{T}/tgt_kv_{kv}{l}.bin'
                if os.path.exists(pb) and os.path.exists(ps):
                    x=np.fromfile(pb,dtype=np.uint16); y=np.fromfile(ps,dtype=np.uint16)
                    if x.size: kvbit+=int((x!=y).sum())
        strict = T in (2,5,8)
        good=(mlog==0.0 and kvbit==0) if strict else True
        ok=ok and good
        print(f'TF_PREGATE {arm} T={T} logit_maxdiff={mlog:g} kv_bitdiff={kvbit} {"PASS" if good else "FAIL"}' + ('' if strict else ' INFO'))
    def counters(txt):
        lines=re.findall(r'q4 counters .*',txt)
        if not lines: return None
        d=dict((k,int(v)) for k,v in re.findall(r'(\w+)=(\d+)',lines[-1]))
        return d if d.get('counters_version')==2 else None
    cp=counters(pre); cc=counters(chat)
    good=cp is not None and cc is not None
    zero_tiled=lambda d: all(d.get(k,0)==0 for k in ['tiled_scalar','tiled_bm64','tiled_base','tiled_pf','tiled_bm128','tiled_embed'])
    lay=re.search(r'q4 layout q4_buffers=(\d+) tiled=(\d+) tiled_down=(\d+) tiled_o=(\d+) (?:tiled_generic=\d+ )?coherent=(\d+) crc=([0-9a-f]+)',pre)
    good=good and lay is not None
    if lay and cp and cc:
        qb,nt,nd,no,coh,crc=int(lay.group(1)),int(lay.group(2)),int(lay.group(3)),int(lay.group(4)),int(lay.group(5)),lay.group(6)
        if arm in ('hybrid','default'):
            good = good and qb==339 and nt==84 and nd==42 and no==42 and coh==84
            good = good and 'q4 tiled selftest PASS scalar / PASS BM128 / PASS wmma16-base / PASS wmma16-pf / PASS embed' in pre
            good = good and cp.get('tiled_pf',0)>0 and cp.get('rowmajor_base',0)>0 and cp.get('tiled_bm64',0)>0 and cp.get('rowmajor_bm64',0)>0
            good = good and cc.get('tiled_scalar',0)>0 and cc.get('tiled_bm64',0)>0 and cc.get('rowmajor_scalar',0)>0 and cc.get('rowmajor_bm64',0)>0 and cc.get('rowmajor_embed',0)>0
            good = good and cc.get('tiled_bm128',0)==0 and cc.get('rowmajor_bm128',0)==0
        elif arm=='fallback':
            good = good and nt==84 and nd==42 and no==42 and 'q4 rewrite done buffers=84' in pre
            good = good and 'q4 rewrite counters reset ok' in pre and 'q4 tiled buffers after=0' in pre
            good = good and zero_tiled(cp) and zero_tiled(cc)
            good = good and cp.get('rowmajor_base',0)>0 and cp.get('rowmajor_bm64',0)>0
            good = good and cc.get('rowmajor_scalar',0)>0 and cc.get('rowmajor_bm64',0)>0 and cc.get('rowmajor_embed',0)>0
        elif arm=='row':
            good = good and qb==339 and nt==0 and nd==0 and no==0
            good = good and 'q4 tiled selftest PASS' not in pre
            good = good and zero_tiled(cp) and zero_tiled(cc)
            good = good and cp.get('rowmajor_base',0)>0 and cp.get('rowmajor_bm64',0)>0
            good = good and cc.get('rowmajor_scalar',0)>0 and cc.get('rowmajor_bm64',0)>0 and cc.get('rowmajor_embed',0)>0
    ok=ok and good; print(f'TF_LOG {arm}: {"PASS" if good else "FAIL"}')
# cross-arm equivalence vs hybrid
for arm in ['default','fallback','row']:
    for T in [2,5,8,17,33,64,65,128]:
        a=np.fromfile(f'logs/d3_tf_hybrid/batch_{T}.logits',dtype=np.float32)
        b=np.fromfile(f'logs/d3_tf_{arm}/batch_{T}.logits',dtype=np.float32)
        md=float(np.abs(a-b).max()); kvbit=0
        for l in range(42):
            for kv in ['k','v']:
                pa=f'logs/d3_tf_hybrid/batch_{T}/tgt_kv_{kv}{l}.bin'; pb=f'logs/d3_tf_{arm}/batch_{T}/tgt_kv_{kv}{l}.bin'
                if os.path.exists(pa) and os.path.exists(pb):
                    x=np.fromfile(pa,dtype=np.uint16); y=np.fromfile(pb,dtype=np.uint16)
                    if x.size: kvbit+=int((x!=y).sum())
        good=(md==0.0 and kvbit==0); ok=ok and good
        print(f'TF_EQUIV hybrid-vs-{arm} T={T} logit_maxdiff={md:g} kv_bitdiff={kvbit} {"PASS" if good else "FAIL"}')
for name in ['_chat.out','_t1.out']:
    vals=[toks(f'logs/tf_{a}{name}') for a in arms]
    good=(len(vals[0])>0 and all(v==vals[0] for v in vals)); ok=ok and good
    print(f'TF_TOKENS {name[1:-4]} default=hybrid=fallback=row: {"PASS" if good else "FAIL"}')
print('D3_TILED_FALLBACK_SUMMARY','PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
