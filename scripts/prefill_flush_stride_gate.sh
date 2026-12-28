#!/usr/bin/env bash
# Bit-exactness gate for IRIS_PREFILL_FLUSH_STRIDE (task t_113a566d):
# stride=1 (legacy per-layer flush) vs stride=42 (one flush per chunk) on
# prefill logits + KV at T=65 and T=512.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
mkdir -p logs/pfs_1 logs/pfs_42

for T in 65 512; do
  TOK=$(.venv/bin/python -c "print(','.join(str(100+(i*37)%2000) for i in range($T)))")
  for S in 1 42; do
    D="$WS/logs/pfs_$S"
    mkdir -p "$D/kv_$T"
    IRIS_PREFILL_FLUSH_STRIDE=$S IRIS_D3_DUMP_KV="$D/kv_$T" \
      ./build/iris-run --model models/iris/nemotron-q4.iris --tokens "$TOK" \
      --logits-out "$D/logits_$T.bin" --gen 1 --ignore-eos 1 --temp 0 --repeat-penalty 1 \
      >"$D/run_$T.stdout" 2>"$D/run_$T.stderr"
    echo "arm=stride$S T=$T rc=$?"
  done
done

.venv/bin/python - <<'PY'
import os, numpy as np
ok = True
for T in (65, 512):
    la = f"logs/pfs_1/logits_{T}.bin"; lb = f"logs/pfs_42/logits_{T}.bin"
    x = np.fromfile(la, np.float32).view(np.uint32); y = np.fromfile(lb, np.float32).view(np.uint32)
    if x.shape != y.shape or x.size == 0:
        print(f"LOGITS_SHAPE T={T} {x.shape} vs {y.shape}"); ok = False
    else:
        bit = int((x != y).sum())
        print(f"LOGITS T={T} bitdiff={bit}/{x.size} maxdiff={float(np.max(np.abs(x.view(np.float32)-y.view(np.float32)))):.3g} {'PASS' if bit==0 else 'FAIL'}")
        ok = ok and bit == 0
    da, db = f"logs/pfs_1/kv_{T}", f"logs/pfs_42/kv_{T}"
    fa, fb = sorted(os.listdir(da)), sorted(os.listdir(db))
    if fa != fb or not fa:
        print(f"KV_FILES T={T} diff={sorted(set(fa)^set(fb))[:4]} n1={len(fa)} n2={len(fb)}"); ok = False; continue
    bit = tot = 0
    for n in fa:
        u = np.fromfile(os.path.join(da, n), np.uint16); v = np.fromfile(os.path.join(db, n), np.uint16)
        if u.shape != v.shape:
            print(f"KV_SHAPE T={T} {n}"); ok = False; continue
        bit += int((u != v).sum()); tot += u.size
    print(f"KV T={T} files={len(fa)} bitdiff={bit}/{tot} {'PASS' if bit==0 and tot>0 else 'FAIL'}")
    ok = ok and bit == 0 and tot > 0
print("PREFILL_FLUSH_STRIDE_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
