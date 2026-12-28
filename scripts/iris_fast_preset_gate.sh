#!/usr/bin/env bash
# Wave10-A gate (task t_1a2476a8): additive IRIS_FAST=1 preset.
# Verifies:
#   1. IRIS_FAST=1 enables the approved preset and produces bit-exact logits vs
#      the equivalent explicit per-flag env (T=5 and T=129).
#   2. Explicit per-flag =0 overrides (including flush stride / verify) win over
#      IRIS_FAST=1; with all flags explicitly 0 logits match default-off bit-exact.
#   3. IRIS_NO_FAST=1 forces the preset off even when IRIS_FAST=1 is present.
# Requires build/iris-run + models/iris/nemotron-q4.iris.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)
unset IRIS_FAST IRIS_NO_FAST
unset IRIS_FA2_ONLINE_V3 IRIS_FUSE_NORM_ADD IRIS_FAST_BARRIERS IRIS_FUSE_PREATTN_QUANT
unset IRIS_FUSE_INTERLAYER IRIS_FUSE_QKV_NORM_ROPE IRIS_FUSE_POSTFF_PLE
unset IRIS_PREFILL_FLUSH_STRIDE IRIS_VERIFY_NO_LAYER_FLUSH IRIS_DFLASH_FAST_DRAFT_NORM

MODE=${1:-all}
BASE="logs/iris_fast_gate"
mkdir -p "$BASE"

gen_tok() {
  .venv/bin/python - "$1" <<'PY'
import sys
T = int(sys.argv[1])
print(",".join(str(100 + (i * 37) % 2000) for i in range(T)))
PY
}

run_arm() { # $1=arm $2=T $3=extra env assignments (string)
  local ARM=$1 T=$2 EXTRA=$3
  local D="$WS/$BASE/${ARM}_T${T}"
  rm -rf "$D"; mkdir -p "$D"
  local TOK; TOK=$(gen_tok "$T")
  env $EXTRA ./build/iris-run --model models/iris/nemotron-q4.iris \
    --tokens "$TOK" --logits-out "$D/logits.bin" --gen 1 --ignore-eos 1 \
    --temp 0 --repeat-penalty 1 --max-seq 8192 \
    >"$D/stdout" 2>"$D/stderr"
  echo "arm=$ARM T=$T rc=$? extra=[$EXTRA]"
}

EXPLICIT_ON="IRIS_FA2_ONLINE_V3=1 IRIS_FUSE_NORM_ADD=1 IRIS_FAST_BARRIERS=1 IRIS_FUSE_PREATTN_QUANT=1 IRIS_FUSE_INTERLAYER=1 IRIS_FUSE_QKV_NORM_ROPE=1 IRIS_FUSE_POSTFF_PLE=1 IRIS_PREFILL_FLUSH_STRIDE=42 IRIS_VERIFY_NO_LAYER_FLUSH=1"
EXPLICIT_ZERO="IRIS_FA2_ONLINE_V3=0 IRIS_FUSE_NORM_ADD=0 IRIS_FAST_BARRIERS=0 IRIS_FUSE_PREATTN_QUANT=0 IRIS_FUSE_INTERLAYER=0 IRIS_FUSE_QKV_NORM_ROPE=0 IRIS_FUSE_POSTFF_PLE=0 IRIS_PREFILL_FLUSH_STRIDE=1 IRIS_VERIFY_NO_LAYER_FLUSH=0"

if [ "$MODE" = all ] || [ "$MODE" = parity ]; then
  run_arm default  5   ""
  run_arm fast     5   "IRIS_FAST=1"
  run_arm explicit 5   "$EXPLICIT_ON"
  run_arm nofast   5   "IRIS_FAST=1 IRIS_NO_FAST=1"
  run_arm zero     5   "IRIS_FAST=1 $EXPLICIT_ZERO"
  run_arm mixed    5   "IRIS_FAST=1 IRIS_FUSE_NORM_ADD=0 IRIS_FA2_ONLINE_V3=0 IRIS_FAST_BARRIERS=0"
  run_arm stride   5   "IRIS_FAST=1 IRIS_PREFILL_FLUSH_STRIDE=1"
  run_arm fast     129 "IRIS_FAST=1"
  run_arm explicit 129 "$EXPLICIT_ON"
fi

.venv/bin/python - "$MODE" <<'PY'
import os, re, sys
import numpy as np
mode = sys.argv[1]
ok = True
base = "logs/iris_fast_gate"

FAST_RE = re.compile(
    r"IRIS_FAST=1 active \(fa2_online_v3=(\d) fuse_norm_add=(\d) fast_barriers=(\d) "
    r"fuse_preattn_quant=(\d) fuse_interlayer=(\d) fuse_qkv_norm_rope=(\d) "
    r"fuse_postff_ple=(\d) prefill_flush_stride=(\d+) verify_no_layer_flush=(\d)\)"
)
ACTIVE_TAGS = {
    "fa2_online_v3": "IRIS_FA2_ONLINE_V3=1 active",
    "fuse_norm_add": "IRIS_FUSE_NORM_ADD=1 active",
    "fuse_preattn_quant": "IRIS_FUSE_PREATTN_QUANT=1 active",
    "fuse_interlayer": "IRIS_FUSE_INTERLAYER=1 active",
    "fuse_qkv_norm_rope": "IRIS_FUSE_QKV_NORM_ROPE=1 active",
    "fuse_postff_ple": "IRIS_FUSE_POSTFF_PLE=1 active",
}

def read_err(arm, T):
    return open(f"{base}/{arm}_T{T}/stderr", errors="replace").read()

def check_common(arm, T):
    global ok
    d = f"{base}/{arm}_T{T}"
    if not os.path.exists(f"{d}/logits.bin"):
        print(f"RUN_FAIL {arm} T={T}: missing logits"); ok = False; return None
    e = read_err(arm, T)
    if not re.search(r"loaded \d+ weight tensors", e):
        print(f"RUN_FAIL {arm} T={T}"); ok = False
    if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in e:
        print(f"DEVICE_FAIL {arm} T={T}"); ok = False
    bad = [l for l in e.splitlines() if "FAIL" in l or ("selftest (" in l and "PASS" not in l)]
    if bad:
        print(f"SELFTEST_FAIL {arm} T={T}: {bad[:3]}"); ok = False
    return e

def parse_fast(e):
    m = FAST_RE.search(e)
    if not m:
        return None
    keys = ["fa2_online_v3", "fuse_norm_add", "fast_barriers", "fuse_preattn_quant",
            "fuse_interlayer", "fuse_qkv_norm_rope", "fuse_postff_ple",
            "prefill_flush_stride", "verify_no_layer_flush"]
    return {k: int(v) for k, v in zip(keys, m.groups())}

def expect_flags(tag, got, want):
    global ok
    if got is None:
        print(f"FAST_LINE_MISSING {tag}"); ok = False; return
    diff = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
    good = not diff
    print(f"FAST_FLAGS {tag} {got} {'PASS' if good else 'FAIL ' + str(diff)}")
    if not good: ok = False

def expect_active(tag, e, present, absent):
    global ok
    for tagname in present:
        needle = ACTIVE_TAGS[tagname]
        if needle not in e:
            print(f"ACTIVE_MISSING {tag} {tagname}"); ok = False
    for tagname in absent:
        needle = ACTIVE_TAGS[tagname]
        if needle in e:
            print(f"ACTIVE_UNEXPECTED {tag} {tagname}"); ok = False
    print(f"ACTIVE_CHECK {tag} present={present} absent={absent} PASS")
    return True

ALL_TRUE = {
    "fa2_online_v3": 1, "fuse_norm_add": 1, "fast_barriers": 1,
    "fuse_preattn_quant": 1, "fuse_interlayer": 1, "fuse_qkv_norm_rope": 1,
    "fuse_postff_ple": 1, "prefill_flush_stride": 42, "verify_no_layer_flush": 1,
}

def cmp_bits(tag, arm_a, arm_b, T):
    global ok
    pa = f"{base}/{arm_a}_T{T}/logits.bin"
    pb = f"{base}/{arm_b}_T{T}/logits.bin"
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print(f"{tag} MISSING"); ok = False; return
    x = np.fromfile(pa, np.uint32)
    y = np.fromfile(pb, np.uint32)
    if x.shape != y.shape or x.size == 0:
        print(f"{tag} SHAPE {x.shape} vs {y.shape}"); ok = False; return
    bit = int((x != y).sum())
    md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32)))) if bit else 0.0
    good = bit == 0
    print(f"{tag} bitdiff={bit}/{x.size} maxdiff={md:.3g} {'PASS' if good else 'FAIL'}")
    if not good: ok = False

if mode in ("all", "parity"):
    # --- baseline + fast + explicit (T=5 and T=129) ---
    for T in (5, 129):
        e_def = check_common("default", T) if T == 5 else None
        e_fast = check_common("fast", T)
        e_exp = check_common("explicit", T)
        ff = parse_fast(e_fast or "")
        expect_flags(f"fast_T{T}", ff, ALL_TRUE)
        expect_active(f"fast_T{T}", e_fast or "",
                      list(ACTIVE_TAGS.keys()), [])
        if e_exp is not None:
            if parse_fast(e_exp) is not None:
                print(f"UNEXPECTED_FAST_LINE explicit_T{T}"); ok = False
            expect_active(f"explicit_T{T}", e_exp,
                          list(ACTIVE_TAGS.keys()), [])
        cmp_bits(f"LOGITS fast-vs-explicit T={T}", "fast", "explicit", T)

    # --- default vs explicit-on (same kernels configured explicitly) ---
    e_def = check_common("default", 5)
    if e_def is not None:
        if parse_fast(e_def) is not None:
            print("UNEXPECTED_FAST_LINE default_T5"); ok = False
        expect_active("default_T5", e_def, [], list(ACTIVE_TAGS.keys()))

    # --- IRIS_NO_FAST=1 forces preset off ---
    e_nf = check_common("nofast", 5)
    if e_nf is not None:
        if parse_fast(e_nf) is not None:
            print("UNEXPECTED_FAST_LINE nofast_T5"); ok = False
        expect_active("nofast_T5", e_nf, [], list(ACTIVE_TAGS.keys()))
    cmp_bits("LOGITS nofast-vs-default T=5", "nofast", "default", 5)

    # --- explicit =0 overrides every preset flag; logits equal default-off ---
    e_z = check_common("zero", 5)
    ZERO_WANT = {k: 0 for k in ALL_TRUE}
    ZERO_WANT["prefill_flush_stride"] = 1  # explicit value wins over preset floor 42
    expect_flags("zero_T5", parse_fast(e_z or ""), ZERO_WANT)
    if e_z is not None:
        expect_active("zero_T5", e_z, [], list(ACTIVE_TAGS.keys()))
    cmp_bits("LOGITS zero-vs-default T=5", "zero", "default", 5)

    # --- mixed explicit =0 wins per flag, rest of preset still on ---
    e_m = check_common("mixed", 5)
    MIX_WANT = dict(ALL_TRUE)
    MIX_WANT.update({"fuse_norm_add": 0, "fa2_online_v3": 0, "fast_barriers": 0})
    expect_flags("mixed_T5", parse_fast(e_m or ""), MIX_WANT)
    if e_m is not None:
        expect_active("mixed_T5", e_m,
                      ["fuse_preattn_quant", "fuse_interlayer", "fuse_qkv_norm_rope", "fuse_postff_ple"],
                      ["fa2_online_v3", "fuse_norm_add"])
    cmp_bits("LOGITS mixed-vs-explicit T=5", "mixed", "explicit", 5)

    # --- explicit IRIS_PREFILL_FLUSH_STRIDE=1 wins + FAST_CYCLE guard keeps verify off ---
    e_s = check_common("stride", 5)
    STRIDE_WANT = dict(ALL_TRUE)
    STRIDE_WANT.update({"prefill_flush_stride": 1, "verify_no_layer_flush": 0})
    expect_flags("stride_T5", parse_fast(e_s or ""), STRIDE_WANT)

print("IRIS_FAST_PRESET_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
