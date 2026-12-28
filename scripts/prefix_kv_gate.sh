#!/usr/bin/env bash
# Phase6-A gate (task t_2714e7ca): Prefix-KV reuse core + reset_kv_state() +
# draft KV invalidation. Contract: single-request, exact-token, position-stable
# prefix-KV reuse. Bit-exactness tolerance is 0 (bitdiff must be 0 everywhere).
# Verifies:
#   1. Exact-prefix hit matches full cold prefill logits/KV bit-exact.
#   2. Partial-prefix divergence matches full cold prefill logits; target KV
#      full-equal; draft KV fully invalidated on the diverged prefix.
#   3. Complete divergence (lcp=0) and reset_kv_state() match full cold prefill;
#      reset clears all four KV vector families (target K/V + draft K/V) and
#      cached token history.
#   4. Sliding-window (>512 tokens) prefix hit remains exact (slots never
#      compacted; KV full-equal at absolute positions).
#   5. Draft KV invalidation on divergence is exact (prefix zeroed, newly
#      computed suffix bit-equal to cold prefill).
# Also verifies layers 0..23 own KV and 24..41 alias via kv_src (no duplicate
# storage), and that the default CLI path (no --prefix-reuse) is bit-exact with
# the cold prefill reference (and with --prefix-reuse on an empty fresh cache).
# Requires build/iris-run + models/iris/nemotron-q4.iris (+ dflash-q8.iris).
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags so every arm runs the default kernel config,
# except IRIS_READBACK_CACHED which is preserved when explicitly set by the
# caller so the opt-in readback gate can run this script with the flag enabled.
while IFS= read -r v; do [ "$v" = IRIS_READBACK_CACHED ] && continue; [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

MODE=${1:-all}
BASE="$WS/logs/prefix_kv_gate"
rm -rf "$BASE"
mkdir -p "$BASE"

TOK768=$(seq 0 767 | awk '{printf "%s%d", (NR>1?",":""), 100+($1*37)%2000}')
TOK128=$(seq 0 127 | awk '{printf "%s%d", (NR>1?",":""), 100+($1*37)%2000}')

if [ "$MODE" = all ] || [ "$MODE" = harness ]; then
  env IRIS_DFLASH=1 IRIS_PREFIX_GATE_DIR="$BASE" \
    ./build/iris-run --model models/iris/nemotron-q4.iris \
    --tokens "$TOK768" --max-seq 8192 \
    >"$BASE/harness.stdout" 2>"$BASE/harness.stderr"
  RC_HARNESS=$?
  echo "arm=harness rc=$RC_HARNESS"
else
  RC_HARNESS=99
fi

if [ "$MODE" = all ] || [ "$MODE" = cli ]; then
  env -u IRIS_DFLASH \
    ./build/iris-run --model models/iris/nemotron-q4.iris \
    --tokens "$TOK128" --logits-out "$BASE/default.logits" --max-seq 8192 \
    >"$BASE/default.stdout" 2>"$BASE/default.stderr"
  RC_DEFAULT=$?
  echo "arm=default rc=$RC_DEFAULT"
  env -u IRIS_DFLASH \
    ./build/iris-run --model models/iris/nemotron-q4.iris \
    --tokens "$TOK128" --prefix-reuse --logits-out "$BASE/prefixflag.logits" --max-seq 8192 \
    >"$BASE/prefixflag.stdout" 2>"$BASE/prefixflag.stderr"
  RC_PREFIXFLAG=$?
  echo "arm=prefixflag rc=$RC_PREFIXFLAG"
else
  RC_DEFAULT=99
  RC_PREFIXFLAG=99
fi

.venv/bin/python - "$BASE" "$RC_HARNESS" "$RC_DEFAULT" "$RC_PREFIXFLAG" <<'PY'
import os, re, sys
import numpy as np

base, rc_harness, rc_default, rc_prefixflag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
V = 262144
ok = True


def fail(msg):
    global ok
    print("FAIL", msg)
    ok = False


def rd(p):
    return np.fromfile(p, np.uint32)


def read_text(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def check_common(tag, path, rc, expect_dflash=False):
    global ok
    txt = read_text(path)
    bad = [l for l in txt.splitlines() if "FAIL" in l or ("selftest (" in l and "PASS" not in l)]
    if bad:
        fail(f"{tag} SELFTEST/FAIL lines: {bad[:3]}")
    if rc != 0:
        fail(f"{tag} rc={rc}")
    if "using Vulkan device: AMD Radeon 780M Graphics (RADV PHOENIX)" not in txt:
        fail(f"{tag} unexpected device line")
    if "error" in txt.lower() and "ERROR: " in txt:
        fail(f"{tag} runtime error in stderr")
    if expect_dflash and "draft_loaded=1" not in txt:
        fail(f"{tag} draft model not loaded")
    return txt


def cmp_logits(tag, a, b, expected_rows):
    pa, pb = os.path.join(base, a + ".logits"), os.path.join(base, b + ".logits")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        fail(f"{tag} missing {(a, b)}")
        return
    x, y = rd(pa), rd(pb)
    if x.size == 0 or x.shape != y.shape:
        fail(f"{tag} shape {x.shape} vs {y.shape}")
        return
    if x.size != expected_rows * V:
        fail(f"{tag} rows {x.size / V} != {expected_rows}")
        return
    bit = int((x != y).sum())
    md = float(np.max(np.abs(x.view(np.float32) - y.view(np.float32)))) if bit else 0.0
    print(f"LOGITS {tag} rows={expected_rows} bitdiff={bit}/{x.size} maxdiff={md:.3g} tol=0 {'PASS' if bit == 0 else 'FAIL'}")
    if bit != 0:
        ok = False


def kv_files(d, prefix=None):
    if not os.path.isdir(d):
        return None
    return sorted(n for n in os.listdir(d) if prefix is None or n.startswith(prefix))


def cmp_kv(tag, da, db, prefix, npos):
    pa, pb = os.path.join(base, da), os.path.join(base, db)
    fa, fb = kv_files(pa, prefix), kv_files(pb, prefix)
    if fa is None or fb is None or fa != fb or not fa:
        fail(f"{tag} files diff n={0 if fa is None else len(fa)}/{0 if fb is None else len(fb)}")
        return
    bit = tot = 0
    for n in fa:
        x = np.fromfile(os.path.join(pa, n), np.uint16)
        y = np.fromfile(os.path.join(pb, n), np.uint16)
        if x.shape != y.shape:
            fail(f"{tag} shape {n}: {x.shape} vs {y.shape}")
            continue
        bit += int((x != y).sum())
        tot += x.size
    print(f"KV {tag} files={len(fa)} npos={npos} bitdiff={bit}/{tot} tol=0 {'PASS' if bit == 0 and tot > 0 else 'FAIL'}")
    if not (bit == 0 and tot > 0):
        ok = False


def check_draft_invalidation(tag, reused_dir, cold_dir, npos, prefix_pos):
    pa, pb = os.path.join(base, reused_dir), os.path.join(base, cold_dir)
    fa, fb = kv_files(pa, "draft_kv_"), kv_files(pb, "draft_kv_")
    if fa is None or fb is None or fa != fb or not fa:
        fail(f"{tag} draft files missing/diff")
        return
    nz_pre = nz_suf = tot_pre = tot_suf = 0
    for n in fa:
        x = np.fromfile(os.path.join(pa, n), np.uint16)
        y = np.fromfile(os.path.join(pb, n), np.uint16)
        if x.shape != y.shape or x.size == 0 or x.size % npos != 0:
            fail(f"{tag} shape {n} {x.shape} vs {y.shape}")
            continue
        per = x.size // npos
        cut = prefix_pos * per
        pre = x[:cut]
        nz_pre += int((pre != 0).sum())
        tot_pre += pre.size
        nz_suf += int((x[cut:] != y[cut:]).sum())
        tot_suf += x[cut:].size
    good = (nz_pre == 0 and nz_suf == 0 and tot_pre > 0 and tot_suf > 0)
    print(f"DRAFT_INVALIDATION {tag} prefix_zero={nz_pre}/{tot_pre} suffix_bitdiff={nz_suf}/{tot_suf} "
          f"tol=0 {'PASS' if good else 'FAIL'}")
    if not good:
        ok = False


def check_zero_kv(tag, d):
    files = kv_files(os.path.join(base, d))
    if not files:
        fail(f"{tag} missing dir {d}")
        return
    nz = tot = 0
    for n in files:
        x = np.fromfile(os.path.join(base, d, n), np.uint16)
        nz += int((x != 0).sum())
        tot += x.size
    good = (nz == 0 and tot > 0)
    print(f"ZERO_KV {tag} files={len(files)} nonzero={nz}/{tot} {'PASS' if good else 'FAIL'}")
    if not good:
        ok = False


def check_kv_families(d, want_target_layers=24, want_draft_layers=None):
    files = kv_files(os.path.join(base, d))
    if not files:
        fail(f"KV layout {d} missing")
        return
    tl = sorted(int(n[len("tgt_kv_k"):-len(".bin")]) for n in files if n.startswith("tgt_kv_k"))
    tv = sorted(int(n[len("tgt_kv_v"):-len(".bin")]) for n in files if n.startswith("tgt_kv_v"))
    dk = sorted(int(n[len("draft_kv_k"):-len(".bin")]) for n in files if n.startswith("draft_kv_k"))
    dv = sorted(int(n[len("draft_kv_v"):-len(".bin")]) for n in files if n.startswith("draft_kv_v"))
    good = (len(tl) == want_target_layers and tl == tv and tl == list(range(want_target_layers)) and
            len(dk) == len(dv) and len(dk) > 0)
    if want_draft_layers is not None:
        good = good and len(dk) == want_draft_layers
    print(f"KV_FAMILIES {d} target_layers={len(tl)} draft_layers={len(dk)} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        ok = False


# ---- harness run ----
if rc_harness != 99:
    txt = check_common("harness", os.path.join(base, "harness.stderr"), rc_harness, expect_dflash=True)
    if "PREFIX_GATE_DONE" not in read_text(os.path.join(base, "harness.stdout")):
        fail("harness PREFIX_GATE_DONE missing")
    m = re.search(r"PREFIX_KV_LAYOUT layers=(\d+) own_layers=(\d+) alias_layers=(\d+) kv_vectors=(\d+) "
                  r"first_shared=(\d+) draft_loaded=(\d)", txt)
    if not m:
        fail("PREFIX_KV_LAYOUT missing")
    else:
        layers, own, alias, kvv, fshared, dload = map(int, m.groups())
        good = (layers == 42 and own == 24 and alias == 18 and kvv == 24 and fshared == 24 and dload == 1)
        print(f"KV_LAYOUT layers={layers} own={own} alias={alias} kv_vectors={kvv} first_shared={fshared} "
              f"draft_loaded={dload} {'PASS' if good else 'FAIL'}")
        if not good:
            ok = False

    plans = {}
    for line in txt.splitlines():
        mm = re.match(r"PREFIX_PLAN tag=(\S+) warm=(\d+) full=(\d+) prev_valid=(-?\d+) reuse_pos=(-?\d+) "
                      r"divergence=(\d) draft_kv_reset=(\d) exact_hit=(\d)", line)
        if mm:
            plans[mm.group(1)] = dict(zip(
                ("warm", "full", "prev_valid", "reuse_pos", "divergence", "draft_kv_reset", "exact_hit"),
                map(int, mm.groups()[1:])))
    expect_plans = {
        "s1_reuse": dict(warm=64, full=128, prev_valid=64, reuse_pos=64, divergence=0, draft_kv_reset=0, exact_hit=0),
        "s1_exact_repeat": dict(warm=128, full=128, prev_valid=128, reuse_pos=128, divergence=0, draft_kv_reset=0, exact_hit=1),
        "s2_reuse": dict(warm=96, full=128, prev_valid=96, reuse_pos=48, divergence=1, draft_kv_reset=1, exact_hit=0),
        "s3_reuse": dict(warm=64, full=64, prev_valid=64, reuse_pos=0, divergence=1, draft_kv_reset=1, exact_hit=0),
        "s4_reuse": dict(warm=640, full=768, prev_valid=640, reuse_pos=640, divergence=0, draft_kv_reset=0, exact_hit=0),
        "s4_exact_repeat": dict(warm=768, full=768, prev_valid=768, reuse_pos=768, divergence=0, draft_kv_reset=0, exact_hit=1),
        "s5_reuse": dict(warm=160, full=192, prev_valid=160, reuse_pos=112, divergence=1, draft_kv_reset=1, exact_hit=0),
    }
    for tag, want in expect_plans.items():
        got = plans.get(tag)
        good = got == want
        print(f"PLAN {tag} got={got} {'PASS' if good else 'FAIL want=' + str(want)}")
        if not good:
            ok = False

    mr = re.search(r"PREFIX_RESET history_len=(\d+) kv_vectors=(\d+) draft_vectors=(\d+)", txt)
    if not mr:
        fail("PREFIX_RESET line missing")
    else:
        hist, kvv, draftv = map(int, mr.groups())
        good = (hist == 0 and kvv == 24 and draftv == 5)
        print(f"RESET history_len={hist} kv_vectors={kvv} draft_vectors={draftv} {'PASS' if good else 'FAIL'}")
        if not good:
            ok = False

    # 1) Exact-prefix hit: logits + full KV (target+draft) bit-exact vs cold.
    cmp_logits("S1 exact-prefix hit", "s1_cold", "s1_reuse", 64)
    cmp_kv("S1 exact-prefix kv target", "s1_cold_kv", "s1_reuse_kv", "tgt_kv_", 128)
    cmp_kv("S1 exact-prefix kv draft", "s1_cold_kv", "s1_reuse_kv", "draft_kv_", 128)
    check_kv_families("s1_reuse_kv", 24, 5)

    # 2) Partial-prefix divergence: logits + target KV full; draft invalidation.
    cmp_logits("S2 partial-prefix divergence", "s2_cold", "s2_reuse", 80)
    cmp_kv("S2 partial-divergence target kv", "s2_cold_kv", "s2_reuse_kv", "tgt_kv_", 128)
    check_draft_invalidation("S2 partial-divergence dtype", "s2_reuse_kv", "s2_cold_kv", 128, 48)

    # 3) Complete divergence + reset_kv_state().
    cmp_logits("S3 complete divergence", "s3_cold", "s3_reuse", 64)
    cmp_kv("S3 complete divergence kv", "s3_cold_kv", "s3_reuse_kv", None, 64)
    cmp_logits("S3 reset_kv_state", "s3_cold", "s3_reset", 64)
    cmp_kv("S3 reset_kv_state kv", "s3_cold_kv", "s3_reset_kv", None, 64)
    check_zero_kv("S3 reset clears all KV", "s3_reset_zero_kv")
    check_kv_families("s3_reset_zero_kv", 24, 5)

    # 4) Sliding-window (>512 tokens) prefix hit exact; no slot compaction.
    cmp_logits("S4 sliding-window prefix hit", "s4_cold", "s4_reuse", 128)
    cmp_kv("S4 sliding-window target kv full", "s4_cold_kv", "s4_reuse_kv", "tgt_kv_", 768)
    cmp_kv("S4 sliding-window draft kv full", "s4_cold_kv", "s4_reuse_kv", "draft_kv_", 768)

    # 5) Draft KV invalidation on divergence exact.
    cmp_logits("S5 divergence", "s5_cold", "s5_reuse", 80)
    cmp_kv("S5 divergence target kv", "s5_cold_kv", "s5_reuse_kv", "tgt_kv_", 192)
    check_draft_invalidation("S5 divergence dtype", "s5_reuse_kv", "s5_cold_kv", 192, 112)

# ---- default CLI path untouched + opt-in fresh-cache path ----
if rc_default != 99:
    d_txt = check_common("default_cli", os.path.join(base, "default.stderr"), rc_default)
    p_txt = check_common("prefix_cli", os.path.join(base, "prefixflag.stderr"), rc_prefixflag)
    if "PREFIX_REUSE=1 requested" in d_txt:
        fail("default CLI unexpectedly printed PREFIX_REUSE=1")
    if "PREFIX_REUSE=1 requested" not in p_txt:
        fail("--prefix-reuse did not activate")
    mp = re.search(r"PREFIX_REUSE_PLAN pos0=0 tokens=128 prev_valid=0 reuse_pos=0 divergence=0 "
                   r"draft_kv_reset=0 exact_hit=0", p_txt)
    if not mp:
        fail("--prefix-reuse fresh-cache plan mismatch")
    pa = os.path.join(base, "default.logits")
    pb = os.path.join(base, "prefixflag.logits")
    pc = os.path.join(base, "s1_cold.logits")
    if not (os.path.exists(pa) and os.path.exists(pb) and os.path.exists(pc)):
        fail("default/prefixflag logits missing")
    else:
        x, y = rd(pa), rd(pb)
        ref = rd(pc)
        if x.shape != y.shape or x.size != 128 * V:
            fail(f"default CLI logits shape {x.shape} vs {y.shape}")
        else:
            bit_ab = int((x != y).sum())
            sub = x.reshape(-1, V)[64:128].reshape(-1)
            bit_ref = int((sub != ref).sum())
            good = (bit_ab == 0 and bit_ref == 0)
            print(f"DEFAULT_CLI default-vs-prefix-flag bitdiff={bit_ab}/{x.size} "
                  f"default-rows64:128-vs-cold bitdiff={bit_ref}/{ref.size} tol=0 {'PASS' if good else 'FAIL'}")
            if not good:
                ok = False

print("PREFIX_KV_GATE_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
