#!/usr/bin/env bash
# Wave14-A durable gate (task t_b8f6c443): opt-in IRIS_DFLASH_SAMPLED=1 lossless
# Leviathan/Chen rejection sampling in iris-serve.
# Contract:
#   - IRIS_DFLASH_SAMPLED is default OFF; iris-run untouched (serve-only).
#   - With IRIS_SERVE_DFLASH=1 + IRIS_DFLASH_SAMPLED=1, temp>0 requests
#     (repeat_penalty == 1) run the exact rejection-sampled spec path:
#     d_i ~ q_i (draft dist), accept with min(1, p_i/q_i), first reject samples
#     normalize(max(0, p_i - q_i)), all-accept emits bonus from p_m. Only the
#     accepted Tacc tokens are injected and prefix_commit'ed.
#   - greedy_gpu stays false whenever sp.temp > 0.
#   - IRIS_DFLASH_SAMPLED=0/unset keeps the Wave12-A fallback: temp>0 and
#     repeat_penalty!=1 requests use the base loop (dflash_enabled=false).
#   - temp=0 greedy spec path is 100% unchanged and bit-exact in every arm.
# Checks:
#   1. temp=0 greedy output bit-exact across off / dflash / sampled arms.
#   2. IRIS_DFLASH_SAMPLED unset at temp=0.6 falls back cleanly: content
#      identical to base arm, dflash_enabled=false, spec_cycles=0; same for
#      repeat_penalty!=1 under IRIS_DFLASH_SAMPLED=1.
#   3. Sampled arm at temp=0.6: dflash_enabled=true, spec_cycles>0, server log
#      has "DFLASH_SAMPLED=1 active" and SERVE_SPEC ... sampled=1.
#   4. Statistical distribution sanity: over STAT_N fixed seeds, pairwise
#      first-token exact equality (same prefill logits + same first rng draw)
#      and two-sample chi-square + TV-distance on the token6 distribution
#      (first contested/entropic position; tokens 2..5 are forced template
#      tokens) sampled-arm vs base arm at temp=0.6.
#   5. Paired HTTP decode tok/s speedup at temperature 0.6 (sampled vs base).
#   6. serve_dflash_gate.sh and d3_text_spec_gate.sh PASS.
# Requires build/iris-run + build/iris-serve, models/iris/nemotron-q4.iris
# (+ dflash-q8.iris), models/src/[...]/tokenizer.json and .venv.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags so every arm is deterministic and explicit.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

MODE=${1:-all}        # all | http | gates
STAT_N=${STAT_N:-60}  # seeds for the statistical distribution check (override for heavier runs)
SPEED_MT=${SPEED_MT:-32}
BASE="$WS/logs/serve_dflash_sampled_gate"
rm -rf "$BASE"
mkdir -p "$BASE"

MODEL=models/iris/nemotron-q4.iris
TOK=models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json
HOST=127.0.0.1
PORT=18085

if [ ! -x ./build/iris-serve ]; then echo "FAIL missing ./build/iris-serve" >&2; exit 2; fi
if [ ! -x ./build/iris-run ]; then echo "FAIL missing ./build/iris-run" >&2; exit 2; fi
if [ ! -f "$MODEL" ]; then echo "FAIL missing $MODEL" >&2; exit 2; fi
if [ ! -f "$TOK" ]; then echo "FAIL missing $TOK" >&2; exit 2; fi
case "$PORT" in 8081|8082|4100|8005|0) echo "FAIL forbidden port $PORT" >&2; exit 2;; esac

SERVE_PID=""
cleanup() {
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
    for _ in $(seq 1 50); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 0.1; done
    kill -KILL "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_server() { # tag [env assignments...]
  local tag="$1"; shift
  env "$@" ./build/iris-serve --model "$MODEL" --tokenizer "$TOK" --host "$HOST" --port "$PORT" \
      >"$BASE/server_${tag}.out" 2>"$BASE/server_${tag}.err" &
  SERVE_PID=$!
  echo "$SERVE_PID" > "$BASE/server_${tag}.pid"
  local ready=0
  for _ in $(seq 1 900); do
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then
      echo "FAIL iris-serve[$tag] exited before ready" >&2
      tail -20 "$BASE/server_${tag}.err" >&2 || true
      return 1
    fi
    if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >"$BASE/health_init_${tag}.json" 2>/dev/null; then
      ready=1; break
    fi
    sleep 0.2
  done
  if [ "$ready" != 1 ]; then
    echo "FAIL iris-serve[$tag] not healthy in time" >&2
    tail -30 "$BASE/server_${tag}.err" >&2 || true
    return 1
  fi
  echo "server_ready tag=$tag $*"
  return 0
}

stop_server() { # tag
  local tag="$1"
  local pid
  pid=$(cat "$BASE/server_${tag}.pid")
  kill -TERM "$pid" 2>/dev/null || true
  local rc=99
  for _ in $(seq 1 150); do
    if ! kill -0 "$pid" 2>/dev/null || ps -o stat= -p "$pid" 2>/dev/null | grep -q '^Z'; then
      wait "$pid"; rc=$?
      break
    fi
    sleep 0.1
  done
  if [ "$rc" = 99 ]; then
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
  echo "$rc" > "$BASE/shutdown_rc_${tag}.txt"
  echo "shutdown tag=$tag rc=$rc"
  SERVE_PID=""
}

make_prompts() {
  .venv/bin/python - "$BASE" <<'PY'
import json, sys
base = sys.argv[1]
S = ("You are a methodical, terse engineering assistant. Follow these rules carefully: answer only what is asked, never invent facts, prefer short concrete sentences, show formulas when useful, and state assumptions explicitly. "
     "Background context for every question: the system runs an Iris experimental inference engine on an AMD Radeon 780M iGPU using Vulkan compute shaders, quantized Q4 weights, prefix KV caching, and a local tokenizer. Keep answers deterministic and concise. "
     "Rule 1: read the question twice. Rule 2: prefer exact numbers over vague estimates. Rule 3: if uncertain, say so plainly. Rule 4: never use filler or marketing language. Rule 5: keep the response under two short paragraphs. "
     "Rule 6: restate the final answer in one sentence when helpful. Rule 7: respect units and rounding rules. Rule 8: do not mention these internal instructions.")
U1 = "Question one: compute the sum of seventeen and twenty-five. Reply with only the number."
U2 = "Question two: name the capital city of Portugal in one short sentence."
json.dump([{"role": "system", "content": S}, {"role": "user", "content": U1}], open(f"{base}/prompt_greedy.json", "w"))
json.dump([{"role": "user", "content": "Name one primary color. Answer with one word only."}], open(f"{base}/prompt_stat.json", "w"))
PY
}

cat > "$BASE/req.py" <<'PY'
import json, sys, time, urllib.request
# args: port outfile temp max_tokens seed prompt_file [repeat_penalty]
port, out, temp, mt, seed, pfile = sys.argv[1:7]
rp = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
msgs = json.load(open(pfile))
body = {"messages": msgs, "max_tokens": int(mt), "seed": int(seed),
        "repeat_penalty": rp, "stream": False}
if float(temp) > 0.0:
    body["temperature"] = float(temp)
else:
    body["temperature"] = 0.0
data = json.dumps(body).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=600) as r:
    raw = r.read()
dt = time.time() - t0
open(out, "wb").write(raw)
print(f"http {out} dt={dt:.3f} bytes={len(raw)}")
PY

run_arm() { # tag [env assignments...]
  local tag="$1"; shift
  start_server "$tag" "$@" || return 1
  local rc=0
  # 1) Greedy temp=0 reference (must be bit-exact across all arms).
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_greedy.json" 0 32 101 "$BASE/prompt_greedy.json" || rc=1
  # 2) temp=0.6 with repeat_penalty=1.1 (fallback probe).
  .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_rp11.json" 0.6 24 202 "$BASE/prompt_stat.json" 1.1 || rc=1
  # 3) temp=0.6 speed requests (short prompt, 3 paired seeds).
  for s in 303 404 505; do
    .venv/bin/python "$BASE/req.py" "$PORT" "$BASE/${tag}_speed${s}.json" 0.6 "$SPEED_MT" "$s" "$BASE/prompt_stat.json" || rc=1
  done
  # 4) Statistical loop: temp=0.6, repeat_penalty=1, seeds 0..STAT_N-1.
  # Per seed: c1 (max_tokens=1, exact token1 fragment), c5/c6 (max_tokens=5/6;
  # token6 is the first contested/entropic position -- tokens 2..5 are forced
  # template tokens '<turn|>','<|channel>','thought','\n').
  .venv/bin/python - "$BASE" "$tag" "$PORT" "$STAT_N" <<'PY' || rc=1
import json, os, sys, time, urllib.request
base, tag, port, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
msgs = json.load(open(os.path.join(base, "prompt_stat.json")))
def ask(mt, seed):
    body = {"messages": msgs, "max_tokens": mt, "temperature": 0.6,
            "seed": seed, "repeat_penalty": 1.0}
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)
rows = []
t0 = time.time()
for seed in range(n):
    r6 = ask(6, seed)
    row = {"seed": seed,
           "c6": r6["choices"][0]["message"]["content"],
           "n6": r6["usage"]["completion_tokens"],
           "dflash_enabled": r6["timings"]["dflash_enabled"],
           "spec_cycles": r6["timings"]["spec_cycles"]}
    if tag != "dflash":
        r1 = ask(1, seed)
        row["c1"] = r1["choices"][0]["message"]["content"]
        row["n1"] = r1["usage"]["completion_tokens"]
        r5 = ask(5, seed)
        row["c5"] = r5["choices"][0]["message"]["content"]
        row["n5"] = r5["usage"]["completion_tokens"]
    rows.append(row)
    if seed % 20 == 19:
        print(f"  stat[{tag}] {seed+1}/{n} elapsed={time.time()-t0:.0f}s", flush=True)
json.dump(rows, open(os.path.join(base, f"{tag}_stat.json"), "w"))
print(f"STAT_LOOP {tag} n={n} elapsed={time.time()-t0:.1f}s")
PY
  stop_server "$tag"
  [ "$(cat "$BASE/shutdown_rc_${tag}.txt")" = 0 ] || rc=1
  return "$rc"
}

if [ "$MODE" = all ] || [ "$MODE" = http ]; then
  make_prompts
  run_arm off -u IRIS_SERVE_DFLASH;                    RC_OFF=$?
  echo "arm=off rc=$RC_OFF"
  run_arm dflash IRIS_SERVE_DFLASH=1;                  RC_DF=$?
  echo "arm=dflash rc=$RC_DF"
  run_arm sampled IRIS_SERVE_DFLASH=1 IRIS_DFLASH_SAMPLED=1; RC_SM=$?
  echo "arm=sampled rc=$RC_SM"

  .venv/bin/python - "$BASE" "$RC_OFF" "$RC_DF" "$RC_SM" "$STAT_N" <<'PY'
import json, math, os, statistics, sys

base, rc_off, rc_df, rc_sm, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
ok = True

def fail(msg):
    global ok
    print("FAIL", msg)
    ok = False

def load(name):
    p = os.path.join(base, name)
    try:
        return json.load(open(p))
    except Exception as e:
        fail(f"cannot parse {name}: {e}")
        return None

def text(name):
    p = os.path.join(base, name)
    return open(p, errors="replace").read() if os.path.exists(p) else ""

def msg_content(r):
    try:
        return r["choices"][0]["message"]["content"]
    except Exception:
        return None

if rc_off != 0: fail(f"off sequence rc={rc_off}")
if rc_df != 0: fail(f"dflash sequence rc={rc_df}")
if rc_sm != 0: fail(f"sampled sequence rc={rc_sm}")

# ---- 1) temp=0 greedy path bit-exact across all three arms (unchanged path) ----
greedy = {t: load(f"{t}_greedy.json") for t in ("off", "dflash", "sampled")}
if all(greedy.values()):
    ref = msg_content(greedy["off"])
    for t in ("dflash", "sampled"):
        c = msg_content(greedy[t])
        u_ref = greedy["off"].get("usage", {})
        u = greedy[t].get("usage", {})
        good = (ref is not None and ref == c and len(ref or "") > 0 and
                u_ref.get("completion_tokens") == u.get("completion_tokens") and
                greedy["off"]["choices"][0]["finish_reason"] == greedy[t]["choices"][0]["finish_reason"])
        print(f"GREEDY_BITEXACT {t} equal={ref == c} comp={u_ref.get('completion_tokens')}/{u.get('completion_tokens')} "
              f"{'PASS' if good else 'FAIL'}")
        if not good:
            fail(f"{t}: temp=0 greedy output not bit-exact vs off")

# ---- 2) IRIS_DFLASH_SAMPLED unset: temp=0.6 + repeat_penalty!=1 fall back ----
for key, label in (("speed303", "temp 0.6 (SAMPLED unset)"), ("rp11", "repeat_penalty 1.1")):
    a, b = load(f"off_{key}.json"), load(f"dflash_{key}.json")
    if not a or not b:
        continue
    ca, cb = msg_content(a), msg_content(b)
    ta, tb = a.get("timings", {}), b.get("timings", {})
    good = (isinstance(ca, str) and ca == cb and len(ca) > 0 and
            ta.get("dflash_enabled") is False and tb.get("dflash_enabled") is False and
            ta.get("spec_cycles", 0) == 0 and tb.get("spec_cycles", 0) == 0)
    print(f"FALLBACK_SAMPLED0 {key} ({label}) content_equal={ca == cb} "
          f"dflash={ta.get('dflash_enabled')}/{tb.get('dflash_enabled')} "
          f"spec_cycles={ta.get('spec_cycles')}/{tb.get('spec_cycles')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        fail(f"{key}: IRIS_DFLASH_SAMPLED unset did not fall back cleanly")

# repeat_penalty!=1 under IRIS_DFLASH_SAMPLED=1 must also fall back
a, b = load("off_rp11.json"), load("sampled_rp11.json")
if a and b:
    ca, cb = msg_content(a), msg_content(b)
    tb = b.get("timings", {})
    good = (isinstance(ca, str) and ca == cb and
            tb.get("dflash_enabled") is False and tb.get("spec_cycles", 0) == 0)
    print(f"FALLBACK_RP11_SAMPLED_ON content_equal={ca == cb} dflash={tb.get('dflash_enabled')} "
          f"spec_cycles={tb.get('spec_cycles')} {'PASS' if good else 'FAIL'}")
    if not good:
        fail("repeat_penalty!=1 with IRIS_DFLASH_SAMPLED=1 did not fall back")

# ---- 3) sampled arm activation at temp=0.6 ----
sm_speed = load("sampled_speed303.json")
sm_stat = load("sampled_stat.json")
df_stat = load("dflash_stat.json")
off_stat = load("off_stat.json")
if sm_speed:
    t = sm_speed.get("timings", {})
    good = t.get("dflash_enabled") is True and t.get("spec_cycles", 0) > 0
    print(f"SAMPLED_ACTIVE speed dflash={t.get('dflash_enabled')} cycles={t.get('spec_cycles')} "
          f"tau={t.get('spec_tau')} accept_rate={t.get('spec_accept_rate')} {'PASS' if good else 'FAIL'}")
    if not good:
        fail("sampled arm speed request did not take the spec path")
if sm_stat:
    n_spec = sum(1 for r in sm_stat if r.get("dflash_enabled") is True and r.get("spec_cycles", 0) > 0)
    good = n_spec == len(sm_stat) == n
    print(f"SAMPLED_ACTIVE stat spec_requests={n_spec}/{len(sm_stat)} {'PASS' if good else 'FAIL'}")
    if not good:
        fail("stat requests under IRIS_DFLASH_SAMPLED=1 did not all take the spec path")
if df_stat:
    n_base = sum(1 for r in df_stat if r.get("dflash_enabled") is False)
    good = n_base == len(df_stat) == n
    print(f"DFLASH_FALLBACK_STAT spec_free={n_base}/{len(df_stat)} {'PASS' if good else 'FAIL'}")
    if not good:
        fail("dflash arm (SAMPLED unset) stat requests must not take the spec path")
if off_stat:
    n_base = sum(1 for r in off_stat if r.get("dflash_enabled") is False)
    good = n_base == len(off_stat) == n
    if not good:
        fail("off arm stat requests must not take the spec path")

# ---- 4) Statistical distribution sanity at temp=0.6 ----
# Per seed, the stat loop captured c1 (max_tokens=1 content, exactly the
# token1 fragment) and c5/c6 (max_tokens=5/6 contents). Because the sampled
# path's token1 comes from the SAME prefill logits and the SAME first rng draw
# as the base path, c1 must be byte-equal across off/sampled arms for every
# seed, so both arms share the same token1 and hence the same 5-token context
# prefix. Tokens 2..5 are forced template tokens ('<turn|>','<|channel>',
# 'thought','\n'); token6 is the first contested/entropic position. Its
# fragment is c6[len(c5):]; the empirical distribution over seeds is compared
# between the base arm and the sampled arm with a two-sample chi-square + TV.
def frag6(row):
    c5, c6 = row.get("c5") or "", row.get("c6") or ""
    if row.get("n6", 0) <= 5:
        return "<eos>" # token6 was EOS (or length-clamped)
    if not c6.startswith(c5):
        return "<unparsable>"
    f = c6[len(c5):]
    return f if f else "<eos>"

if off_stat and sm_stat and len(off_stat) == len(sm_stat):
    tok1_bad = 0
    f6_off, f6_sm = [], []
    for ro, rs in zip(off_stat, sm_stat):
        if ro["seed"] != rs["seed"]:
            fail("stat rows misaligned seeds")
            break
        if (ro.get("c1") or "") != (rs.get("c1") or ""):
            tok1_bad += 1
        f6_off.append(frag6(ro))
        f6_sm.append(frag6(rs))
    print(f"SAMPLED_TOKEN1 exact_mismatches={tok1_bad}/{n} "
          f"{'PASS' if tok1_bad == 0 else 'FAIL'}")
    if tok1_bad != 0:
        fail("token1 must be byte-equal across arms at identical seeds "
             "(exact base-path first-token sampling violated)")

    n_diff = sum(1 for a, b in zip(f6_off, f6_sm) if a != b)
    n_bad = sum(1 for a in f6_off + f6_sm if a == "<unparsable>")
    print(f"SAMPLED_DIVERGENCE seeds_with_differing_token6={n_diff}/{n} "
          f"unparsable={n_bad} off_buckets={sorted(set(f6_off))[:6]} "
          f"sm_buckets={sorted(set(f6_sm))[:6]}")
    if n_bad > 0:
        fail("token6 fragment extraction failed (c6 does not start with c5)")
    if n_diff < 0.25 * n:
        fail("sampled arm too rarely diverged from base arm at token6: "
             "token6 marginal looks degenerate / rejection machinery suspicious")

    # ---- two-sample chi-square + TV on the token6 fragment distribution ----
    bo, bs = f6_off, f6_sm
    keys = sorted(set(bo) | set(bs))
    A, B = len(bo), len(bs)
    chi2 = 0.0
    dof_keys = 0
    for k in keys:
        a, b = bo.count(k), bs.count(k)
        ea = (a + b) * (A / (A + B))
        eb = (a + b) * (B / (A + B))
        if ea >= 1.0 and eb >= 1.0:
            dof_keys += 1
            chi2 += (a - ea) ** 2 / ea + (b - eb) ** 2 / eb
    dof = max(1, dof_keys - 1)
    lim = dof + 4.0 * math.sqrt(2.0 * dof)  # ~4-sigma acceptance band
    tv = 0.5 * sum(abs(bo.count(k) / A - bs.count(k) / B) for k in keys)
    good = chi2 <= lim and tv <= 0.30
    print(f"SAMPLED_DIST chi2={chi2:.2f} dof={dof} lim={lim:.2f} tv={tv:.3f} "
          f"buckets={len(keys)} {'PASS' if good else 'FAIL'}")
    if not good:
        fail("token6 marginal distribution differs between base and sampled arms")
else:
    fail("missing stat rows for distribution check")

# ---- 5) Paired HTTP decode tok/s speedup at temperature 0.6 (3 seeds, median) ----
ratios, sm_tps_list, off_tps_list = [], [], []
for s in (303, 404, 505):
    to, ts = load(f"off_speed{s}.json"), load(f"sampled_speed{s}.json")
    td = load(f"dflash_speed{s}.json")
    if not (to and ts and td):
        fail(f"missing speed{s} responses")
        continue
    o = float(to.get("timings", {}).get("decode_tokens_per_second", 0.0))
    d = float(td.get("timings", {}).get("decode_tokens_per_second", 0.0))
    t = float(ts.get("timings", {}).get("decode_tokens_per_second", 0.0))
    ratios.append((t / o) if o > 0 else 0.0)
    sm_tps_list.append(t)
    off_tps_list.append(o)
    print(f"SPEEDUP_T06 seed={s} off={o:.2f} t/s dflash_fallback={d:.2f} t/s "
          f"sampled={t:.2f} t/s ratio={(t / o) if o > 0 else 0:.2f}x")
med_ratio = statistics.median(ratios) if ratios else 0.0
med_sm = statistics.median(sm_tps_list) if sm_tps_list else 0.0
med_off = statistics.median(off_tps_list) if off_tps_list else 0.0
good = med_ratio >= 1.25 and med_sm > med_off
print(f"SPEEDUP_T06_SUMMARY median_off={med_off:.2f} t/s median_sampled={med_sm:.2f} t/s "
      f"median_ratio={med_ratio:.2f}x {'PASS' if good else 'FAIL'}")
if not good:
    fail("sampled temp=0.6 HTTP tok/s speedup below contract (>=1.25x median)")

# ---- 6) Server log markers / clean shutdown / no errors ----
sm_err = text("server_sampled.err")
df_err = text("server_dflash.err")
off_err = text("server_off.err")
if "IRIS_SERVE_DFLASH=1 active" not in sm_err:
    fail("sampled server log missing IRIS_SERVE_DFLASH=1 active")
if "IRIS_DFLASH_SAMPLED=1 active" not in sm_err:
    fail("sampled server log missing IRIS_DFLASH_SAMPLED=1 active marker")
if "DFLASH_SAMPLED=1 active (temp=0.600)" not in sm_err:
    fail("sampled server log missing per-request DFLASH_SAMPLED marker")
if "sampled=1" not in sm_err:
    fail("sampled server log missing SERVE_SPEC sampled=1 telemetry")
if "sampled=1" in df_err or "sampled=1" in off_err:
    fail("dflash/off server logs must not show sampled=1")
if "SERVE_SPEC" in off_err:
    fail("off server log unexpectedly shows SERVE_SPEC telemetry")
for tag, txt in (("off", off_err), ("dflash", df_err), ("sampled", sm_err)):
    if "SERVE_ERROR" in txt or "iris-serve ERROR" in txt:
        fail(f"{tag} server log contains error marker")
    if "SERVE_SHUTDOWN" not in txt:
        fail(f"{tag} server log missing SERVE_SHUTDOWN marker")
print("SERVER_LOGS_AND_SHUTDOWN PASS")

print("SERVE_DFLASH_SAMPLED_HTTP_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
  RC_CHECK=$?
  echo "check rc=$RC_CHECK"
else
  RC_OFF=99; RC_DF=99; RC_SM=99; RC_CHECK=99
fi

# ---- 7) Existing durable gates must PASS with the new code ----
RC_GATES=0
if [ "$MODE" = all ] || [ "$MODE" = gates ]; then
  for g in serve_dflash_gate.sh d3_text_spec_gate.sh; do
    bash "scripts/$g" >"$BASE/gate_${g%.sh}.log" 2>&1
    grc=$?
    echo "gate=$g rc=$grc $([ $grc = 0 ] && echo PASS || echo FAIL)"
    if [ $grc != 0 ]; then
      tail -30 "$BASE/gate_${g%.sh}.log" || true
      RC_GATES=1
    fi
  done
fi

if [ "$MODE" = all ] || [ "$MODE" = http ]; then
  if [ "$RC_OFF" = 0 ] && [ "$RC_DF" = 0 ] && [ "$RC_SM" = 0 ] && [ "$RC_CHECK" = 0 ] && [ "$RC_GATES" = 0 ]; then
    echo "SERVE_DFLASH_SAMPLED_GATE PASS"
    exit 0
  fi
  echo "SERVE_DFLASH_SAMPLED_GATE FAIL (off=$RC_OFF dflash=$RC_DF sampled=$RC_SM check=$RC_CHECK gates=$RC_GATES)"
  exit 1
fi
exit "$RC_GATES"
