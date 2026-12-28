#!/usr/bin/env bash
# Wave13-C durable gate: opt-in IRIS_SERVE_PREFIX_SLOTS=N multi-slot LRU
# prefix-KV pool in iris-serve (serve-only; default N=1 = exact legacy
# single linear prefix-KV history).
#
# Verifies:
#   1. IRIS_SERVE_PREFIX_SLOTS=2 interleaved users keep warm prefixes:
#      A1(sysA+q1), B1(sysB+q1), A2(sysA+q2), B2(sysB+q2), C(sysC+q1),
#      B3(sysB+q3), A3(sysA+q3) -> A2/B2/B3 hit warm cache (cached_tokens > 32),
#      A1/B1/C/A3 miss; outputs of A2/B2/C/B3/A3 are bit-exact vs cold refs.
#   2. Eviction on 2 slots: C evicts the LRU slot (slot 0 = user A) and A3 then
#      also misses (A's warm prefix was evicted); B's slot (slot 1) survives.
#      Per-slot hit/miss counters, slot switches, evictions and draft-KV resets
#      are verified from /health and SERVE_REQ logs.
#   3. Default IRIS_SERVE_PREFIX_SLOTS unset (=1) preserves the legacy single
#      linear slot: /health prefix_slots == 1, 1-element slot counters matching
#      global counters, and a single linear slot does not retain earlier system
#      prefixes (cold refs only reuse the tiny chat-template prefix < 32 tokens).
#   4. Mutual exclusion: IRIS_SERVE_MICROBATCH=1 + IRIS_SERVE_PREFIX_SLOTS=2
#      cleanly disables multi-slot prefix reuse (prefix_reuse=0,
#      prefix_slots=0, microbatch active).
#   5. Companion gates: scripts/serve_smoke_gate.sh and scripts/prefix_kv_gate.sh
#      PASS (iris-run default untouched; legacy single-slot serving intact).
#
# Ports 8081/8082/4100/8005 are production services and are never touched here.
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags so every arm runs a deterministic default kernel.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

HOST=${IRIS_SERVE_HOST:-127.0.0.1}
PORT=${IRIS_PREFIX_SLOTS_PORT:-18086}
MODEL=${IRIS_SERVE_MODEL:-models/iris/nemotron-q4.iris}
TOKENIZER=${IRIS_SERVE_TOKENIZER:-models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json}
MAXSEQ=${IRIS_PREFIX_SLOTS_MAXSEQ:-1024}
BASE="$WS/logs/serve_prefix_slots_gate"
rm -rf "$BASE"
mkdir -p "$BASE"

case "$PORT" in
  8081|8082|4100|8005|0) echo "FAIL refusing forbidden port $PORT" >&2; exit 1 ;;
esac
case "$HOST" in
  127.0.0.1) ;;
  *) echo "FAIL gate binds loopback 127.0.0.1 only (got $HOST)" >&2; exit 1 ;;
esac

if [ ! -x ./build/iris-serve ]; then
  echo "FAIL missing ./build/iris-serve (run: cmake -S . -B build -G Ninja && ninja -C build)" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then echo "FAIL missing model $MODEL" >&2; exit 1; fi
if [ ! -f "$TOKENIZER" ]; then echo "FAIL missing tokenizer $TOKENIZER" >&2; exit 1; fi

SERVE_PID=""
cleanup() {
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
    for _ in $(seq 1 80); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 0.1; done
    kill -KILL "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_server() { # $1=tag, rest=env assignments
  local tag=$1; shift
  local out="$BASE/${tag}.stdout" err="$BASE/${tag}.stderr"
  env "$@" ./build/iris-serve --model "$MODEL" --tokenizer "$TOKENIZER" \
    --host "$HOST" --port "$PORT" --max-seq "$MAXSEQ" >"$out" 2>"$err" &
  SERVE_PID=$!
  local ready=0
  for _ in $(seq 1 800); do
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then
      echo "FAIL server $tag exited before ready" >&2
      tail -30 "$err" >&2 || true
      exit 1
    fi
    if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >"$BASE/${tag}_health_initial.json" 2>/dev/null; then
      ready=1; break
    fi
    sleep 0.2
  done
  if [ "$ready" != 1 ]; then
    echo "FAIL server $tag did not become ready" >&2
    tail -30 "$err" >&2 || true
    exit 1
  fi
  echo "server $tag ready (pid=$SERVE_PID)"
}

stop_server() { # $1=tag
  local tag=$1
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
    local rc=0
    wait "$SERVE_PID" 2>/dev/null || rc=$?
    if [ "$rc" != 0 ]; then echo "FAIL server $tag exit rc=$rc (expected clean 0)" >&2; return 1; fi
  fi
  SERVE_PID=""
  grep -q "SERVE_SHUTDOWN" "$BASE/${tag}.stderr" || {
    echo "FAIL missing SERVE_SHUTDOWN in $tag" >&2; return 1; }
}

health_get() { curl -fsS --max-time 5 "http://$HOST:$PORT/health"; }

chat_req() { # $1=body.json $2=resp_out_file
  curl -fsS --max-time 240 -H 'Content-Type: application/json' \
    --data-binary @"$1" "http://$HOST:$PORT/v1/chat/completions" >"$2" 2>"$2.curl.err"
  local rc=$?
  if [ "$rc" != 0 ]; then
    echo "FAIL chat request $1 rc=$rc err=$(cat "$2.curl.err" 2>/dev/null | head -c 200)" >&2
    return 1
  fi
  return 0
}

# ---- Prompts: three distinct long system prefixes (~70-90 tokens each) + users ----
SYS_A="You are assistant ALPHA, a meticulous archivist for the northern observatory. Rules: answer only from the provided notes, use short declarative sentences, never speculate, cite exact figures, prefer plain words, and keep every reply under three paragraphs. Context: the observatory tracks comets, star catalogues, and nightly seeing conditions."
SYS_B="You are assistant BRAVO, a terse robotics technician for a coastal shipyard. Rules: reply with direct instructions, check torque and pressure values twice, avoid filler, and summarize each step in one line. Context: the yard assembles winches, hydraulic pumps, and welded hull frames."
SYS_C="You are assistant CHARLIE, a patient music teacher in a mountain village. Rules: explain each idea slowly with a simple example, avoid jargon, and end with one short practice tip. Context: lessons cover rhythm, basic scales, and regional folk songs."

make_body() { # $1=system $2=user $3=max_tokens $4=out
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import json, sys
sys_text, user_text, max_tokens, out = sys.argv[1:5]
body = {
    "model": "nemotron-q4",
    "messages": [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text},
    ],
    "max_tokens": int(max_tokens),
    "temperature": 0.0,
    "top_k": 1,
    "seed": 1234,
    "stream": False,
    "ignore_eos": False,
}
with open(out, "w") as f:
    json.dump(body, f)
PY
}

make_body "$SYS_A" "Name three kinds of comets." 16 "$BASE/req_A1.json"
make_body "$SYS_A" "Name three kinds of stars." 16 "$BASE/req_A2.json"
make_body "$SYS_A" "List two famous star catalogues." 16 "$BASE/req_A3.json"
make_body "$SYS_B" "Describe the winch brake check." 16 "$BASE/req_B1.json"
make_body "$SYS_B" "Describe the pump seal check." 16 "$BASE/req_B2.json"
make_body "$SYS_B" "List two common pump faults." 16 "$BASE/req_B3.json"
make_body "$SYS_C" "Explain quarter notes in one sentence." 16 "$BASE/req_C.json"

# ---- Arm 1: multi-slot pool (IRIS_SERVE_PREFIX_SLOTS=2) ----
start_server slots2 IRIS_SERVE_PREFIX_SLOTS=2

for tag in A1 B1 A2 B2 C B3 A3; do
  chat_req "$BASE/req_${tag}.json" "$BASE/resp_slots2_${tag}.json" || exit 1
done
health_get >"$BASE/slots2_health_final.json"
stop_server slots2 || exit 1

# ---- Arm 2: default legacy single slot (IRIS_SERVE_PREFIX_SLOTS unset = 1) ----
# Cold references ordered so each consecutive pair uses a different system
# prefix -> the single linear slot only retains the tiny chat-template prefix.
start_server cold

for tag in A2 B2 C B3 A3; do
  chat_req "$BASE/req_${tag}.json" "$BASE/resp_cold_${tag}_ref.json" || exit 1
done
health_get >"$BASE/cold_health_final.json"
stop_server cold || exit 1

# ---- Arm 3: mutual exclusion with IRIS_SERVE_MICROBATCH=1 ----
start_server mbx IRIS_SERVE_MICROBATCH=1 IRIS_SERVE_MICROBATCH_MAX=2 IRIS_SERVE_PREFIX_SLOTS=2
health_get >"$BASE/mbx_health.json"
stop_server mbx || exit 1

# ---- Verify main arms ----
python3 - "$BASE" <<'PY'
import json, os, re, sys

base = sys.argv[1]
ok = True


def fail(msg):
    global ok
    print("FAIL", msg)
    ok = False


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception as e:
        fail(f"cannot parse {p}: {e}")
        return None


def text(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def canon(resp):
    ch = resp["choices"][0]
    return {
        "content": ch["message"]["content"],
        "finish": ch["finish_reason"],
        "completion_tokens": resp["usage"]["completion_tokens"],
        "prompt_tokens": resp["usage"]["prompt_tokens"],
    }


def servereq_lines(tag):
    lines = []
    for ln in text(os.path.join(base, f"{tag}.stderr")).splitlines():
        if not ln.startswith("SERVE_REQ "):
            continue
        d = {}
        for kv in ln.split()[1:]:
            if "=" not in kv:
                continue
            k, v = kv.split("=", 1)
            try:
                d[k] = int(v)
            except ValueError:
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
        lines.append(d)
    return lines


# ---- initial health: slots2 ----
h0 = load(os.path.join(base, "slots2_health_initial.json"))
if h0:
    good = (h0.get("status") == "ok" and h0.get("prefix_slots") == 2 and
            h0.get("prefix_kv_hits") == 0 and h0.get("prefix_kv_misses") == 0 and
            h0.get("prefix_slot_hits") == [0, 0] and
            h0.get("prefix_slot_misses") == [0, 0] and
            h0.get("prefix_slot_switches") == 0 and h0.get("prefix_slot_evictions") == 0)
    print(f"HEALTH_INITIAL_SLOTS2 prefix_slots={h0.get('prefix_slots')} "
          f"slot_hits={h0.get('prefix_slot_hits')} slot_misses={h0.get('prefix_slot_misses')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        ok = False

# ---- server startup logs ----
s2txt = text(os.path.join(base, "slots2.stderr"))
good = ("IRIS_SERVE_PREFIX_SLOTS=2 active (effective_slots=2" in s2txt and
        "prefix_slots=2" in s2txt and "fallback:" not in s2txt and
        "prefix_reuse=1" in s2txt)
print(f"STARTUP_SLOTS2 active_line={'IRIS_SERVE_PREFIX_SLOTS=2 active' in s2txt} "
      f"ready_prefix_slots=2={'prefix_slots=2' in s2txt} {'PASS' if good else 'FAIL'}")
if not good:
    ok = False

ctxt = text(os.path.join(base, "cold.stderr"))
good = ("prefix_slots=1" in ctxt and "IRIS_SERVE_PREFIX_SLOTS" not in ctxt and
        "prefix_reuse=1" in ctxt)
print(f"STARTUP_COLD_LEGACY prefix_slots_1={'prefix_slots=1' in ctxt} {'PASS' if good else 'FAIL'}")
if not good:
    ok = False

# ---- SERVE_REQ sequence on slots2: A1 B1 A2 B2 C B3 A3 ----
seq = ["A1", "B1", "A2", "B2", "C", "B3", "A3"]
logs = servereq_lines("slots2")
if len(logs) != len(seq):
    fail(f"slots2 SERVE_REQ count {len(logs)} != {len(seq)}")
else:
    expect = {
        "A1": dict(slot=0, warm=False, switch=0, evict=0, reset=0),
        "B1": dict(slot=1, warm=False, switch=1, evict=0, reset=1),
        "A2": dict(slot=0, warm=True,  switch=1, evict=0, reset=1),
        "B2": dict(slot=1, warm=True,  switch=1, evict=0, reset=1),
        "C":  dict(slot=0, warm=False, switch=1, evict=1, reset=1),
        "B3": dict(slot=1, warm=True,  switch=1, evict=0, reset=1),
        "A3": dict(slot=0, warm=False, switch=1, evict=1, reset=1),
    }
    for tag, d in zip(seq, logs):
        e = expect[tag]
        if e["warm"]:
            # Warm hit: reuse_pos == cached_tokens >= 32; the cached tail after the
            # LCP (previous prompt/user/generated tokens) may be discarded
            # (divergence=1) while the shared system prefix stays valid.
            good = (d.get("cached_tokens", 0) > 32 and
                    d.get("cached_tokens") == d.get("reuse_pos") and
                    d.get("slot") == e["slot"] and d.get("switch") == e["switch"] and
                    d.get("evict") == e["evict"] and d.get("draft_kv_reset") == e["reset"])
        else:
            good = (d.get("cached_tokens") == 0 and d.get("reuse_pos") == 0 and
                    d.get("slot") == e["slot"] and d.get("switch") == e["switch"] and
                    d.get("evict") == e["evict"] and d.get("draft_kv_reset") == e["reset"])
            if e["evict"] == 1:
                good = good and d.get("divergence") == 1 and d.get("prev_valid", 0) > 0
        print(f"SLOT_PLAN {tag} slot={d.get('slot')} cached={d.get('cached_tokens')} "
              f"reuse={d.get('reuse_pos')} switch={d.get('switch')} evict={d.get('evict')} "
              f"draft_reset={d.get('draft_kv_reset')} {'PASS' if good else 'FAIL'}")
        if not good:
            ok = False
        # Response usage.cached_tokens must agree with the plan log.
        resp = load(os.path.join(base, f"resp_slots2_{tag}.json"))
        if resp:
            usage = resp.get("usage", {})
            u_cached = usage.get("cached_tokens")
            ptd = usage.get("prompt_tokens_details", {})
            if not (isinstance(u_cached, int) and u_cached == d.get("cached_tokens") and
                    ptd.get("cached_tokens") == u_cached):
                fail(f"{tag} response usage.cached_tokens={u_cached} != log {d.get('cached_tokens')}")

# ---- final health: slots2 ----
hf = load(os.path.join(base, "slots2_health_final.json"))
if hf:
    good = (hf.get("status") == "ok" and hf.get("prefix_slots") == 2 and
            hf.get("prefix_kv_hits") == 3 and hf.get("prefix_kv_misses") == 4 and
            hf.get("prefix_kv_hits", 0) + hf.get("prefix_kv_misses", 0) == len(seq) and
            hf.get("prefix_slot_hits") == [1, 2] and
            hf.get("prefix_slot_misses") == [3, 1] and
            hf.get("prefix_slot_switches") == 6 and
            hf.get("prefix_slot_evictions") == 2)
    print(f"HEALTH_FINAL_SLOTS2 {hf} {'PASS' if good else 'FAIL'}")
    if not good:
        ok = False

# ---- cold reference arm: legacy single-slot (default) ----
c0 = load(os.path.join(base, "cold_health_initial.json"))
if c0:
    good = (c0.get("status") == "ok" and c0.get("prefix_slots") == 1 and
            c0.get("prefix_slot_hits") == [0] and c0.get("prefix_slot_misses") == [0] and
            c0.get("prefix_kv_hits") == 0 and c0.get("prefix_kv_misses") == 0)
    print(f"HEALTH_INITIAL_COLD_DEFAULT prefix_slots={c0.get('prefix_slots')} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        ok = False

cold_seq = ["A2", "B2", "C", "B3", "A3"]
clogs = servereq_lines("cold")
if len(clogs) != len(cold_seq):
    fail(f"cold SERVE_REQ count {len(clogs)} != {len(cold_seq)}")
else:
    for tag, d in zip(cold_seq, clogs):
        good = (d.get("slot") == 0 and d.get("cached_tokens", -1) < 32 and
                d.get("cached_tokens", -1) >= 0 and d.get("switch") == 0 and d.get("evict") == 0)
        print(f"COLD_REF {tag} slot={d.get('slot')} cached={d.get('cached_tokens')} "
              f"(template-only <32) {'PASS' if good else 'FAIL'}")
        if not good:
            ok = False

cf = load(os.path.join(base, "cold_health_final.json"))
if cf:
    hits = cf.get("prefix_kv_hits", -1)
    misses = cf.get("prefix_kv_misses", -1)
    good = (cf.get("status") == "ok" and cf.get("prefix_slots") == 1 and
            cf.get("prefix_slot_hits") == [hits] and
            cf.get("prefix_slot_misses") == [misses] and
            hits + misses == len(cold_seq) and cf.get("prefix_slot_switches") == 0 and
            cf.get("prefix_slot_evictions") == 0)
    print(f"HEALTH_FINAL_COLD_LEGACY {cf} {'PASS' if good else 'FAIL'}")
    if not good:
        ok = False

# ---- bit-exactness: warm multi-slot outputs vs cold single-slot refs ----
for tag in ["A2", "B2", "C", "B3", "A3"]:
    rw = load(os.path.join(base, f"resp_slots2_{tag}.json"))
    rc = load(os.path.join(base, f"resp_cold_{tag}_ref.json"))
    if not rw or not rc:
        fail(f"{tag} missing response")
        continue
    try:
        aw, ac = canon(rw), canon(rc)
    except Exception as e:
        fail(f"{tag} malformed response: {e}")
        continue
    good = (aw == ac and aw["completion_tokens"] >= 1 and aw["prompt_tokens"] > 0)
    warm_cached = rw["usage"]["cached_tokens"]
    cold_cached = rc["usage"]["cached_tokens"]
    print(f"BITEXACT {tag} content_equal={aw['content'] == ac['content']} "
          f"n={aw['completion_tokens']} prompt={aw['prompt_tokens']} "
          f"warm_cached={warm_cached} cold_cached={cold_cached} "
          f"{'PASS' if good else 'FAIL'}")
    if not good:
        ok = False
        if aw != ac:
            print(f"  warm={aw}")
            print(f"  cold={ac}")

# ---- mutual exclusion with micro-batch ----
mtxt = text(os.path.join(base, "mbx.stderr"))
good = ("IRIS_SERVE_PREFIX_SLOTS=2 ignored: IRIS_SERVE_MICROBATCH=1 active" in mtxt and
        "IRIS_SERVE_MICROBATCH=1 active (requested_B=2 effective_B=2" in mtxt and
        "prefix_reuse=0 serve_dflash=0 microbatch=1 microbatch_max=2 prefix_slots=0" in mtxt and
        "IRIS_SERVE_PREFIX_SLOTS=2 active (effective_slots" not in mtxt)
mh = load(os.path.join(base, "mbx_health.json"))
if mh:
    good = good and (mh.get("prefix_slots") == 0 and mh.get("microbatch_enabled") is True and
                     mh.get("prefix_kv_hits") == 0 and mh.get("prefix_slot_hits") == [])
print(f"MUTUAL_EXCLUSION_MICROBATCH ignored_line="
      f"{'IRIS_SERVE_PREFIX_SLOTS=2 ignored' in mtxt} health_slots="
      f"{None if not mh else mh.get('prefix_slots')} {'PASS' if good else 'FAIL'}")
if not good:
    ok = False

# ---- no server-side errors in any arm ----
for tag in ("slots2", "cold", "mbx"):
    t = text(os.path.join(base, f"{tag}.stderr"))
    for bad in ("iris-serve ERROR", "SERVE_ERROR"):
        if bad in t:
            fail(f"{tag} log contains {bad}")

print("SERVE_PREFIX_SLOTS_MAIN_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
CFG_RC=$?
if [ "$CFG_RC" != 0 ]; then
  echo "FAIL main prefix-slots checks failed" >&2
  exit 1
fi

# ---- Companion gates ----
echo "=== running scripts/serve_smoke_gate.sh ==="
bash scripts/serve_smoke_gate.sh >"$BASE/serve_smoke_gate.log" 2>&1 || {
  rc=$?; echo "FAIL scripts/serve_smoke_gate.sh rc=$rc" >&2; tail -40 "$BASE/serve_smoke_gate.log" >&2; exit 1; }
tail -5 "$BASE/serve_smoke_gate.log"
echo "PASS scripts/serve_smoke_gate.sh"

echo "=== running scripts/prefix_kv_gate.sh ==="
bash scripts/prefix_kv_gate.sh >"$BASE/prefix_kv_gate.log" 2>&1 || {
  rc=$?; echo "FAIL scripts/prefix_kv_gate.sh rc=$rc" >&2; tail -40 "$BASE/prefix_kv_gate.log" >&2; exit 1; }
tail -5 "$BASE/prefix_kv_gate.log"
echo "PASS scripts/prefix_kv_gate.sh"

echo "SERVE_PREFIX_SLOTS_GATE PASS"
