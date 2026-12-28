#!/usr/bin/env bash
# Wave15-A durable gate (task t_1f38ebc0): iris-serve Athena parity.
# Contract:
#   - --alias <name> is reflected in /health, /v1/models and chat response model.
#   - EOS detection includes cfg.eos_token_id + tokenizer special stop tokens
#     (<turn|>, <eos>, </s>): <turn|> stops immediately, never leaks token text
#     into content, finish_reason="stop".
#   - --reasoning-format deepseek (default ON) separates Gemma4/Nemotron
#     <|channel>thought\n ... <channel|> into message.reasoning_content /
#     delta.reasoning_content, leaving clean message.content / delta.content.
#   - Unlimited thinking mid-thought max_tokens cut finishes cleanly with
#     finish_reason="length" (reasoning_content populated, no marker leak).
#   - Pure-JSON prompts produce json.loads(message.content) clean JSON.
#   - OpenAI stop string/array accepted.
#   - serve_smoke_gate.sh and serve_dflash_gate.sh still PASS.
# Usage: scripts/serve_athena_parity_gate.sh [all|http|gates]
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags so server arm runs deterministic default kernels.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

MODE=${1:-all}
HOST=${IRIS_SERVE_HOST:-127.0.0.1}
PORT=${IRIS_SERVE_PORT:-18081}
MODEL=${IRIS_SERVE_MODEL:-models/iris/nemotron-q4.iris}
TOKENIZER=${IRIS_SERVE_TOKENIZER:-models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json}
ALIAS=${IRIS_SERVE_ALIAS:-nemotron-3.5-bolt-e4b}
BASE="$WS/logs/serve_athena_parity_gate"
rm -rf "$BASE"
mkdir -p "$BASE"

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

case "$PORT" in
  8081|8082|4100|8005|0)
    echo "FAIL refusing forbidden port $PORT (use 18081)" >&2
    exit 1
    ;;
esac
case "$HOST" in
  127.0.0.1) ;;
  *)
    echo "FAIL athena parity gate binds loopback 127.0.0.1 only (got $HOST)" >&2
    exit 1
    ;;
esac

if [ ! -x ./build/iris-serve ]; then
  echo "FAIL missing ./build/iris-serve (run: cmake -S . -B build -G Ninja && ninja -C build iris-serve)" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then echo "FAIL missing model $MODEL" >&2; exit 1; fi
if [ ! -f "$TOKENIZER" ]; then echo "FAIL missing tokenizer $TOKENIZER" >&2; exit 1; fi

SERVE_PID=""
cleanup() {
  if [ -n "$SERVE_PID" ] && kill -0 "$SERVE_PID" 2>/dev/null; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
    for _ in $(seq 1 50); do
      kill -0 "$SERVE_PID" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

RC_HTTP=99
RC_GATES=0

if [ "$MODE" = all ] || [ "$MODE" = http ]; then
  ./build/iris-serve --model "$MODEL" --tokenizer "$TOKENIZER" \
    --host "$HOST" --port "$PORT" --alias "$ALIAS" --reasoning-format deepseek \
    >"$BASE/server.stdout" 2>"$BASE/server.stderr" &
  SERVE_PID=$!
  echo "started iris-serve pid=$SERVE_PID host=$HOST port=$PORT alias=$ALIAS"

  READY=0
  for _ in $(seq 1 900); do
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then
      echo "FAIL iris-serve exited before ready (see $BASE/server.stderr)" >&2
      tail -30 "$BASE/server.stderr" >&2 || true
      exit 1
    fi
    if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >"$BASE/health_initial.json" 2>/dev/null; then
      READY=1
      break
    fi
    sleep 0.2
  done
  if [ "$READY" != 1 ]; then
    echo "FAIL server did not become healthy in time" >&2
    tail -30 "$BASE/server.stderr" >&2 || true
    exit 1
  fi
  echo "server ready"

  "$PY" - "$BASE" "$HOST" "$PORT" "$ALIAS" <<'PY'
import json, os, sys, urllib.request

base, host, port, alias = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
url = f"http://{host}:{port}"
ok = True


def fail(msg):
    global ok
    print("FAIL", msg)
    ok = False


def get_json(path):
    with urllib.request.urlopen(url + path, timeout=10) as r:
        return json.loads(r.read())


def chat(body, name):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode("utf-8", "replace")
    open(os.path.join(base, name), "w").write(raw)
    return raw


# ---- 1) --alias reflected in /health and /v1/models
h0 = get_json("/health")
good = (h0.get("status") == "ok" and h0.get("model") == alias and
        h0.get("reasoning_format") == "deepseek")
print(f"HEALTH_ALIAS model={h0.get('model')} reasoning_format={h0.get('reasoning_format')} "
      f"{'PASS' if good else 'FAIL'}")
if not good:
    fail(f"/health must report alias={alias} reasoning_format=deepseek")

m0 = get_json("/v1/models")
data = m0.get("data")
good = (m0.get("object") == "list" and isinstance(data, list) and len(data) == 1 and
        data[0].get("id") == alias and data[0].get("object") == "model")
print(f"MODELS_ALIAS id={data[0].get('id') if isinstance(data, list) and data else None} "
      f"{'PASS' if good else 'FAIL'}")
if not good:
    fail(f"/v1/models must report alias={alias}")

q_simple = "What is 17 + 25? Reply with only the number."
base_body = {"model": alias, "messages": [{"role": "user", "content": q_simple}],
             "max_tokens": 128, "temperature": 0.0, "top_k": 1, "seed": 1234}

# ---- 2) non-stream reasoning_content vs content separation + clean EOS stop
ns = json.loads(chat(dict(base_body, stream=False), "reasoning_nonstream.json"))
ch = ns.get("choices", [{}])[0]
msg = ch.get("message", {}) or {}
reasoning = msg.get("reasoning_content")
content = msg.get("content")
good = (ns.get("model") == alias and ch.get("finish_reason") == "stop" and
        isinstance(reasoning, str) and len(reasoning) > 0 and
        isinstance(content, str) and content.strip() == "42" and
        "<|channel>" not in content and "<channel|>" not in content and
        "<turn|>" not in content and "<eos>" not in content and
        "<|channel>" not in reasoning and "<channel|>" not in reasoning and
        ns.get("usage", {}).get("completion_tokens", 0) < 128)
print(f"REASONING_NONSTREAM model={ns.get('model')} finish={ch.get('finish_reason')} "
      f"content={content!r} reasoning_len={len(reasoning) if isinstance(reasoning, str) else -1} "
      f"completion={ns.get('usage', {}).get('completion_tokens')} {'PASS' if good else 'FAIL'}")
if not good:
    fail("non-stream reasoning_content/content separation or clean stop failed")

# ---- 3) SSE stream: delta.reasoning_content then delta.content, no markers
sse_raw = chat(dict(base_body, stream=True), "reasoning_stream.sse")
events, rc_chunks, c_chunks, kinds, final = [], [], [], [], None
done_seen = False
for line in sse_raw.splitlines():
    if not line.startswith("data: "):
        continue
    payload = line[6:].strip()
    if payload == "[DONE]":
        done_seen = True
        continue
    try:
        obj = json.loads(payload)
    except Exception as e:
        fail(f"SSE JSON parse error: {e}")
        continue
    events.append(obj)
    if obj.get("model") != alias:
        fail(f"SSE event model={obj.get('model')} != alias {alias}")
    ch = obj.get("choices", [{}])[0]
    d = ch.get("delta") or {}
    if isinstance(d.get("reasoning_content"), str):
        rc_chunks.append(d["reasoning_content"])
        kinds.append("r")
    if isinstance(d.get("content"), str):
        c_chunks.append(d["content"])
        kinds.append("c")
    if ch.get("finish_reason") is not None and "usage" in obj and "timings" in obj:
        final = obj
sse_reasoning = "".join(rc_chunks)
sse_content = "".join(c_chunks)
good = (done_seen and final is not None and
        final.get("choices", [{}])[0].get("finish_reason") == "stop" and
        len(rc_chunks) > 0 and len(c_chunks) > 0 and
        sse_reasoning == reasoning and sse_content == content and
        "c" in kinds and "r" in kinds and
        kinds.index("c") > len(kinds) - 1 - kinds[::-1].index("r") and
        all(k == "r" for k in kinds[:kinds.index("c")]) and
        "<|channel>" not in sse_content and "<channel|>" not in sse_content and
        "<turn|>" not in sse_content and "<|channel>" not in sse_reasoning and
        "<channel|>" not in sse_reasoning and
        "dflash_enabled" in final.get("timings", {}) and
        final.get("usage", {}).get("completion_tokens", 0) > 0)
print(f"REASONING_SSE model={alias} chunks={len(events)} reasoning_chunks={len(rc_chunks)} "
      f"content_chunks={len(c_chunks)} kinds={''.join(kinds)[:80]} "
      f"content={sse_content!r} finish={final.get('choices', [{}])[0].get('finish_reason') if final else None} "
      f"{'PASS' if good else 'FAIL'}")
if not good:
    fail(f"SSE stream reasoning/content separation failed: kinds={''.join(kinds)}")

# ---- 4) Pure-JSON prompt: clean <turn|> stop + json.loads(message.content)
json_prompt = 'Reply with only this exact JSON object and nothing else: {"answer": 42, "ok": true}'
jbody = {"model": alias, "messages": [{"role": "user", "content": json_prompt}],
         "max_tokens": 64, "temperature": 0.0, "top_k": 1, "seed": 1234, "stream": False}
jr = json.loads(chat(jbody, "pure_json.json"))
jch = jr.get("choices", [{}])[0]
jmsg = jch.get("message", {}) or {}
jcontent = jmsg.get("content")
jreason = jmsg.get("reasoning_content")
parse_ok = False
parsed = None
try:
    parsed = json.loads(jcontent)
    parse_ok = (parsed == {"answer": 42, "ok": True})
except Exception as e:
    fail(f"json.loads(message.content) failed: {e}")
good = (jr.get("model") == alias and jch.get("finish_reason") == "stop" and
        isinstance(jcontent, str) and parse_ok and jcontent == jcontent.strip() and
        not jcontent.endswith("<") and "<" not in jcontent and
        "<turn|>" not in jcontent and "<eos>" not in jcontent and
        "reasoning_content" not in jmsg and
        jr.get("usage", {}).get("completion_tokens", 0) < 64)
print(f"PURE_JSON model={jr.get('model')} finish={jch.get('finish_reason')} "
      f"content={jcontent!r} parsed={parsed} completion={jr.get('usage', {}).get('completion_tokens')} "
      f"{'PASS' if good else 'FAIL'}")
if not good:
    fail("pure-JSON prompt did not stop cleanly at <turn|> or leaked marker text")

# ---- 5) max_tokens hit mid-thought -> finish_reason=length, clean separation
mid_body = {"model": alias, "messages": [{"role": "user", "content": q_simple}],
            "max_tokens": 10, "temperature": 0.0, "top_k": 1, "seed": 1234, "stream": False}
mr = json.loads(chat(mid_body, "mid_thought_length.json"))
mch = mr.get("choices", [{}])[0]
mmsg = mch.get("message", {}) or {}
mreason = mmsg.get("reasoning_content")
mcontent = mmsg.get("content")
good = (mr.get("model") == alias and mch.get("finish_reason") == "length" and
        isinstance(mreason, str) and len(mreason) > 0 and
        mcontent == "" and
        "<|channel>" not in mreason and "<channel|>" not in mreason and
        "<|channel>" not in mcontent and "<channel|>" not in mcontent)
print(f"MID_THOUGHT_LENGTH finish={mch.get('finish_reason')} content={mcontent!r} "
      f"reasoning_len={len(mreason) if isinstance(mreason, str) else -1} "
      f"{'PASS' if good else 'FAIL'}")
if not good:
    fail("mid-thought max_tokens length finish did not separate cleanly")

# ---- 6) OpenAI stop string/array parameter
stop_body = {"model": alias, "messages": [{"role": "user", "content": q_simple}],
             "max_tokens": 64, "temperature": 0.0, "top_k": 1, "seed": 1234,
             "enable_thinking": False, "stop": ["42"], "stream": False}
sr = json.loads(chat(stop_body, "stop_param.json"))
sch = sr.get("choices", [{}])[0]
smsg = sch.get("message", {}) or {}
good = (sr.get("model") == alias and sch.get("finish_reason") == "stop" and
        smsg.get("content") == "" and sr.get("usage", {}).get("completion_tokens", 99) <= 4)
print(f"STOP_PARAM finish={sch.get('finish_reason')} content={smsg.get('content')!r} "
      f"completion={sr.get('usage', {}).get('completion_tokens')} {'PASS' if good else 'FAIL'}")
if not good:
    fail("OpenAI stop array parameter did not stop/truncate cleanly")

print("ATHENA_PARITY_HTTP_SUMMARY", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY
  RC_HTTP=$?
  echo "http checks rc=$RC_HTTP"

  # Clean shutdown + stderr sanity.
  kill -TERM "$SERVE_PID" 2>/dev/null || true
  SHUTDOWN_RC=99
  for _ in $(seq 1 150); do
    if ! kill -0 "$SERVE_PID" 2>/dev/null || ps -o stat= -p "$SERVE_PID" 2>/dev/null | grep -q '^Z'; then
      wait "$SERVE_PID"
      SHUTDOWN_RC=$?
      SERVE_PID=""
      break
    fi
    sleep 0.1
  done
  if [ -n "$SERVE_PID" ]; then
    kill -KILL "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
    SERVE_PID=""
    SHUTDOWN_RC=99
  fi
  echo "shutdown rc=$SHUTDOWN_RC"
  if [ "$SHUTDOWN_RC" != 0 ]; then
    echo "FAIL clean shutdown rc=$SHUTDOWN_RC" >&2
    RC_HTTP=1
  fi
  if ! grep -q "SERVE_SHUTDOWN" "$BASE/server.stderr"; then
    echo "FAIL missing SERVE_SHUTDOWN marker" >&2
    RC_HTTP=1
  fi
  if grep -q "SERVE_ERROR\|iris-serve ERROR" "$BASE/server.stderr"; then
    echo "FAIL server log contains error marker" >&2
    RC_HTTP=1
  fi
  if ! grep -q "reasoning_format=deepseek eos_ids=1,106" "$BASE/server.stderr"; then
    echo "FAIL SERVE_READY missing reasoning_format=deepseek / eos_ids incl <turn|>" >&2
    RC_HTTP=1
  fi
fi

if [ "$MODE" = all ] || [ "$MODE" = gates ]; then
  for g in serve_smoke_gate.sh serve_dflash_gate.sh; do
    bash "scripts/$g" >"$BASE/gate_${g%.sh}.log" 2>&1
    grc=$?
    echo "gate=$g rc=$grc $([ $grc = 0 ] && echo PASS || echo FAIL)"
    if [ "$grc" != 0 ]; then
      tail -40 "$BASE/gate_${g%.sh}.log" || true
      RC_GATES=1
    fi
  done
fi

if [ "$MODE" = all ]; then
  if [ "$RC_HTTP" = 0 ] && [ "$RC_GATES" = 0 ]; then
    echo "SERVE_ATHENA_PARITY_GATE PASS"
    exit 0
  fi
  echo "SERVE_ATHENA_PARITY_GATE FAIL (http=$RC_HTTP gates=$RC_GATES)"
  exit 1
elif [ "$MODE" = http ]; then
  [ "$RC_HTTP" = 0 ] && { echo "SERVE_ATHENA_PARITY_HTTP PASS"; exit 0; }
  echo "SERVE_ATHENA_PARITY_HTTP FAIL"; exit 1
else
  [ "$RC_GATES" = 0 ] && { echo "SERVE_ATHENA_PARITY_GATES PASS"; exit 0; }
  echo "SERVE_ATHENA_PARITY_GATES FAIL"; exit 1
fi
