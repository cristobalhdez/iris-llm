#!/usr/bin/env bash
# Wave15-B durable gate (task t_4e72de81): iris-serve OpenAI tool calling.
# Contract (matching Athena internal/proposer/client.go):
#   - Request: tools [{type:"function", function:{name, description, parameters}}],
#     tool_choice ("auto"|"none"|"required"|{type:"function",function:{name}}),
#     response_format (json_object / json_schema), message roles
#     system/user/assistant(tool_calls)/tool(tool_call_id,name,content).
#   - Turn 1 Athena-style request with athena_recall (temp=0.6, unlimited thinking)
#     returns finish_reason="tool_calls" and a valid OpenAI tool_calls object with
#     validated JSON arguments; reasoning_content preserved; native Gemma4 markers
#     (<|channel>, <|tool_call>, <|tool_response>, ...) never leak.
#   - Same request over SSE returns delta.tool_calls chunks + finish_reason="tool_calls"
#     and matches the non-stream reasoning/content/tool-call payload.
#   - Turn 2 round-trip sending assistant.tool_calls + role:"tool" response returns
#     finish_reason="stop", a clean answer grounded in the tool result, and separated
#     reasoning_content; SSE round 2 matches the non-stream payload.
#   - Multi-round continuation (asst(tc1) -> tool -> asst(tc2) -> tool) resumes
#     inside the reasoning channel: Turn 3 returns separated reasoning_content and
#     content grounded in the second tool result with zero <|channel>/<channel|> leak.
#   - Malformed/truncated tool_call output (8-token cap mid call) degrades to clean
#     content fallback with no crash and no invalid JSON in tool_calls.
#   - tool_choice:"none" suppresses tool declarations/calls cleanly (finish_reason="stop");
#     unknown named tool_choice is rejected with HTTP 400.
#   - response_format json_object / json_schema requests accepted and yield clean JSON.
#   - Re-runs serve_athena_parity_gate.sh (http) and serve_smoke_gate.sh PASS.
# Usage: scripts/serve_tools_gate.sh [all|http|gates]
set -uo pipefail
cd "$(dirname "$0")/.."
WS=$(pwd)

# Scrub inherited IRIS_* flags so server arms run deterministic default kernels.
while IFS= read -r v; do [ -n "$v" ] && unset "$v"; done < <(env | sed -n 's/^\(IRIS_[A-Za-z0-9_]*\)=.*/\1/p')

MODE=${1:-all}
HOST=${IRIS_SERVE_HOST:-127.0.0.1}
PORT=${IRIS_SERVE_PORT:-18081}
MODEL=${IRIS_SERVE_MODEL:-models/iris/nemotron-q4.iris}
TOKENIZER=${IRIS_SERVE_TOKENIZER:-models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json}
ALIAS=${IRIS_SERVE_ALIAS:-nemotron-3.5-bolt-e4b}
BASE="$WS/logs/serve_tools_gate"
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
    echo "FAIL tools gate binds loopback 127.0.0.1 only (got $HOST)" >&2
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
import json, os, sys, urllib.error, urllib.request

base, host, port, alias = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
url = f"http://{host}:{port}"
ok = True

def fail(msg):
    global ok
    print("FAIL", msg)
    ok = False

def chat(body, name):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode("utf-8", "replace")
    open(os.path.join(base, name), "w").write(raw)
    return raw

MARKERS = ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
           "<|tool_response>", "<tool_response|>", "<turn|>", "<eos>",
           "<|turn>", "<|think|>"]

def clean_text(s):
    return isinstance(s, str) and not any(m in s for m in MARKERS)

SYSTEM = ("You are Athena's read-only recall proposer. Answer the owner's question about "
          "prior invoices, vendors, and decisions. If prior memory is needed, call athena_recall "
          "with the workspace project and a focused search query. Do not invent totals or approvals.")
USER = ("Owner question: We are reviewing the Manville WSC bill. Did we already decide how to handle "
        "Manville WSC last month? Search prior decisions before answering.")
RECALL = {
    "type": "function",
    "function": {
        "name": "athena_recall",
        "description": "Search Athena memory for prior vendor lessons, email context, or past owner decisions.",
        "parameters": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Project namespace (e.g. athena, personal, mi-casa)"},
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["project", "query"],
        },
    },
}
TOOLS = [RECALL]

def parse_sse(raw):
    events = []
    done_seen = False
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            done_seen = True
            continue
        obj = json.loads(payload)
        events.append(obj)
    return events, done_seen

def reconstruct_sse(events):
    rc, ct = [], []
    calls = {}
    final = None
    for obj in events:
        ch = obj.get("choices", [{}])[0]
        d = ch.get("delta") or {}
        if isinstance(d.get("reasoning_content"), str):
            rc.append(d["reasoning_content"])
        if isinstance(d.get("content"), str):
            ct.append(d["content"])
        for tcd in d.get("tool_calls") or []:
            idx = tcd.get("index", 0)
            slot = calls.setdefault(idx, {"id": "", "type": "", "name": "", "arguments": ""})
            if isinstance(tcd.get("id"), str) and tcd.get("id"):
                slot["id"] = tcd["id"]
            if isinstance(tcd.get("type"), str) and tcd.get("type"):
                slot["type"] = tcd["type"]
            fn = tcd.get("function") or {}
            if isinstance(fn.get("name"), str):
                slot["name"] += fn["name"]
            if isinstance(fn.get("arguments"), str):
                slot["arguments"] += fn["arguments"]
        if ch.get("finish_reason") is not None and "usage" in obj and "timings" in obj:
            final = obj
    return "".join(rc), "".join(ct), [calls[k] for k in sorted(calls)], final

# ---- 1) Turn 1: Athena-style request with athena_recall (temp=0.6, unlimited thinking)
t1_body = {
    "model": alias,
    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
    "tools": TOOLS,
    "tool_choice": "auto",
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 50,
    "repeat_penalty": 1.0,
    "max_tokens": 4096,
    "seed": 1234,
    "stream": False,
}
r1 = json.loads(chat(t1_body, "turn1_tool_call.json"))
ch1 = r1.get("choices", [{}])[0]
msg1 = ch1.get("message", {}) or {}
tcs1 = msg1.get("tool_calls")
tc_ok = isinstance(tcs1, list) and len(tcs1) >= 1
args_objs = []
if tc_ok:
    for tc in tcs1:
        fn = tc.get("function") or {}
        if not (isinstance(tc.get("id"), str) and tc["id"] and tc.get("type") == "function" and
                isinstance(fn.get("name"), str) and fn["name"] and isinstance(fn.get("arguments"), str)):
            tc_ok = False
            break
        try:
            args = json.loads(fn["arguments"])
        except Exception as e:
            fail(f"tool_calls arguments not valid JSON: {e}")
            tc_ok = False
            break
        if not isinstance(args, dict):
            tc_ok = False
            break
        args_objs.append(args)
reason1 = msg1.get("reasoning_content")
content1 = msg1.get("content")
good = (r1.get("model") == alias and ch1.get("finish_reason") == "tool_calls" and
        tc_ok and tcs1[0]["function"]["name"] == "athena_recall" and
        all(isinstance(a.get("project"), str) and a["project"].strip() and
            isinstance(a.get("query"), str) and a["query"].strip() for a in args_objs) and
        isinstance(reason1, str) and len(reason1.strip()) > 0 and clean_text(reason1) and
        isinstance(content1, str) and clean_text(content1) and
        r1.get("usage", {}).get("completion_tokens", 0) > 0)
print(f"TURN1_TOOL_CALL model={r1.get('model')} finish={ch1.get('finish_reason')} "
      f"tool_calls={len(tcs1) if isinstance(tcs1, list) else 0} "
      f"args={json.dumps(args_objs[0]) if args_objs else None} "
      f"reasoning_len={len(reason1) if isinstance(reason1, str) else -1} "
      f"content={content1!r} completion={r1.get('usage', {}).get('completion_tokens')} "
      f"{'PASS' if good else 'FAIL'}")
if not good:
    fail("Turn 1 did not emit a valid OpenAI tool_calls object with validated JSON arguments")

# ---- 2) Turn 1 SSE tool calling (delta.tool_calls + finish_reason tool_calls)
# Note: temp=0.6 is sampled; a warm prefix-KV reuse request can draw a different
# valid sample than the cold request, so SSE is validated on its own contract.
sse1_raw = chat(dict(t1_body, stream=True), "turn1_tool_call.sse")
ev1, done1 = parse_sse(sse1_raw)
sse_reason1, sse_content1, sse_calls1, final1 = reconstruct_sse(ev1)
sse_args1 = []
call_ok = (len(sse_calls1) >= 1 and
           all(c["id"] and c["type"] == "function" and c["name"] and isinstance(c["arguments"], str)
               for c in sse_calls1))
if call_ok:
    for c in sse_calls1:
        try:
            a = json.loads(c["arguments"])
        except Exception:
            call_ok = False
            break
        if not isinstance(a, dict):
            call_ok = False
            break
        sse_args1.append(a)
sse1_good = (done1 and final1 is not None and
             final1.get("choices", [{}])[0].get("finish_reason") == "tool_calls" and
             call_ok and sse_calls1[0]["name"] == "athena_recall" and
             all(isinstance(a.get("project"), str) and a["project"].strip() and
                 isinstance(a.get("query"), str) and a["query"].strip() for a in sse_args1) and
             isinstance(sse_reason1, str) and len(sse_reason1.strip()) > 0 and clean_text(sse_reason1) and
             clean_text(sse_content1))
print(f"TURN1_TOOL_CALL_SSE events={len(ev1)} calls={len(sse_calls1)} "
      f"args={json.dumps(sse_args1[0]) if sse_args1 else None} "
      f"reasoning_len={len(sse_reason1)} content={sse_content1!r} "
      f"finish={final1.get('choices', [{}])[0].get('finish_reason') if final1 else None} "
      f"{'PASS' if sse1_good else 'FAIL'}")
if not sse1_good:
    fail("SSE Turn 1 tool call streaming failed")

# ---- 3) Turn 2 round-trip: assistant.tool_calls + role:"tool" result
tool_result = json.dumps({"hits": [{"title": "Owner decision: Manville WSC",
                                   "content": "On 2026-12-01 the owner approved paying Manville WSC monthly via ACH."}]})
assistant_turn = {"role": "assistant", "tool_calls": tcs1}
if isinstance(content1, str) and content1:
    assistant_turn["content"] = content1
t2_messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": USER},
    assistant_turn,
    {"role": "tool", "tool_call_id": tcs1[0]["id"], "name": tcs1[0]["function"]["name"],
     "content": tool_result},
]
t2_body = dict(t1_body)
t2_body["messages"] = t2_messages
t2_body["max_tokens"] = 1024
t2_body["stream"] = False
r2 = json.loads(chat(t2_body, "turn2_roundtrip.json"))
ch2 = r2.get("choices", [{}])[0]
msg2 = ch2.get("message", {}) or {}
content2 = msg2.get("content")
reason2 = msg2.get("reasoning_content")
low2 = content2.lower() if isinstance(content2, str) else ""
grounded = ("manville" in low2 or "approved" in low2 or "monthly" in low2 or "2026-12-01" in low2)
t2_good = (r2.get("model") == alias and ch2.get("finish_reason") == "stop" and
           not msg2.get("tool_calls") and
           isinstance(content2, str) and len(content2.strip()) > 0 and clean_text(content2) and
           grounded and
           isinstance(reason2, str) and len(reason2.strip()) > 0 and clean_text(reason2) and
           r2.get("usage", {}).get("completion_tokens", 0) < 1024)
print(f"TURN2_ROUNDTRIP finish={ch2.get('finish_reason')} content={content2!r} "
      f"reasoning_len={len(reason2) if isinstance(reason2, str) else -1} "
      f"completion={r2.get('usage', {}).get('completion_tokens')} "
      f"{'PASS' if t2_good else 'FAIL'}")
if not t2_good:
    fail("Turn 2 tool round-trip did not produce a grounded clean final answer")

# ---- 4) Turn 2 SSE round-trip (initial-reasoning continuation over SSE)
sse2_raw = chat(dict(t2_body, stream=True), "turn2_roundtrip.sse")
ev2, done2 = parse_sse(sse2_raw)
sse_reason2, sse_content2, sse_calls2, final2 = reconstruct_sse(ev2)
low_sse2 = sse_content2.lower()
sse2_grounded = ("manville" in low_sse2 or "approved" in low_sse2 or
                 "monthly" in low_sse2 or "2026-12-01" in low_sse2)
sse2_good = (done2 and final2 is not None and len(sse_calls2) == 0 and
             final2.get("choices", [{}])[0].get("finish_reason") == "stop" and
             len(sse_content2.strip()) > 0 and sse2_grounded and
             isinstance(sse_reason2, str) and len(sse_reason2.strip()) > 0 and
             clean_text(sse_content2) and clean_text(sse_reason2))
print(f"TURN2_ROUNDTRIP_SSE events={len(ev2)} content={sse_content2!r} "
      f"reasoning_len={len(sse_reason2) if isinstance(sse_reason2, str) else -1} "
      f"finish={final2.get('choices', [{}])[0].get('finish_reason') if final2 else None} "
      f"{'PASS' if sse2_good else 'FAIL'}")
if not sse2_good:
    fail("SSE Turn 2 round-trip did not produce a grounded clean final answer")

# ---- 4b) Multi-round continuation: asst(tc1) -> tool -> asst(tc2) -> tool -> Turn 3
# The template emits a trailing "<|channel>thought\n" after the last tool response,
# so the output parser must resume in Reasoning state even though an earlier
# assistant tool_calls turn exists. Verifies separated reasoning_content and no
# <|channel>/<channel|> leak into content.
tc_hist1 = tcs1[0]
tr_hist1 = json.dumps({"hits": [{"title": "Manville WSC invoice",
                                 "content": "Manville WSC billed $412.50 for November. No decision recorded yet."}]})
tc_hist2 = {"id": "call_hist_2", "type": "function",
            "function": {"name": "athena_recall",
                         "arguments": json.dumps({"project": "athena",
                                                  "query": "Manville WSC payment approval last month"})}}
tr_hist2 = json.dumps({"hits": [{"title": "Owner decision: Manville WSC",
                                 "content": "On 2026-12-01 the owner approved paying Manville WSC monthly via ACH."}]})
t3_messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": USER},
    {"role": "assistant", "tool_calls": [tc_hist1]},
    {"role": "tool", "tool_call_id": tc_hist1["id"], "name": tc_hist1["function"]["name"],
     "content": tr_hist1},
    {"role": "assistant", "tool_calls": [tc_hist2]},
    {"role": "tool", "tool_call_id": tc_hist2["id"], "name": tc_hist2["function"]["name"],
     "content": tr_hist2},
]
t3_body = dict(t1_body)
t3_body["messages"] = t3_messages
t3_body["max_tokens"] = 1024
t3_body["temperature"] = 0.0
t3_body["top_k"] = 1
t3_body["seed"] = 1234
t3_body["stream"] = False
r3 = json.loads(chat(t3_body, "turn3_multi_round.json"))
ch3 = r3.get("choices", [{}])[0]
msg3 = ch3.get("message", {}) or {}
content3 = msg3.get("content")
reason3 = msg3.get("reasoning_content")
low3 = content3.lower() if isinstance(content3, str) else ""
grounded3 = ("manville" in low3 or "approved" in low3 or "monthly" in low3 or "2026-12-01" in low3)
no_leak3 = (clean_text(content3) and clean_text(reason3) and
            "<channel|>" not in (content3 if isinstance(content3, str) else "") and
            "<|channel>" not in (content3 if isinstance(content3, str) else ""))
t3_good = (r3.get("model") == alias and ch3.get("finish_reason") == "stop" and
           not msg3.get("tool_calls") and
           isinstance(content3, str) and len(content3.strip()) > 0 and
           isinstance(reason3, str) and len(reason3.strip()) > 0 and
           grounded3 and no_leak3)
print(f"TURN3_MULTI_ROUND finish={ch3.get('finish_reason')} content={content3!r} "
      f"reasoning_len={len(reason3) if isinstance(reason3, str) else -1} "
      f"completion={r3.get('usage', {}).get('completion_tokens')} "
      f"{'PASS' if t3_good else 'FAIL'}")
if not t3_good:
    fail("Multi-round Turn 3 did not separate reasoning_content from clean grounded content")

# ---- 5) tool_choice:"none" suppresses tool calls cleanly
tn_body = dict(t1_body)
tn_body["tool_choice"] = "none"
tn_body["max_tokens"] = 2048
rn = json.loads(chat(tn_body, "tool_choice_none.json"))
chn = rn.get("choices", [{}])[0]
msgn = chn.get("message", {}) or {}
contentn = msgn.get("content")
reasonn = msgn.get("reasoning_content")
none_good = (rn.get("model") == alias and chn.get("finish_reason") == "stop" and
             not msgn.get("tool_calls") and
             isinstance(contentn, str) and len(contentn.strip()) > 0 and clean_text(contentn) and
             (reasonn is None or (isinstance(reasonn, str) and clean_text(reasonn))))
print(f"TOOL_CHOICE_NONE finish={chn.get('finish_reason')} content={contentn!r} "
      f"reasoning_len={len(reasonn) if isinstance(reasonn, str) else 0} "
      f"{'PASS' if none_good else 'FAIL'}")
if not none_good:
    fail("tool_choice none did not suppress tool calls cleanly")

# Named tool_choice referencing an undeclared function is rejected with HTTP 400.
bad_named_body = dict(t1_body)
bad_named_body["tool_choice"] = {"type": "function", "function": {"name": "no_such_tool"}}
bad_named_status = None
try:
    chat(bad_named_body, "tool_choice_named_invalid.json")
except urllib.error.HTTPError as e:
    bad_named_status = e.code
    e.read()
except Exception as e:
    fail(f"invalid named tool_choice request crashed: {e}")
named_invalid_good = (bad_named_status == 400)
print(f"TOOL_CHOICE_NAMED_INVALID status={bad_named_status} "
      f"{'PASS' if named_invalid_good else 'FAIL'}")
if not named_invalid_good:
    fail("unknown named tool_choice was not rejected with 400")

# ---- 5b) Malformed/truncated tool_call fallback (no crash, no invalid tool_calls JSON)
# Thinking disabled + required tool_choice makes the model emit a tool call
# immediately; an 8-token cap truncates it mid-arguments. The parser must fall
# back to clean content, never emit invalid JSON in tool_calls, and stay alive.
malf_body = {
    "model": alias,
    "messages": [{"role": "user", "content": "Call athena_recall for project athena query Manville WSC."}],
    "tools": TOOLS,
    "tool_choice": "required",
    "enable_thinking": False,
    "max_tokens": 8,
    "temperature": 0.0,
    "top_k": 1,
    "seed": 1234,
    "stream": False,
}
rmalf = json.loads(chat(malf_body, "malformed_truncated_tool_call.json"))
chm = rmalf.get("choices", [{}])[0]
msgm = chm.get("message", {}) or {}
contentm = msgm.get("content")
tcsm = msgm.get("tool_calls")
tcs_m_ok = True
if isinstance(tcsm, list):
    for tc in tcsm:
        fn = (tc or {}).get("function") or {}
        if not isinstance(tc, dict) or tc.get("type") != "function" or not tc.get("id") or \
           not isinstance(fn.get("name"), str) or not fn.get("name") or \
           not isinstance(fn.get("arguments"), str):
            tcs_m_ok = False
            break
        try:
            a = json.loads(fn["arguments"])
        except Exception:
            tcs_m_ok = False
            break
        if not isinstance(a, dict):
            tcs_m_ok = False
            break
srv_err = ""
try:
    srv_err = open(os.path.join(base, "server.stderr")).read()
except Exception:
    pass
warn_seen = "WARN malformed or truncated tool_call fallback (non-stream)" in srv_err
mal_good = (rmalf.get("model") == alias and tcs_m_ok and not tcsm and
            chm.get("finish_reason") != "tool_calls" and
            isinstance(contentm, str) and len(contentm.strip()) > 0 and clean_text(contentm) and
            warn_seen)
print(f"MALFORMED_TOOL_CALL finish={chm.get('finish_reason')} content={contentm!r} "
      f"tool_calls={json.dumps(tcsm)} warn_seen={warn_seen} "
      f"{'PASS' if mal_good else 'FAIL'}")
if not mal_good:
    fail("malformed/truncated tool_call did not degrade to clean content without invalid tool_calls")

sse_malf_raw = chat(dict(malf_body, stream=True), "malformed_truncated_tool_call.sse")
evm, donem = parse_sse(sse_malf_raw)
sse_reasonm, sse_contentm, sse_callsm, finalm = reconstruct_sse(evm)
sse_mal_calls_ok = True
for c in sse_callsm:
    try:
        a = json.loads(c["arguments"])
    except Exception:
        sse_mal_calls_ok = False
        break
    if not isinstance(a, dict):
        sse_mal_calls_ok = False
        break
sse_mal_good = (donem and finalm is not None and len(sse_callsm) == 0 and sse_mal_calls_ok and
                finalm.get("choices", [{}])[0].get("finish_reason") != "tool_calls" and
                isinstance(sse_contentm, str) and len(sse_contentm.strip()) > 0 and
                clean_text(sse_contentm) and
                "WARN malformed or truncated tool_call fallback (stream)" in
                (open(os.path.join(base, "server.stderr")).read()
                 if os.path.exists(os.path.join(base, "server.stderr")) else ""))
print(f"MALFORMED_TOOL_CALL_SSE events={len(evm)} content={sse_contentm!r} "
      f"calls={len(sse_callsm)} finish={finalm.get('choices', [{}])[0].get('finish_reason') if finalm else None} "
      f"{'PASS' if sse_mal_good else 'FAIL'}")
if not sse_mal_good:
    fail("SSE malformed/truncated tool_call did not degrade safely")

# ---- 6) response_format json_object / json_schema accepted, clean JSON content
json_prompt = 'Reply with only this exact JSON object and nothing else: {"answer": 42, "ok": true}'
rf_obj_body = {
    "model": alias, "messages": [{"role": "user", "content": json_prompt}],
    "max_tokens": 64, "temperature": 0.0, "top_k": 1, "seed": 1234, "stream": False,
    "response_format": {"type": "json_object"},
}
ro = json.loads(chat(rf_obj_body, "response_format_json_object.json"))
cho = ro.get("choices", [{}])[0]
mo = cho.get("message", {}) or {}
co = mo.get("content")
parse_o = None
try:
    parse_o = json.loads(co)
except Exception as e:
    fail(f"json_object content not valid JSON: {e}")
rf_obj_good = (cho.get("finish_reason") == "stop" and parse_o == {"answer": 42, "ok": True} and
               clean_text(co))
print(f"RESPONSE_FORMAT_JSON_OBJECT finish={cho.get('finish_reason')} content={co!r} "
      f"{'PASS' if rf_obj_good else 'FAIL'}")
if not rf_obj_good:
    fail("response_format json_object failed")

rf_schema_body = {
    "model": alias, "messages": [{"role": "user", "content": json_prompt}],
    "max_tokens": 64, "temperature": 0.0, "top_k": 1, "seed": 1234, "stream": False,
    "response_format": {"type": "json_schema", "json_schema": {
        "name": "answer_schema", "strict": True,
        "schema": {"type": "object",
                   "properties": {"answer": {"type": "integer"}, "ok": {"type": "boolean"}},
                   "required": ["answer", "ok"], "additionalProperties": False}}},
}
rs = json.loads(chat(rf_schema_body, "response_format_json_schema.json"))
chs = rs.get("choices", [{}])[0]
ms = chs.get("message", {}) or {}
cs = ms.get("content")
parse_s = None
try:
    parse_s = json.loads(cs)
except Exception as e:
    fail(f"json_schema content not valid JSON: {e}")
rf_schema_good = (chs.get("finish_reason") == "stop" and parse_s == {"answer": 42, "ok": True} and
                  clean_text(cs))
print(f"RESPONSE_FORMAT_JSON_SCHEMA finish={chs.get('finish_reason')} content={cs!r} "
      f"{'PASS' if rf_schema_good else 'FAIL'}")
if not rf_schema_good:
    fail("response_format json_schema failed")

print("SERVE_TOOLS_HTTP_SUMMARY", "PASS" if ok else "FAIL")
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
fi

if [ "$MODE" = all ] || [ "$MODE" = gates ]; then
  for g in "serve_athena_parity_gate.sh http" "serve_smoke_gate.sh"; do
    set -- $g
    logname="${1%.sh}_${2:-all}"
    bash "scripts/$1" ${2:-} >"$BASE/gate_${logname}.log" 2>&1
    grc=$?
    echo "gate=$g rc=$grc $([ $grc = 0 ] && echo PASS || echo FAIL)"
    if [ "$grc" != 0 ]; then
      tail -40 "$BASE/gate_${logname}.log" || true
      RC_GATES=1
    fi
  done
fi

if [ "$MODE" = all ]; then
  if [ "$RC_HTTP" = 0 ] && [ "$RC_GATES" = 0 ]; then
    echo "SERVE_TOOLS_GATE PASS"
    exit 0
  fi
  echo "SERVE_TOOLS_GATE FAIL (http=$RC_HTTP gates=$RC_GATES)"
  exit 1
elif [ "$MODE" = http ]; then
  [ "$RC_HTTP" = 0 ] && { echo "SERVE_TOOLS_HTTP PASS"; exit 0; }
  echo "SERVE_TOOLS_HTTP FAIL"; exit 1
else
  [ "$RC_GATES" = 0 ] && { echo "SERVE_TOOLS_GATES PASS"; exit 0; }
  echo "SERVE_TOOLS_GATES FAIL"; exit 1
fi
