#!/usr/bin/env python3
"""Wave15-C serve client: Athena-style tasks against one running iris-serve.

Writes $BASE/tasks.json with per-task response + grading fields.
Usage: w15c_serve_client.py TAG HOST PORT BASE
"""
import json, os, sys, time, urllib.request, urllib.error

tag, host, port, base = sys.argv[1:5]
url = f"http://{host}:{port}/v1/chat/completions"

TOOLS = [{
  "type": "function",
  "function": {
    "name": "query_water_bill",
    "description": "Query a municipal water bill decision for a project by month or text query.",
    "parameters": {
      "type": "object",
      "properties": {
        "project": {"type": "string", "description": "Project name"},
        "query": {"type": "string", "description": "Free-text query about the bill"}
      },
      "required": ["project", "query"]
    }
  }
}]

TASKS = [
  ("toolcall", {
    "messages": [{"role": "user", "content":
      "Look up the Manville WSC water bill decision for project athena from last month using the available tool."}],
    "tools": TOOLS, "tool_choice": "auto", "max_tokens": 512, "temp": 0.6}),
  ("classify1", {"messages": [{"role": "user", "content":
    "Classify this customer message as BILLING, TECHNICAL, or OTHER. Reply with exactly one word.\n"
    "Message: 'I was double charged for my December water service and need a refund.'"}],
    "max_tokens": 256, "temp": 0.6}),
  ("classify2", {"messages": [{"role": "user", "content":
    "Classify this customer message as BILLING, TECHNICAL, or OTHER. Reply with exactly one word.\n"
    "Message: 'My smart meter stopped reporting usage yesterday afternoon.'"}],
    "max_tokens": 256, "temp": 0.6}),
  ("classify3", {"messages": [{"role": "user", "content":
    "Classify this customer message as BILLING, TECHNICAL, or OTHER. Reply with exactly one word.\n"
    "Message: 'What is your company mission statement? Just curious.'"}],
    "max_tokens": 256, "temp": 0.6}),
  ("spanish", {"messages": [{"role": "user", "content":
    "Traduce al espanol, devolviendo solo la traduccion sin comentarios:\n"
    "'The water bill is due on the first of the month, and late payments incur a 5% penalty.'"}],
    "max_tokens": 256, "temp": 0.6}),
  ("math", {"messages": [{"role": "user", "content":
    "Compute 47 * 83 step by step, then give the final number on its own line as: ANSWER: <number>"}],
    "max_tokens": 800, "temp": 0.6}),
]

def post(body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=420) as r:
            obj = json.loads(r.read().decode())
            return obj, time.time() - t0, None
    except Exception as e:
        return None, time.time() - t0, repr(e)

out = {}
for name, spec in TASKS:
    body = {"model": "nemotron", "temperature": spec["temp"], "max_tokens": spec["max_tokens"]}
    for k in ("messages", "tools", "tool_choice"):
        if k in spec:
            body[k] = spec[k]
    obj, dt, err = post(body)
    row = {"name": name, "wall_s": round(dt, 2), "error": err}
    if obj:
        ch = (obj.get("choices") or [{}])[0]
        msg = ch.get("message", {})
        row["finish_reason"] = ch.get("finish_reason")
        row["content"] = (msg.get("content") or "")[:400]
        row["reasoning_len"] = len(msg.get("reasoning_content") or "")
        row["tool_calls"] = [{"name": (tc.get("function") or {}).get("name"),
                              "arguments": (tc.get("function") or {}).get("arguments")}
                             for tc in (msg.get("tool_calls") or [])]
        u = obj.get("usage") or {}
        row["completion_tokens"] = u.get("completion_tokens")
        row["prompt_tokens"] = u.get("prompt_tokens")
        ct = u.get("completion_tokens") or 0
        row["tps"] = round(ct / dt, 2) if dt > 0 else None
    out[name] = row
    print(f"[{tag}] {name} ok={obj is not None} err={err} wall={dt:.1f}s", flush=True)
    with open(os.path.join(base, "tasks.json"), "w") as f:
        json.dump(out, f, indent=1)
print(f"[{tag}] ALL_TASKS_DONE", flush=True)
