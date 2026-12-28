#!/usr/bin/env python3
"""Single tool-call probe against a running iris-serve (Wave15-B build).

Usage: w15c_toolcall_probe.py TAG HOST PORT BASE
Appends {tag: result} to $BASE/toolcall.jsonl (JSON per line).
"""
import json, os, sys, time, urllib.request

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

body = {
    "model": "nemotron", "temperature": 0.6, "max_tokens": 2048,
    "messages": [{"role": "user", "content":
        "Look up the Manville WSC water bill decision for project athena from last month using the available tool."}],
    "tools": TOOLS, "tool_choice": "auto",
}
data = json.dumps(body).encode()
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
t0 = time.time()
out = {"tag": tag, "wall_s": None, "error": None}
try:
    with urllib.request.urlopen(req, timeout=900) as r:
        obj = json.loads(r.read().decode())
    ch = (obj.get("choices") or [{}])[0]
    msg = ch.get("message", {})
    u = obj.get("usage") or {}
    tcs = msg.get("tool_calls") or []
    args_ok = False
    args = None
    if tcs:
        try:
            a = json.loads(tcs[0]["function"].get("arguments") or "")
            args_ok = isinstance(a, dict) and a.get("project") == "athena" \
                and "manville" in str(a.get("query", "")).lower()
            args = a
        except Exception:
            args_ok = False
    ct = u.get("completion_tokens") or 0
    out.update({
        "finish_reason": ch.get("finish_reason"),
        "called": bool(tcs),
        "call_name": (tcs[0]["function"].get("name") if tcs else None),
        "args_valid": args_ok, "args": args,
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "tps": round(ct / (time.time() - t0), 2) if ct else None,
        "content_head": (msg.get("content") or "")[:120],
    })
except Exception as e:
    out["error"] = repr(e)
out["wall_s"] = round(time.time() - t0, 2)
print(f"[{tag}] called={out.get('called')} args_valid={out.get('args_valid')} "
      f"finish={out.get('finish_reason')} wall={out['wall_s']}s err={out['error']}", flush=True)
with open(os.path.join(base, "toolcall.jsonl"), "a") as f:
    f.write(json.dumps(out) + "\n")
