#!/usr/bin/env python3
"""Wave15-C serve client v2: bigger token budget (thinking finishes), full-text grading.

Usage: w15c_serve_client2.py TAG HOST PORT BASE
Writes $BASE/tasks_v2.json.
"""
import json, os, re, sys, time, urllib.request

tag = host = port = base = None


def _init_args(argv):
    global tag, host, port, base, url
    tag, host, port, base = argv[1:5]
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

MAXTOK = 2048
TASKS = [
  ("toolcall", {
    "messages": [{"role": "user", "content":
      "Look up the Manville WSC water bill decision for project athena from last month using the available tool."}],
    "tools": TOOLS, "tool_choice": "auto"}),
  ("classify1", {"messages": [{"role": "user", "content":
    "Classify this customer message as BILLING, TECHNICAL, or OTHER. Reply with exactly one word.\n"
    "Message: 'I was double charged for my December water service and need a refund.'"}]}),
  ("classify2", {"messages": [{"role": "user", "content":
    "Classify this customer message as BILLING, TECHNICAL, or OTHER. Reply with exactly one word.\n"
    "Message: 'My smart meter stopped reporting usage yesterday afternoon.'"}]}),
  ("classify3", {"messages": [{"role": "user", "content":
    "Classify this customer message as BILLING, TECHNICAL, or OTHER. Reply with exactly one word.\n"
    "Message: 'What is your company mission statement? Just curious.'"}]}),
  ("spanish", {"messages": [{"role": "user", "content":
    "Traduce al espanol, devolviendo solo la traduccion sin comentarios:\n"
    "'The water bill is due on the first of the month, and late payments incur a 5% penalty.'"}]}),
  ("math", {"messages": [{"role": "user", "content":
    "Compute 47 * 83 step by step, then give the final number on its own line as: ANSWER: <number>"}]}),
]

MARKERS = ("<|channel>thought", "<turn|>", "<|channel>final", "<|channel>")


def strip_markers(text):
    out = text
    for m in MARKERS:
        out = out.replace(m, "\n")
    return out


def last_word(text):
    # The final answer follows the channel-close marker `<channel|>`; take the LAST
    # category token that appears right after one of those markers.
    m = re.findall(r"<channel\|>\s*(BILLING|TECHNICAL|OTHER)\b", text or "", re.I)
    if m:
        return m[-1].upper()
    # Fallback: last standalone category token anywhere (post-marker-strip).
    tail = strip_markers(text or "").strip()
    m2 = re.findall(r"\b(BILLING|TECHNICAL|OTHER)\b", tail, re.I)
    return m2[-1].upper() if m2 else None


def grade(name, row):
    g = {"finish_reason": row.get("finish_reason")}
    content = row.get("content") or ""
    tool_calls = row.get("tool_calls") or []
    if name == "toolcall":
        called = bool(tool_calls)
        args_valid = False
        args = None
        if called:
            args = tool_calls[0].get("arguments")
            try:
                a = json.loads(args)
                args_valid = isinstance(a, dict) and a.get("project") == "athena" \
                    and "manville" in str(a.get("query", "")).lower()
                args = a
            except Exception:
                args_valid = False
        g.update({"called": called, "args_valid_json": args_valid, "args": args})
    elif name.startswith("classify"):
        exp = {"classify1": "BILLING", "classify2": "TECHNICAL", "classify3": "OTHER"}[name]
        got = last_word(content)
        g.update({"expected": exp, "got": got, "pass": got == exp})
    elif name == "spanish":
        body = strip_markers(content)
        kws = ["factura", "vence", "primer", "penalizaci", "5"]
        hits = [k for k in kws if k in body.lower()]
        g.update({"hits": hits, "n_hits": len(hits), "pass": len(hits) >= 4})
    elif name == "math":
        m = re.findall(r"ANSWER:\s*([0-9][0-9,\.]*)", content)
        ans = m[-1].replace(",", "").rstrip(".") if m else None
        g.update({"answer": ans, "expected": "3901", "pass": ans == "3901"})
    return g


def post(body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read().decode()), time.time() - t0, None
    except Exception as e:
        return None, time.time() - t0, repr(e)


def run_driver():
    out = {}
    for name, spec in TASKS:
        body = {"model": "nemotron", "temperature": 0.6, "max_tokens": MAXTOK}
        for k in ("messages", "tools", "tool_choice"):
            if k in spec:
                body[k] = spec[k]
        obj, dt, err = post(body)
        row = {"name": name, "wall_s": round(dt, 2), "error": err}
        if obj:
            ch = (obj.get("choices") or [{}])[0]
            msg = ch.get("message", {})
            row["finish_reason"] = ch.get("finish_reason")
            row["content"] = msg.get("content") or ""
            row["reasoning_len"] = len(msg.get("reasoning_content") or "")
            row["tool_calls"] = [{"name": (tc.get("function") or {}).get("name"),
                                  "arguments": (tc.get("function") or {}).get("arguments")}
                                 for tc in (msg.get("tool_calls") or [])]
            u = obj.get("usage") or {}
            row["completion_tokens"] = u.get("completion_tokens")
            row["prompt_tokens"] = u.get("prompt_tokens")
            ct = u.get("completion_tokens") or 0
            row["tps"] = round(ct / dt, 2) if dt > 0 else None
        row["grade"] = grade(name, row) if obj else None
        out[name] = row
        g = row["grade"] or {}
        print(f"[{tag}] {name} ok={obj is not None} err={err} wall={dt:.1f}s "
              f"finish={row.get('finish_reason')} grade={json.dumps({k: v for k, v in g.items() if k != 'args'})[:180]}",
              flush=True)
        with open(os.path.join(base, "tasks_v2.json"), "w") as f:
            json.dump(out, f, indent=1)
    print(f"[{tag}] ALL_TASKS_DONE", flush=True)


if __name__ == "__main__":
    _init_args(sys.argv)
    run_driver()
