#!/usr/bin/env python3
import json, re, glob, os

WS = os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".worktrees/t_d7b59065/logs_eval")
EXPECT_CLASS = {"classify1": "BILLING", "classify2": "TECHNICAL", "classify3": "OTHER"}
summary = {}
for path in sorted(glob.glob(f"{WS}/*/tasks.json")):
    tag = path.split("/")[-2]
    t = json.load(open(path))
    row = {}
    tps = [v["tps"] for v in t.values() if v.get("tps")]
    row["tps_range"] = f"{min(tps):.1f}-{max(tps):.1f}" if tps else None
    # toolcall
    tc = t["toolcall"]
    args_ok = False; called = None; args_obj = None
    for c in tc.get("tool_calls", []):
        called = c.get("name")
        try:
            args_obj = json.loads(c.get("arguments") or "")
            args_ok = isinstance(args_obj, dict)
        except Exception:
            args_ok = False
    row["toolcall"] = {"finish": tc.get("finish_reason"), "called": called,
                       "args_valid_json": args_ok, "args": args_obj,
                       "wall_s": tc.get("wall_s")}
    # classification
    cls = {}
    for k, exp in EXPECT_CLASS.items():
        content = (t[k].get("content") or "").upper()
        got = next((w for w in ("BILLING", "TECHNICAL", "OTHER") if w in content), None)
        # strip reasoning markers
        cls[k] = {"expected": exp, "got": got, "pass": got == exp,
                  "head": (t[k].get("content") or "")[:80].replace("\n", " | ")}
    row["classify"] = cls
    row["classify_pass"] = sum(1 for v in cls.values() if v["pass"])
    # spanish
    sp = t["spanish"].get("content") or ""
    low = sp.lower()
    keys = ["factura", "mes", "penalizacion", "penalización", "5%"]
    hit = [k for k in keys if k in low]
    row["spanish"] = {"hits": hit, "n_hits": len(hit), "len": len(sp),
                      "text": sp[:200].replace("\n", " | ")}
    # math
    ma = t["math"].get("content") or ""
    m = re.findall(r"ANSWER:\s*([0-9,\.]+)", ma)
    row["math"] = {"answer": m[-1] if m else None, "expected": "3901",
                   "pass": bool(m) and m[-1].replace(",", "") == "3901",
                   "text_tail": ma[-160:].replace("\n", " | ")}
    summary[tag] = row
    print(tag, json.dumps(row, indent=1, ensure_ascii=False))
with open(f"{WS}/graded.json", "w") as f:
    json.dump(summary, f, indent=1, ensure_ascii=False)
print("GRADED")
