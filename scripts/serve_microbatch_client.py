#!/usr/bin/env python3
"""Concurrent chat-completion client for serve_microbatch_gate.sh.
Usage: serve_microbatch_client.py HOST PORT OUTDIR REQ.json [REQ.json ...]
Sends all requests barrier-aligned in parallel and writes resp_<i>.json + result.json.
"""
import json, os, sys, threading, time, urllib.request

host, port = sys.argv[1], int(sys.argv[2])
outdir = sys.argv[3]
reqfiles = sys.argv[4:]
os.makedirs(outdir, exist_ok=True)

barrier = threading.Barrier(len(reqfiles))
results = [None] * len(reqfiles)
times = [0.0] * len(reqfiles)
errors = [None] * len(reqfiles)


def worker(i, path):
    body = open(path, "rb").read()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    barrier.wait()
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            results[i] = r.read()
    except Exception as e:  # noqa: BLE001
        errors[i] = repr(e)
    times[i] = time.time() - t0


threads = [threading.Thread(target=worker, args=(i, p)) for i, p in enumerate(reqfiles)]
for t in threads:
    t.start()
t_wall0 = time.time()
for t in threads:
    t.join()
wall = time.time() - t_wall0
for i in range(len(reqfiles)):
    if results[i] is not None:
        open(os.path.join(outdir, f"resp_{i}.json"), "wb").write(results[i])
summary = {
    "wall_s": wall,
    "times_s": times,
    "errors": [e for e in errors if e],
    "ok": all(e is None for e in errors) and all(r is not None for r in results),
}
open(os.path.join(outdir, "result.json"), "w").write(json.dumps(summary))
for e in summary["errors"]:
    print(f"ERR: {e}", file=sys.stderr)
print(json.dumps(summary))
sys.exit(0 if summary["ok"] else 1)
