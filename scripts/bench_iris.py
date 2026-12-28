#!/usr/bin/env python3
"""Benchmark our iris-run CLI on the same fixed prompts as the llama.cpp baseline."""
import argparse, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IRIS = ROOT + "/build/iris-run"
MODEL = "models/iris/nemotron-q8.iris"
TOKJSON = ROOT + "/models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from bench_prompts import PROMPTS, build_filler
from tokenizers import Tokenizer

def render_chat_single(text, think=True):
    # mirrors Tokenizer::render_chat for a single user message
    out = "<bos>"
    if think:
        out += "<|turn>system\n<|think|>\n<turn|>\n"
    out += "<|turn>user\n" + text.strip() + "<turn|>\n"
    out += "<|turn>model\n"
    return out

def run_iris(chat_user, n_predict, think=1, max_seq=8192, extra=None, timeout=1200):
    cmd = [IRIS, "--model", MODEL, "--tokenizer", TOKJSON,
           "--chat-user", chat_user, "--think", str(think),
           "--n-predict", str(n_predict),
           "--temp", "0.6", "--top-p", "0.95", "--top-k", "50", "--min-p", "0.05",
           "--repeat-penalty", "1.0", "--seed", "1234", "--ignore-eos", "1",
           "--max-seq", str(max_seq), "--quiet"]
    if extra: cmd = extra + cmd
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"iris-run failed rc={r.returncode}\n{r.stderr[-1500:]}")
    tim = None; load = None
    for ln in r.stdout.splitlines():
        if ln.startswith("TIMINGS "):
            tim = {k: float(v) for k, v in (p.split("=") for p in ln.split()[1:])}
        if ln.startswith("LOAD "):
            load = {k: float(v) for k, v in (p.split("=") for p in ln.split()[1:])}
    return {"timings": tim, "load": load, "wall_s": wall}

def median(xs):
    xs = sorted(xs); n = len(xs)
    return xs[n//2] if n % 2 else 0.5 * (xs[n//2-1] + xs[n//2])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="baselines/bench/iris_bench.json")
    ap.add_argument("--mode", default="all")  # startup,prompts,prompt_reading,all
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=512)
    a = ap.parse_args()
    res = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "bin": IRIS, "model": MODEL}
    tok = Tokenizer.from_file(TOKJSON)
    modes = [m.strip() for m in a.mode.split(",") if m.strip()]
    def has(m): return "all" in modes or m in modes

    if has("startup"):
        # startup: short command, time from spawn to first TIMINGS line (includes model+tokenizer load + 1 token)
        row = run_iris("Say hi.", 1, extra=[])
        res["startup"] = {"wall_s": row["wall_s"], "load": row["load"], "timings": row["timings"]}
        print("[startup]", res["startup"], flush=True)

    if has("prompts"):
        rows = []
        for idx, (name, text) in enumerate(PROMPTS):
            # warmup
            run_iris(text, 16 if False else a.n_predict, extra=[]) if False else run_iris(text, 16)
            runs = []
            for r in range(a.runs):
                out = run_iris(text, a.n_predict)
                runs.append(out)
                print(f"[prompts] {name} run {r}: prompt_n={out['timings']['prompt_n']:.0f} "
                      f"prefill_tps={out['timings']['prefill_tps']:.2f} gen_tps={out['timings']['gen_tps']:.2f}", flush=True)
            row = {
                "name": name, "n_predict": a.n_predict,
                "prompt_n": runs[0]["timings"]["prompt_n"],
                "prefill_tps": median([r["timings"]["prefill_tps"] for r in runs]),
                "prefill_ms": median([r["timings"]["prefill_ms"] for r in runs]),
                "gen_tps": median([r["timings"]["gen_tps"] for r in runs]),
                "gen_ms": median([r["timings"]["gen_ms"] for r in runs]),
                "pred_n": median([r["timings"]["pred_n"] for r in runs]),
                "wall_s_median": median([r["wall_s"] for r in runs]),
            }
            rows.append(row)
            print(f"[prompts] {name}: prefill_tps={row['prefill_tps']:.2f} gen_tps={row['gen_tps']:.2f} pred_n={row['pred_n']:.0f}", flush=True)
        res["prompts"] = rows

    if has("prompt_reading"):
        # calibrate user content so the rendered chat prompt is 4096 tokens (including bos)
        target_user_tokens = 4096 - 10  # template overhead estimate (bos + system/think + turn markers ~9-10)
        def prompt_tokens(content):
            s = render_chat_single(content, True)
            return len(tok.encode(s, add_special_tokens=False).ids)
        words = build_filler(target_user_tokens + 400).split()
        lo, hi = 0, len(words)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if prompt_tokens(" ".join(words[:mid])) <= 4096: lo = mid
            else: hi = mid - 1
        content = " ".join(words[:lo])
        cur = prompt_tokens(content)
        k = lo
        while cur < 4096 and k < len(words):
            cand = content + " " + words[k]
            c = prompt_tokens(cand)
            if c <= 4096: content, cur = cand, c
            k += 1
        for suf in [" a", " the", ".", " x", " y"]:
            while cur < 4096:
                cand = content + suf
                c = prompt_tokens(cand)
                if c > 4096 or c == cur: break
                content, cur = cand, c
        pf = ROOT + "/logs/iris_prompt_reading.txt"
        with open(pf, "w") as f: f.write(content)
        runs = []
        n_runs = 1
        try:
            for r in range(n_runs):
                cmd = [IRIS, "--model", MODEL, "--tokenizer", TOKJSON, "--prompt-file", pf,
                       "--think", "1", "--n-predict", "1", "--temp", "0.6", "--top-p", "0.95",
                       "--top-k", "50", "--seed", "1234", "--ignore-eos", "1", "--max-seq", "4608", "--quiet"]
                t0 = time.perf_counter()
                pr = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
                wall = time.perf_counter() - t0
                for ln in pr.stdout.splitlines():
                    if ln.startswith("TIMINGS "):
                        t = {k: float(v) for k, v in (p.split("=") for p in ln.split()[1:])}
                        runs.append({"timings": t, "wall_s": wall})
                print(f"[prompt_reading] run {r}: {runs[-1]['timings']}", flush=True)
        except Exception as e:
            res["prompt_reading"] = {"error": str(e), "calibrated_len": cur}
            print("[prompt_reading] FAILED:", e, flush=True)
        else:
            res["prompt_reading"] = {"calibrated_len": cur, "runs": runs}
    with open(ROOT + "/" + a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("[done] wrote", a.out, flush=True)

if __name__ == "__main__":
    main()
