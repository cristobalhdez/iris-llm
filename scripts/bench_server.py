import os
#!/usr/bin/env python3
"""Benchmark harness for an OpenAI-compatible llama.cpp-style server (baseline rows).

Spawns the server (optionally), measures startup time, prompt reading (~4096 tokens),
5 fixed prompts x N tokens (warmup + measured runs, median), follow-up turn in a long
chat, and peak RSS. Saves everything to JSON + raw response logs.
"""
import argparse, json, math, os, shlex, signal, subprocess, sys, threading, time, urllib.request, urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_prompts import PROMPTS, build_filler

def http_json(url, payload, timeout=900):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    dt = time.perf_counter() - t0
    return json.loads(body), dt

def get_status(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except Exception:
        return None

def post_tokenize(base, content):
    d, _ = http_json(base + "/tokenize", {"content": content}, timeout=60)
    return d["tokens"]

def read_status_field(pid, field):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        return None
    return None

class RssSampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.max_kb = 0
        self.stop = False
    def run(self):
        while not self.stop:
            v = read_status_field(self.pid, "VmRSS")
            if v:
                kb = int(v.split()[0])
                if kb > self.max_kb:
                    self.max_kb = kb
            time.sleep(0.5)

def chat(base, model, messages, max_tokens, cache_prompt, seed=1234, ignore_eos=True):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 50,
        "repeat_penalty": 1.0,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "ignore_eos": ignore_eos,
    }
    resp, wall = http_json(base + "/v1/chat/completions", body)
    return resp, wall

def athena_state():
    try:
        out = subprocess.check_output(["systemctl", "is-active", os.environ["IRIS_PROD_LLM_SERVICE"]] if os.environ.get("IRIS_PROD_LLM_SERVICE") else ["true"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except subprocess.CalledProcessError as e:
        out = (e.output or b"").decode().strip() or "inactive"
    except Exception:
        out = "unknown"
    return out

def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    return xs[n // 2] if n % 2 == 1 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

def summarize_timings(runs):
    keys = ["prompt_n", "prompt_ms", "prompt_per_token_ms", "prompt_per_second",
            "predicted_n", "predicted_ms", "predicted_per_token_ms", "predicted_per_second",
            "cache_n", "draft_n", "draft_n_accepted"]
    out = {}
    for k in keys:
        vals = [r["timings"].get(k) for r in runs if r.get("timings", {}).get(k) is not None]
        if vals:
            out[k] = {"median": median(vals), "values": vals}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-cmd", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-out", default="")
    ap.add_argument("--base-url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="nemotron-3.5-bolt-e4b")
    ap.add_argument("--tasks", default="prompt_reading,prompts,followup")
    ap.add_argument("--prompt-indices", default="0,1,2,3,4")
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--startup-timeout", type=int, default=240)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    result = {"tag": args.tag, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(args),
              "athena_llm_active_at_start": athena_state()}
    raw_log = open(args.raw_out or (args.out + ".raw.jsonl"), "w")

    proc = None
    sampler = None
    lf = None
    if args.server_cmd:
        if os.path.exists(args.log):
            os.remove(args.log)
        lf = open(args.log, "wb")
        t0 = time.perf_counter()
        proc = subprocess.Popen(shlex.split(args.server_cmd), stdout=lf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        # wait for health
        ok = False
        while time.perf_counter() - t0 < args.startup_timeout:
            if proc.poll() is not None:
                raise SystemExit(f"server exited early rc={proc.returncode}; see {args.log}")
            st = get_status(base + "/health")
            if st == 200:
                ok = True
                break
            time.sleep(0.1)
        startup = time.perf_counter() - t0
        if not ok:
            raise SystemExit("server did not become healthy in time")
        result["startup_seconds"] = startup
        result["pid"] = proc.pid
        sampler = RssSampler(proc.pid)
        sampler.start()
        print(f"[startup] {startup:.2f}s pid={proc.pid}", flush=True)
    else:
        # attach: pid not known
        pass

    try:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

        if "prompt_reading" in tasks:
            print("[prompt_reading] calibrating 4096-token prompt...", flush=True)
            # measure chat-template overhead
            small_resp, _ = chat(base, args.model, [{"role": "user", "content": "hi"}], 1, False)
            small_tok = len(post_tokenize(base, "hi"))
            overhead = small_resp["timings"]["prompt_n"] - small_tok
            target = 4096 - overhead
            # build content matching target tokens
            words = build_filler(target + 200).split()
            # binary search word prefix count <= target tokens
            lo, hi = 0, len(words)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                cnt = len(post_tokenize(base, " ".join(words[:mid])))
                if cnt <= target:
                    lo = mid
                else:
                    hi = mid - 1
            content = " ".join(words[:lo])
            cur = len(post_tokenize(base, content))
            # try adding words from the next few to reach exact target
            extra = lo
            while cur < target and extra < len(words):
                cand = content + " " + words[extra]
                c = len(post_tokenize(base, cand))
                if c <= target:
                    content = cand
                    cur = c
                extra += 1
            # also try tiny suffixes
            for suf in [" a", " the", " .", " and", " of", " to"]:
                while cur + len(post_tokenize(base, content + suf)) - cur <= target and cur < target:
                    cand = content + suf
                    c = len(post_tokenize(base, cand))
                    if c > target:
                        break
                    if c == cur:
                        break
                    content = cand
                    cur = c
            msgs = [{"role": "user", "content": content}]
            all_runs = []
            for r in range(args.warmups + args.runs):
                resp, wall = chat(base, args.model, msgs, 1, False, seed=1234)
                tr = {"timings": resp.get("timings", {}), "usage": resp.get("usage", {}), "wall_s": wall}
                raw_log.write(json.dumps({"task": "prompt_reading", "run": r, "timings": tr["timings"], "usage": tr["usage"]}) + "\n")
                all_runs.append(tr)
            measured = all_runs[args.warmups:]
            result["prompt_reading"] = {
                "target_tokens": 4096,
                "actual_prompt_n": [r["timings"].get("prompt_n") for r in all_runs],
                "runs": measured,
                "summary": summarize_timings(measured),
            }
            print("[prompt_reading] prompt_n:", [r["timings"].get("prompt_n") for r in all_runs],
                  "median prompt_per_second:", median([r["timings"].get("prompt_per_second") for r in measured]), flush=True)

        if "prompts" in tasks:
            idxs = [int(x) for x in args.prompt_indices.split(",") if x.strip() != ""]
            prompt_results = []
            for idx in idxs:
                name, text = PROMPTS[idx]
                msgs = [{"role": "user", "content": text}]
                runs = []
                for r in range(args.warmups + args.runs):
                    resp, wall = chat(base, args.model, msgs, args.n_predict, False, seed=1234)
                    tr = {"timings": resp.get("timings", {}), "usage": resp.get("usage", {}),
                          "wall_s": wall, "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason")}
                    raw_log.write(json.dumps({"task": "prompts", "prompt": name, "run": r, "timings": tr["timings"],
                                              "usage": tr["usage"], "wall_s": wall}) + "\n")
                    runs.append(tr)
                measured = runs[args.warmups:]
                summ = summarize_timings(measured)
                prompt_results.append({"index": idx, "name": name, "n_predict": args.n_predict,
                                       "runs": measured, "summary": summ})
                print(f"[prompts] {name}: median t/s={summ.get('predicted_per_second',{}).get('median')} "
                      f"n={summ.get('predicted_n',{}).get('median')} prompt_n={summ.get('prompt_n',{}).get('median')}", flush=True)
            result["prompts"] = prompt_results

        if "followup" in tasks:
            # build a long chat (~2500 tokens of history) and measure a follow-up turn with prefix cache reuse
            long_text = build_filler(1100)
            history = [
                {"role": "user", "content": "We are going to review some notes. Read them carefully.\n\n" + long_text},
                {"role": "assistant", "content": "I have read the notes. What would you like to know?"},
            ]
            msgs1 = history + [{"role": "user", "content": "Summarize the notes in two sentences."}]
            resp1, wall1 = chat(base, args.model, msgs1, 48, True, seed=1234)
            asst = (resp1.get("choices") or [{}])[0].get("message", {}).get("content", "")
            raw_log.write(json.dumps({"task": "followup", "part": 1, "timings": resp1.get("timings", {}),
                                      "usage": resp1.get("usage", {}), "wall_s": wall1}) + "\n")
            msgs2 = msgs1 + [{"role": "assistant", "content": asst},
                             {"role": "user", "content": "Now list the three most important points in the notes."}]
            resp2, wall2 = chat(base, args.model, msgs2, 64, True, seed=1234)
            raw_log.write(json.dumps({"task": "followup", "part": 2, "timings": resp2.get("timings", {}),
                                      "usage": resp2.get("usage", {}), "wall_s": wall2}) + "\n")
            result["followup_long_chat"] = {
                "turn1": {"timings": resp1.get("timings", {}), "usage": resp1.get("usage", {}), "wall_s": wall1},
                "turn2": {"timings": resp2.get("timings", {}), "usage": resp2.get("usage", {}), "wall_s": wall2},
            }
            print("[followup] turn1 prompt_n=%s turn2 prompt_n=%s cache_n=%s" % (
                resp1.get("timings", {}).get("prompt_n"), resp2.get("timings", {}).get("prompt_n"),
                resp2.get("timings", {}).get("cache_n")), flush=True)

    finally:
        if sampler:
            sampler.stop = True
            sampler.join(timeout=2)
            result["peak_rss_kb_sampled"] = sampler.max_kb
        if proc:
            result["peak_rss_kb_vmhwm"] = read_status_field(proc.pid, "VmHWM")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            try:
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            if lf:
                lf.close()
            if args.log and os.path.exists(args.log):
                txt = open(args.log, errors="replace").read()
                memlines = [ln.strip() for ln in txt.splitlines() if any(s in ln for s in
                            ("model buffer size", "KV self size", "compute buffer size", "CUDA", "Vulkan"))]
                result["server_mem_log_lines"] = memlines[-40:]
        raw_log.close()
        result["athena_llm_active_at_end"] = athena_state()
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
        print("[done] wrote", args.out, flush=True)

if __name__ == "__main__":
    main()
