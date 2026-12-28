import os
#!/usr/bin/env python3
"""Expanded baseline matrix: context sizes, prompt lengths, thinking levels, reasoning effort."""
import argparse, json, os, shlex, signal, subprocess, sys, threading, time, urllib.request, urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_prompts import PROMPTS, build_filler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = ROOT + "/baselines/llama.cpp/build/bin/llama-server"
MODEL = os.path.join(os.environ.get("IRIS_MODELS_DIR", os.path.expanduser("~/models")), "nemotron-3.5-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf")
BASE = (f"{BIN} -m {MODEL} --alias nemotron-3.5-bolt-e4b --no-webui -ngl 99 -fa on -np 1 "
        f"-ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --jinja --reasoning-format deepseek "
        f"--temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.0 --host 127.0.0.1 --port 18081 --seed 1234")
BASE_URL = "http://127.0.0.1:18081"

def http_json(path, payload, timeout=900):
    req = urllib.request.Request(BASE_URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body), time.perf_counter() - t0

def get_status(timeout=3):
    try:
        with urllib.request.urlopen(BASE_URL + "/health", timeout=timeout) as r:
            return r.status
    except Exception:
        return None

def athena_state():
    try:
        out = subprocess.check_output(["systemctl", "is-active", os.environ["IRIS_PROD_LLM_SERVICE"]] if os.environ.get("IRIS_PROD_LLM_SERVICE") else ["true"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except subprocess.CalledProcessError as e:
        out = (e.output or b"").decode().strip() or "inactive"
    except Exception:
        out = "unknown"
    return out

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
        self.pid = pid; self.max_kb = 0; self.stop = False
    def run(self):
        while not self.stop:
            v = read_status_field(self.pid, "VmRSS")
            if v:
                kb = int(v.split()[0]); self.max_kb = max(self.max_kb, kb)
            time.sleep(0.5)

class Server:
    def __init__(self, extra_flags, log_path):
        self.log_path = log_path
        if os.path.exists(log_path): os.remove(log_path)
        self.lf = open(log_path, "wb")
        self.cmd = BASE + " " + extra_flags
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(shlex.split(self.cmd), stdout=self.lf, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        self.startup_s = None
        while time.perf_counter() - t0 < 240:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited rc={self.proc.returncode}")
            if get_status() == 200:
                self.startup_s = time.perf_counter() - t0
                break
            time.sleep(0.1)
        if self.startup_s is None: raise RuntimeError("server not healthy")
        self.sampler = RssSampler(self.proc.pid); self.sampler.start()
    def stop(self):
        self.sampler.stop = True; self.sampler.join(timeout=2)
        try: os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except Exception: pass
        try: self.proc.wait(timeout=15)
        except Exception:
            try: os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except Exception: pass
        self.lf.close()
        self.vmhwm = read_status_field(self.proc.pid, "VmHWM") if self.proc.pid else None
    def mem_lines(self):
        try:
            txt = open(self.log_path, errors="replace").read()
        except Exception:
            return []
        keys = ("model buffer size", "KV self size", "compute buffer size", "kv_cache", "KV cache", "n_ctx", "buffer size")
        return [ln.strip() for ln in txt.splitlines() if any(k in ln for k in keys)][-30:]

def calibrate(base, overhead, target_tokens):
    """Build a single user-message content whose tokenized length is <= target (closest)."""
    target = target_tokens - overhead
    words = build_filler(target + 300).split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cnt = len(http_json("/tokenize", {"content": " ".join(words[:mid])})[0]["tokens"])
        if cnt <= target: lo = mid
        else: hi = mid - 1
    content = " ".join(words[:lo])
    cur = len(http_json("/tokenize", {"content": content})[0]["tokens"])
    k = lo
    while cur < target and k < len(words):
        cand = content + " " + words[k]
        c = len(http_json("/tokenize", {"content": cand})[0]["tokens"])
        if c <= target: content, cur = cand, c
        k += 1
    return content, cur

def chat_request(base, messages, max_tokens, cache_prompt=False, ignore_eos=True, seed=1234, extra=None):
    body = {"model": "nemotron-3.5-bolt-e4b", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.6, "top_p": 0.95, "top_k": 50, "repeat_penalty": 1.0,
            "seed": seed, "cache_prompt": cache_prompt, "ignore_eos": ignore_eos}
    if extra: body.update(extra)
    return http_json("/v1/chat/completions", body)

def analyze_response(resp, tok):
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message", {})
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    def ntok(s):
        return len(tok.encode(s, add_special_tokens=False).ids) if s else 0
    return {"completion_tokens": resp.get("usage", {}).get("completion_tokens"),
            "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
            "finish_reason": ch.get("finish_reason"),
            "has_reasoning": "reasoning_content" in msg,
            "reasoning_chars": len(reasoning), "reasoning_tokens": ntok(reasoning),
            "content_chars": len(content), "content_tokens": ntok(content),
            "timings": resp.get("timings", {})}

def median(xs):
    xs = sorted([x for x in xs if x is not None])
    if not xs: return None
    n = len(xs); return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

def section_context(tok, outdir, rawf):
    rows = []
    for c in [2048, 4096, 8192, 16384, 32768]:
        tag = f"ctx{c}"
        print(f"[context] c={c}", flush=True)
        srv = Server(f"-c {c} --reasoning-budget -1", f"{outdir}/{tag}_server.log")
        row = {"c": c, "startup_s": srv.startup_s}
        try:
            # chat template overhead
            small_resp, _ = chat_request(BASE_URL, [{"role": "user", "content": "hi"}], 1)
            overhead = small_resp["timings"]["prompt_n"] - len(http_json("/tokenize", {"content": "hi"})[0]["tokens"])
            L = min(4096, c - 256)
            content, _ = calibrate(BASE_URL, overhead, L)
            pr_runs = []
            for r in range(4):  # 1 warmup + 3 measured
                resp, wall = chat_request(BASE_URL, [{"role": "user", "content": content}], 1)
                d = analyze_response(resp, tok); d["wall_s"] = wall
                rawf.write(json.dumps({"section": "context", "c": c, "probe": "prompt_reading", "run": r, **d}) + "\n")
                pr_runs.append(d)
            measured = pr_runs[1:]
            row["prompt_reading"] = {
                "target_tokens": L, "actual_prompt_n": [d["prompt_tokens"] for d in pr_runs],
                "prompt_per_second_median": median([d["timings"].get("prompt_per_second") for d in measured]),
                "prompt_ms_median": median([d["timings"].get("prompt_ms") for d in measured]),
                "values_pps": [d["timings"].get("prompt_per_second") for d in measured],
            }
            # generation on prompt 0, 256 tokens, default thinking (on), production sampling
            msgs = [{"role": "user", "content": PROMPTS[0][1]}]
            g_runs = []
            for r in range(3):  # 1 warmup + 2 measured
                resp, wall = chat_request(BASE_URL, msgs, 256)
                d = analyze_response(resp, tok); d["wall_s"] = wall
                rawf.write(json.dumps({"section": "context", "c": c, "probe": "gen256", "run": r, **d}) + "\n")
                g_runs.append(d)
            gm = g_runs[1:]
            row["gen256"] = {
                "predicted_per_second_median": median([d["timings"].get("predicted_per_second") for d in gm]),
                "predicted_n_median": median([d["timings"].get("predicted_n") for d in gm]),
                "values_tps": [d["timings"].get("predicted_per_second") for d in gm],
            }
            print(f"  startup={row['startup_s']:.2f}s prompt_read({L})={row['prompt_reading']['prompt_per_second_median']:.1f} t/s "
                  f"gen256={row['gen256']['predicted_per_second_median']:.2f} t/s", flush=True)
        finally:
            srv.stop()
            row["peak_rss_kb_sampled"] = srv.sampler.max_kb
            row["peak_rss_kb_vmhwm"] = srv.vmhwm
            row["server_mem_log_lines"] = srv.mem_lines()
            rows.append(row)
    return rows

def section_promptlen(tok, outdir, rawf):
    print("[promptlen] c=16384, lengths 512..16384", flush=True)
    srv = Server("-c 16384 --reasoning-budget -1", f"{outdir}/promptlen_server.log")
    rows = []
    try:
        small_resp, _ = chat_request(BASE_URL, [{"role": "user", "content": "hi"}], 1)
        overhead = small_resp["timings"]["prompt_n"] - len(http_json("/tokenize", {"content": "hi"})[0]["tokens"])
        for L in [512, 1024, 2048, 4096, 8192, 16383]:
            target = min(L, 16384 - 8)
            content, _ = calibrate(BASE_URL, overhead, target)
            runs = []
            for r in range(3):  # 1 warmup + 2 measured
                resp, wall = chat_request(BASE_URL, [{"role": "user", "content": content}], 1)
                d = analyze_response(resp, tok); d["wall_s"] = wall
                rawf.write(json.dumps({"section": "promptlen", "target": L, "run": r, **d}) + "\n")
                runs.append(d)
            m = runs[1:]
            row = {"target_tokens": L, "actual_prompt_n": [d["prompt_tokens"] for d in runs],
                   "prompt_per_second_median": median([d["timings"].get("prompt_per_second") for d in m]),
                   "prompt_ms_median": median([d["timings"].get("prompt_ms") for d in m]),
                   "values_pps": [d["timings"].get("prompt_per_second") for d in m]}
            rows.append(row)
            print(f"  L={L}: prompt_n={row['actual_prompt_n'][0]} pps={row['prompt_per_second_median']:.1f}", flush=True)
    finally:
        srv.stop()
    return rows

def section_thinking(tok, outdir, rawf):
    configs = [
        ("off",            "-c 16384 --reasoning-budget -1", {"chat_template_kwargs": {"enable_thinking": False}}),
        ("budget_0",       "-c 16384 --reasoning-budget 0",  {}),
        ("budget_256",     "-c 16384 --reasoning-budget 256", {}),
        ("budget_1024",    "-c 16384 --reasoning-budget 1024", {}),
        ("budget_inf",     "-c 16384 --reasoning-budget -1", {}),
    ]
    prompts = [0, 2]  # new_code, story
    rows = []
    for name, flags, textra in configs:
        print(f"[thinking] {name}", flush=True)
        srv = Server(flags, f"{outdir}/think_{name}_server.log")
        row = {"level": name, "server_flags": flags, "request_extra": textra, "prompts": []}
        try:
            for idx in prompts:
                msgs = [{"role": "user", "content": PROMPTS[idx][1]}]
                # warmup
                try:
                    chat_request(BASE_URL, msgs, 64, ignore_eos=True, extra=textra)
                except Exception as e:
                    pass
                resp, wall = chat_request(BASE_URL, msgs, 768, ignore_eos=False, extra=textra)
                d = analyze_response(resp, tok); d["wall_s"] = wall
                d["prompt"] = PROMPTS[idx][0]
                rawf.write(json.dumps({"section": "thinking", "level": name, "prompt_index": idx, **d}) + "\n")
                row["prompts"].append(d)
                print(f"  {PROMPTS[idx][0]}: comp={d['completion_tokens']} reasoning={d['reasoning_tokens']} "
                      f"content={d['content_tokens']} finish={d['finish_reason']} t/s={d['timings'].get('predicted_per_second',0):.2f} wall={wall:.1f}s", flush=True)
            row["summary"] = {
                "completion_tokens_median": median([d["completion_tokens"] for d in row["prompts"]]),
                "reasoning_tokens_median": median([d["reasoning_tokens"] for d in row["prompts"]]),
                "content_tokens_median": median([d["content_tokens"] for d in row["prompts"]]),
                "predicted_per_second_median": median([d["timings"].get("predicted_per_second") for d in row["prompts"]]),
                "wall_s_median": median([d["wall_s"] for d in row["prompts"]]),
            }
        finally:
            srv.stop()
            row["startup_s"] = srv.startup_s
            row["peak_rss_kb_sampled"] = srv.sampler.max_kb
            rows.append(row)
    return rows

def section_effort(tok, outdir, rawf):
    print("[effort] reasoning_effort probe", flush=True)
    srv = Server("-c 16384 --reasoning-budget -1", f"{outdir}/effort_server.log")
    rows = []
    try:
        msgs = [{"role": "user", "content": PROMPTS[0][1]}]
        chat_request(BASE_URL, msgs, 32, ignore_eos=True)  # warmup
        for eff in ["default", "none", "low", "medium", "high", "xhigh", "max"]:
            extra = {} if eff == "default" else {"reasoning_effort": eff}
            try:
                resp, wall = chat_request(BASE_URL, msgs, 192, ignore_eos=False, extra=extra)
                d = analyze_response(resp, tok); d["wall_s"] = wall; d["effort"] = eff
                rawf.write(json.dumps({"section": "effort", **d}) + "\n")
                rows.append(d)
                print(f"  {eff}: comp={d['completion_tokens']} reasoning={d['reasoning_tokens']} "
                      f"content={d['content_tokens']} finish={d['finish_reason']}", flush=True)
            except urllib.error.HTTPError as e:
                body = e.read().decode()[:300]
                print(f"  {eff}: HTTP {e.code}: {body}", flush=True)
                rows.append({"effort": eff, "http_error": e.code, "body": body})
    finally:
        srv.stop()
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="baselines/bench/matrix.json")
    ap.add_argument("--raw-out", default="baselines/bench/matrix.raw.jsonl")
    ap.add_argument("--sections", default="context,promptlen,thinking,effort")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ROOT + "/models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json")
    outdir = os.path.dirname(ROOT + "/" + a.out)
    os.makedirs(outdir, exist_ok=True)
    result = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "athena_at_start": athena_state(),
              "base_flags": BASE}
    rawf = open(ROOT + "/" + a.raw_out, "w")
    sections = [s.strip() for s in a.sections.split(",") if s.strip()]
    try:
        if "context" in sections: result["context_sizes"] = section_context(tok, outdir, rawf)
        if "promptlen" in sections: result["prompt_lengths"] = section_promptlen(tok, outdir, rawf)
        if "thinking" in sections: result["thinking_levels"] = section_thinking(tok, outdir, rawf)
        if "effort" in sections: result["effort_probe"] = section_effort(tok, outdir, rawf)
    finally:
        rawf.close()
        result["athena_at_end"] = athena_state()
        with open(ROOT + "/" + a.out, "w") as f:
            json.dump(result, f, indent=1)
        print("[done] wrote", a.out, flush=True)

if __name__ == "__main__":
    main()
