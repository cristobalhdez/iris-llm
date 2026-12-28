#!/usr/bin/env python3
"""Strata-style multi-domain quality harness for Iris-Inference.

Runs fixed multi-domain prompts through named models (IRIS files or llama.cpp GGUFs),
computes full-vocab KL(ref||test), top-64 KL(ref||test), p99 KL, same-top %, and
teacher-forced PPL on the prompt tokens. Reference is the first --model entry.
"""
import argparse, json, os, struct, subprocess, sys
import numpy as np

PROMPTS = {
    "english": ("Explain why computer architecture keeps alternating between general and specialized hardware, in two sentences.",
                "General processors win on flexibility, while specialized units win when a workload is stable and memory bandwidth is the bottleneck. Graphics processors and quantized inference engines exploit that same trade-off."),
    "code": ("Write a Python function that merges overlapping intervals.",
             "def merge_intervals(intervals):\n    intervals = sorted(intervals)\n    out = []\n    for start, end in intervals:\n        if out and start <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n            out.append([start, end])\n    return out"),
    "docs": ("Summarize how to configure worker threads and memory budgets in a local inference engine.",
             "Set worker_threads to the number of physical cores, keep the shared cache inside the local memory pool, and flush stage buffers after each chunk. When the resident budget is smaller than the model footprint, enable bounded streaming and keep page cache pressure below the reserve."),
    "dialogue": ("We found two separate constraints in the benchmark. Which should we optimize first?",
                 "Start with memory traffic on the decode path because it dominates latency at short context. Then tune the prompt kernels after the quantization ledger and correctness gates are stable. Proceed in that order."),
    "multilingual": ("Explain briefly in English, French, Japanese, and Spanish why unified memory needs a reserve.",
                     "A shared memory pool must keep a reserve for the operating system and page cache. Le pool unifié doit réserver de la mémoire pour le système. 統合メモリでは、オペレーティングシステム用の領域を確保する必要があります。 La memoria unificada debe reservar espacio para el sistema operativo y la caché."),
}

def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))

def load_logits(path, is_ref):
    if is_ref:
        with open(path, "rb") as f:
            T, V = struct.unpack("<ii", f.read(8))
            return np.frombuffer(f.read(T * V * 4), dtype=np.float32).reshape(T, V)
    return np.fromfile(path, dtype=np.float32).reshape(-1, 262144)

def run_tokens(kind, spec, tokens, out):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    toks = ",".join(str(t) for t in tokens)
    if kind == "iris":
        cmd = [os.path.join(root, "build/iris-run"), "--model", spec, "--tokens", toks, "--logits-out", out]
    else:
        cmd = [os.path.join(root, "baselines/ref/ref_logits"), "-m", spec, "--tokens", toks,
               "-o", out, "--ngl", "99", "--ctx", "1024"]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{kind} {spec} failed: {r.stderr[-1500:]}")

def score(ref, test, targets):
    lr = logsoftmax(ref.astype(np.float64))
    lt = logsoftmax(test.astype(np.float64))
    kl_full = np.sum(np.exp(lr) * (lr - lt), axis=-1)
    idx = np.argsort(ref, axis=-1)[:, -64:]
    rows = np.arange(ref.shape[0])[:, None]
    r64 = ref[rows, idx]
    t64 = test[rows, idx]
    lr64 = logsoftmax(r64)
    lt64 = logsoftmax(t64)
    kl64 = np.sum(np.exp(lr64) * (lr64 - lt64), axis=-1)
    top1 = (ref.argmax(-1) == test.argmax(-1))
    lp = lt[np.arange(len(targets)), targets]
    ppl = float(np.exp(-np.mean(lp)))
    return dict(kl_full_mean=float(kl_full.mean()), kl_full_p99=float(np.percentile(kl_full, 99)),
                kl64_mean=float(kl64.mean()), kl64_p99=float(np.percentile(kl64, 99)),
                top1=float(top1.mean() * 100.0), ppl=ppl)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True,
                    help="name:kind:path where kind=iris|gguf; first entry is reference")
    ap.add_argument("--ctx", type=int, default=48, help="max answer tokens per prompt")
    ap.add_argument("--tok-json", default=os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json"))
    ap.add_argument("--workdir", default=os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs/quality_topk"))
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    models = []
    for spec in a.model:
        name, kind, path = spec.split(":", 2)
        models.append((name, kind, path))
    # Build chat-templated user+assistant conversations via iris-tokenize; score only answer tokens.
    in_json = os.path.join(a.workdir, "chat_in.json")
    render_json = os.path.join(a.workdir, "chat_render.json")
    ids_json = os.path.join(a.workdir, "chat_ids.json")
    pref_in = os.path.join(a.workdir, "prefix_in.json")
    pref_render = os.path.join(a.workdir, "prefix_render.json")
    pref_ids_json = os.path.join(a.workdir, "prefix_ids.json")
    payload = []
    pref_payload = []
    for name, (u, ans) in PROMPTS.items():
        pref_payload.append({"messages": [{"role": "user", "content": u}], "enable_thinking": False})
        payload.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": ans}], "enable_thinking": False})
    tok_bin = os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "build/iris-tokenize")
    for p_in, p_rd, p_id, data in [(in_json, render_json, ids_json, payload), (pref_in, pref_render, pref_ids_json, pref_payload)]:
        with open(p_in, "w") as f:
            json.dump(data, f)
        r1 = subprocess.run([tok_bin, "--tokenizer", a.tok_json, "--render-chat-json", p_in, p_rd], capture_output=True, text=True)
        if r1.returncode != 0:
            raise RuntimeError(r1.stderr)
        r2 = subprocess.run([tok_bin, "--tokenizer", a.tok_json, "--encode-json", p_rd, p_id], capture_output=True, text=True)
        if r2.returncode != 0:
            raise RuntimeError(r2.stderr)
    full_all = json.load(open(ids_json))
    pref_all = json.load(open(pref_ids_json))
    cases = []
    for (name, (u, ans)), full, pref in zip(PROMPTS.items(), full_all, pref_all):
        plen = len(pref)
        max_full = min(len(full), plen + a.ctx)
        if max_full <= plen + 8:
            raise RuntimeError(f"answer too short for {name}: plen={plen} full={len(full)}")
        full = full[:max_full]
        # logits at position i predict token i+1; score rows [plen-1 .. len(full)-2] predicting full[plen:]
        start = plen - 1
        end = len(full) - 1
        if start < 0 or end <= start:
            raise RuntimeError(f"bad slice {name}")
        cases.append((name, full, start, end))
    results = {m[0]: [] for m in models[1:]}
    ref_name, ref_kind, ref_path = models[0]
    for pname, ids, start, end in cases:
        ref_file = os.path.join(a.workdir, f"ref_{pname}.bin")
        run_tokens(ref_kind, ref_path, ids, ref_file)
        ref = load_logits(ref_file, ref_kind == "gguf")
        for name, kind, path in models[1:]:
            f = os.path.join(a.workdir, f"{name}_{pname}.bin")
            run_tokens(kind, path, ids, f)
            test = load_logits(f, kind == "gguf")
            os.remove(f)
            if test.shape != ref.shape:
                raise RuntimeError(f"shape mismatch {test.shape} vs {ref.shape} for {name}/{pname}")
            targets = np.array(ids[start + 1 : end + 1], dtype=np.int64)
            s = score(ref[start:end], test[start:end], targets)
            s["domain"] = pname
            s["answer_tokens"] = int(end - start)
            results[name].append(s)
        os.remove(ref_file)
    print(f"reference: {ref_name} ({ref_kind})")
    print(f"{'model':<14} {'KL_full':>9} {'p99':>8} {'KL_top64':>9} {'p99':>8} {'same_top':>8} {'PPL':>8}")
    summary = {}
    for name, rows in results.items():
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "domain"}
        agg["kl64_p99_overall"] = float(np.percentile([r["kl64_p99"] for r in rows], 99))
        summary[name] = {"summary": agg, "domains": rows}
        print(f"{name:<14} {agg['kl_full_mean']:9.5f} {agg['kl_full_p99']:8.4f} {agg['kl64_mean']:9.5f} {agg['kl64_p99']:8.4f} {agg['top1']:7.2f}% {agg['ppl']:8.4f}")
    out = os.path.join(a.workdir, "quality_topk.json")
    with open(out, "w") as f:
        json.dump({"reference": ref_name, "ctx": a.ctx, "results": summary}, f, indent=2)
    print("wrote", out)

if __name__ == "__main__":
    main()
