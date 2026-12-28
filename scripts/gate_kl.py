#!/usr/bin/env python3
"""G2 logit agreement: compare iris-run logits against llama.cpp 8-bit GGUF logits.

Usage: gate_kl.py --model <iris> --gguf <Q8_0.gguf> --tokens "1,2,3" --ngl 0|99 [--workdir ...]
Runs ref_logits (llama.cpp) and iris-run on the same token ids; computes KL, top-1/5 match.
"""
import argparse, json, os, struct, subprocess, sys, tempfile
import numpy as np

def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))

def load_ref(path):
    with open(path, "rb") as f:
        T, V = struct.unpack("<ii", f.read(8))
        return np.frombuffer(f.read(T * V * 4), dtype=np.float32).reshape(T, V).astype(np.float64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--model", default="models/iris/nemotron-q8.iris")
    ap.add_argument("--gguf", default="models/gguf/ref/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ngl", default="0")
    ap.add_argument("--ctx", default="1024")
    ap.add_argument("--iris-bin", default="build/iris-run")
    ap.add_argument("--ref-bin", default="baselines/ref/ref_logits")
    ap.add_argument("--tag", default="gate")
    a = ap.parse_args()

    root = a.root
    tokens = [int(x) for x in a.tokens.replace(" ", ",").split(",") if x.strip() != ""]
    T = len(tokens)
    ref_file = os.path.join(root, f"logs/ref_{a.tag}.bin")
    our_file = os.path.join(root, f"logs/our_{a.tag}.bin")
    r = subprocess.run([os.path.join(root, a.ref_bin), "-m", os.path.join(root, a.gguf) if not a.gguf.startswith("/") else a.gguf,
                        "--tokens", a.tokens, "-o", ref_file, "--ngl", str(a.ngl), "--ctx", str(a.ctx)],
                       cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        print("ref_logits failed:", r.stderr[-2000:]); sys.exit(1)
    r = subprocess.run([os.path.join(root, a.iris_bin), "--model", os.path.join(root, a.model) if not a.model.startswith("/") else a.model,
                        "--tokens", a.tokens, "--logits-out", our_file],
                       cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        print("iris-run failed:", r.stderr[-2000:]); sys.exit(1)
    ref = load_ref(ref_file)
    our = np.fromfile(our_file, dtype=np.float32).reshape(T, ref.shape[1]).astype(np.float64)
    V = ref.shape[1]
    kls = []; top1 = 0; top5 = 0
    for i in range(T):
        lr = logsoftmax(ref[i]); lo = logsoftmax(our[i])
        kl = float((np.exp(lr) * (lr - lo)).sum())
        kls.append(kl)
        tr = np.argsort(ref[i])[-5:][::-1]; to = np.argsort(our[i])[-5:][::-1]
        top1 += (int(tr[0]) == int(to[0]))
        top5 += int(tr[0]) in set(int(x) for x in to)
        md = float(np.abs(ref[i] - our[i]).max())
        print(f"pos {i}: KL(ref||our)={kl:.6g} maxdiff={md:.4g} top1 {'ok' if tr[0]==to[0] else 'DIFF'} ref_top={int(tr[0])} our_top={int(to[0])}")
    print(f"SUMMARY tag={a.tag} T={T} meanKL={np.mean(kls):.6g} maxKL={np.max(kls):.6g} top1={top1}/{T} top5={top5}/{T}")
    with open(os.path.join(root, f"logs/kl_{a.tag}.json"), "w") as f:
        json.dump({"tag": a.tag, "T": T, "tokens": tokens, "mean_kl": float(np.mean(kls)),
                   "max_kl": float(np.max(kls)), "top1": top1, "top5": top5, "ngl": a.ngl}, f)

if __name__ == "__main__":
    main()
