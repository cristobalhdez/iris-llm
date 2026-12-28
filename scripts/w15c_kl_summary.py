#!/usr/bin/env python3
"""Wave15-C: KL stats per variant vs our Q8 logits (t5 gate + t64 window)."""
import json, struct
import numpy as np
import glob, os

OUT = os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".worktrees/t_d7b59065/logs_kl")

def load(path):
    V = 262144
    nvals = os.path.getsize(path) // 4
    T = nvals // V
    assert T * V == nvals, path
    with open(path, "rb") as f:
        return np.frombuffer(f.read(nvals * 4), dtype=np.float32).reshape(T, V).astype(np.float64)

def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))

res = {}
for setname in ("t5", "t64"):
    ref = load(f"{OUT}/our_q8_{setname}.bin")
    for tag in ("q4", "q4bal", "q4emb", "q4-out1", "q8"):
        p = f"{OUT}/our_{tag}_{setname}.bin"
        if not os.path.exists(p):
            continue
        ours = load(p)
        kls = []; top1 = 0; top5 = 0
        for i in range(ref.shape[0]):
            lr = logsoftmax(ref[i]); lo = logsoftmax(ours[i])
            kls.append(float((np.exp(lr) * (lr - lo)).sum()))
            tr = np.argsort(ref[i])[-5:][::-1]; to = np.argsort(ours[i])[-5:][::-1]
            top1 += int(tr[0]) == int(to[0])
            top5 += int(tr[0]) in set(int(x) for x in to)
        T = ref.shape[0]
        res[f"{tag}_{setname}"] = {
            "meanKL": round(float(np.mean(kls)), 6), "maxKL": round(float(np.max(kls)), 6),
            "top1": f"{top1}/{T}", "top5": f"{top5}/{T}",
            "per_pos": [round(k, 4) for k in kls]}
        print(tag, setname, res[f"{tag}_{setname}"]["meanKL"], res[f"{tag}_{setname}"]["maxKL"], res[f"{tag}_{setname}"]["top1"])

with open(f"{OUT}/kl_summary.json", "w") as f:
    json.dump(res, f, indent=1)
print("KL_DONE")
