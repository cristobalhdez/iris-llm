#!/usr/bin/env python3
import os
import sys, struct
import numpy as np
sys.path.insert(0, os.path.join(os.environ.get("LLAMA_CPP_DIR", os.path.expanduser("~/llama.cpp")), "gguf-py"))
from gguf import GGUFReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_ref(name):
    with open(f"{ROOT}/logs/dump_ref2/{name}.bin","rb") as f:
        f.read(20); return np.frombuffer(f.read(), dtype=np.float32)

h1 = load_ref("attn_norm-0").astype(np.float32)  # [2560]
qref = load_ref("Qcur-0").astype(np.float32)     # [2048]
r = GGUFReader(f"{ROOT}/models/gguf/ref/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf")
t = next(x for x in r.tensors if x.name=="blk.0.attn_q.weight")
raw = t.data.tobytes()
# gguf shape [2560, 2048] -> rows = 2048, each 2560 = 80 blocks of 34 bytes (row-major same as [out,in])
OUT, IN = 2048, 2560
nb = IN//32
A = np.frombuffer(raw, dtype=np.uint8).reshape(OUT, nb, 34)
dw = np.frombuffer(A[:,:,0:2].copy().tobytes(), dtype=np.float16).astype(np.float32).reshape(OUT, nb)
qw = A[:,:,2:].view(np.int8).astype(np.int32).reshape(OUT, nb, 32)
# dequant weight
w = (dw[:,:,None]*qw).reshape(OUT, IN).astype(np.float32)

def q8_act(x, mode):
    xb = x.reshape(nb,32)
    amax = np.abs(xb).max(axis=1)
    d = (amax/127.0).astype(np.float32)
    if mode=="ref":
        id_ = np.where(d!=0, (1.0/d).astype(np.float32), np.float32(0))
        q = np.rint(xb*id_[:,None]).astype(np.int32)
    elif mode=="simd":
        id_ = np.where(amax!=0, (127.0/amax).astype(np.float32), np.float32(0))
        q = np.rint(xb*id_[:,None]).astype(np.int32)  # RNE
    q = np.clip(q, -127, 127)
    return q, d

def matmul_q8(q, d):
    # exact integer sums per block, then scale (float accumulate)
    # y[o] = sum_b (dw[o,b]*d[b]) * sum_i qw[o,b,i]*q[b,i]
    out = np.empty(OUT, dtype=np.float32)
    for o in range(OUT):
        sums = (qw[o]*q).sum(axis=1).astype(np.float32)  # [nb]
        out[o] = np.sum(sums * (dw[o]*d)).astype(np.float32)
    return out

def report(name, y):
    d = y - qref
    rrms = np.sqrt((qref**2).mean()); rms = np.sqrt((d**2).mean())
    print(f"{name:20s}: rel_rms={rms/rrms:.4g} maxdiff={np.abs(d).max():.4g} corr={np.corrcoef(y,qref)[0,1]:.8f}")

report("no_act_quant(f32)", (w @ h1))
for mode in ["ref","simd"]:
    q, d = q8_act(h1, mode)
    y = matmul_q8(q, d)
    report("act_q8_"+mode, y)
    # dtype/fp16 scale check
    d16 = d.astype(np.float16).astype(np.float32)
    y2 = np.empty(OUT, dtype=np.float32)
    for o in range(OUT):
        sums = (qw[o]*q).sum(axis=1).astype(np.float32)
        y2[o] = np.sum(sums * (dw[o]*d16)).astype(np.float32)
    report("act_q8_"+mode+"_d16", y2)
