#!/usr/bin/env python3
import numpy as np, struct, sys

def load_ref(path):
    with open(path, "rb") as f:
        T, V = struct.unpack("<ii", f.read(8))
        return np.frombuffer(f.read(T * V * 4), dtype=np.float32).reshape(T, V).astype(np.float64)

def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))

a = load_ref(sys.argv[1]); b = load_ref(sys.argv[2])
T = a.shape[0]
print("T,V=", a.shape)
klds = []
for i in range(T):
    la, lb = logsoftmax(a[i]), logsoftmax(b[i])
    kl1 = float((np.exp(la) * (la - lb)).sum())
    kl2 = float((np.exp(lb) * (lb - la)).sum())
    klds.append(max(kl1, kl2))
    print(f"pos {i}: maxdiff={np.abs(a[i]-b[i]).max():.4g} KL(ab)={kl1:.4g} KL(ba)={kl2:.4g} top {int(a[i].argmax())}/{int(b[i].argmax())}")
print("mean symmetric KL:", float(np.mean(klds)))
