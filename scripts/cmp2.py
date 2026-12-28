#!/usr/bin/env python3
import numpy as np, struct, sys

def load_ref(path):
    with open(path, "rb") as f:
        T, V = struct.unpack("<ii", f.read(8))
        return np.frombuffer(f.read(T * V * 4), dtype=np.float32).reshape(T, V).astype(np.float64)

def load_our(path, T, V):
    return np.fromfile(path, dtype=np.float32).reshape(T, V).astype(np.float64)

def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))

ref_path, our_path = sys.argv[1], sys.argv[2]
with open(ref_path, "rb") as f:
    T, V = struct.unpack("<ii", f.read(8))
ref = load_ref(ref_path); our = load_our(our_path, T, V)
print("T,V =", T, V)
klds = []
for i in range(T):
    lr = logsoftmax(ref[i]); lo = logsoftmax(our[i])
    p = np.exp(lr)
    kl = float((p * (lr - lo)).sum())
    klds.append(kl)
    md = float(np.abs(ref[i] - our[i]).max())
    tr, to = int(np.argmax(ref[i])), int(np.argmax(our[i]))
    print(f"pos {i}: maxdiff={md:.4g} KL(ref||our)={kl:.4g} top ref={tr} our={to} {'OK' if tr==to else 'DIFF'}")
print("mean KL:", float(np.mean(klds)))
