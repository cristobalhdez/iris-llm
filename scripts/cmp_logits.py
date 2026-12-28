#!/usr/bin/env python3
import os
import numpy as np, struct, sys

ref_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs/ref_logits_test.bin")
our_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs/our_logits_test.bin")

with open(ref_path, "rb") as f:
    T, V = struct.unpack("<ii", f.read(8))
    ref = np.frombuffer(f.read(T * V * 4), dtype=np.float32).reshape(T, V).astype(np.float64)
our = np.fromfile(our_path, dtype=np.float32).reshape(T, V).astype(np.float64)
print("T,V =", T, V, "our shape", our.shape)

def logsoftmax(x):
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))

for i in range(T):
    lr = logsoftmax(ref[i]); lo = logsoftmax(our[i])
    p = np.exp(lr)
    kl_ref_our = float((p * (lr - lo)).sum())
    kl_our_ref = float((np.exp(lo) * (lo - lr)).sum())
    md = float(np.abs(ref[i] - our[i]).max())
    top_ref = int(np.argmax(ref[i])); top_our = int(np.argmax(our[i]))
    print(f"pos {i}: maxdiff={md:.4g} KL(ref||our)={kl_ref_our:.4g} KL(our||ref)={kl_our_ref:.4g} top ref={top_ref} our={top_our} {'OK' if top_ref==top_our else 'DIFF'}")
print("mean KL:", np.mean([ (np.exp(logsoftmax(ref[i]))*(logsoftmax(ref[i])-logsoftmax(our[i]))).sum() for i in range(T) ]))
