#!/usr/bin/env python3
import numpy as np, struct, sys, os

ref_dir = sys.argv[1]
our_dir = sys.argv[2]
T = int(sys.argv[3]) if len(sys.argv) > 3 else 1

def load_ref(name):
    path = os.path.join(ref_dir, name + ".bin")
    with open(path, "rb") as f:
        nd, ne0, ne1, ne2, ne3 = struct.unpack("<5i", f.read(20))
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data, (nd, ne0, ne1, ne2, ne3)

def check(label, our_file, ref_name, transpose_ple=False):
    op = os.path.join(our_dir, our_file + ".bin")
    if not os.path.exists(op):
        print(f"{label}: OUR MISSING"); return
    our = np.fromfile(op, dtype=np.float32)
    ref, shape = load_ref(ref_name)
    if our.size != ref.size:
        print(f"{label}: SIZE MISMATCH our={our.size} ref={ref.size} refshape={shape}"); return
    d = np.abs(our - ref)
    denom = np.maximum(np.abs(ref).max(), 1e-6)
    print(f"{label}: maxdiff={d.max():.6g} (rel {d.max()/denom:.3g}) ref_absmax={np.abs(ref).max():.4g} our_absmax={np.abs(our).max():.4g}")

check("inp_scaled", "inp_scaled", "inp_scaled")
check("ple_combined", "ple_combined", "inp_per_layer")
for i in [0, 1, 22, 23, 24, 41]:
    check(f"attn_out_{i}", f"attn_out_{i}", f"attn_out-{i}")
    check(f"l_out_{i}", f"l_out_{i}", f"l_out-{i}")
check("result_norm", "result_norm", "result_norm")
