#!/usr/bin/env python3
import numpy as np, struct, sys, os

ref_dir, our_dir = sys.argv[1], sys.argv[2]

def load_ref(name):
    path = os.path.join(ref_dir, name + ".bin")
    with open(path, "rb") as f:
        nd, ne0, ne1, ne2, ne3 = struct.unpack("<5i", f.read(20))
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data, (nd, ne0, ne1, ne2, ne3)

pairs = [
    ("inp_scaled", "inp_scaled"),
    ("ple_combined", "inp_per_layer"),
    ("attn_norm_0", "attn_norm-0"),
    ("qcur_normed_0", "Qcur_normed-0"),
    ("qcur_pos_0", "Qcur_pos-0"),
    ("kcur_normed_0", "Kcur_normed-0"),
    ("kcur_pos_0", "Kcur_pos-0"),
    ("vcur_normed_0", "Vcur_normed-0"),
    ("attn_out_0", "attn_out-0"),
    ("ffn_norm_0", "ffn_norm-0"),
    ("ffn_out_0", "ffn_out-0"),
    ("ffn_post_norm_0", "ffn_post_norm-0"),
    ("pe_in_0", "pe_in-0"),
    ("per_layer_embd_out_0", "per_layer_embd_out-0"),
    ("l_out_0", "l_out-0"),
    ("result_norm", "result_norm"),
]
for our_f, ref_n in pairs:
    op = os.path.join(our_dir, our_f + ".bin")
    rp = os.path.join(ref_dir, ref_n + ".bin")
    if not os.path.exists(op): print(f"{our_f}: OUR MISSING"); continue
    if not os.path.exists(rp): print(f"{our_f}: REF MISSING"); continue
    our = np.fromfile(op, dtype=np.float32)
    ref, shape = load_ref(ref_n)
    if our.size != ref.size:
        print(f"{our_f}: SIZE our={our.size} ref={ref.size} shape={shape}"); continue
    d = np.abs(our - ref)
    den = max(float(np.abs(ref).max()), 1e-6)
    frac = float((d > 0).mean())
    print(f"{our_f:24s}: maxdiff={d.max():.5g} rel={d.max()/den:.3g} frac_diff={frac:.3g} absmax={den:.4g}")
