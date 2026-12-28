#!/usr/bin/env python3
"""Wave15-C: per-tensor quantization-error attribution for nemotron-q4*.iris vs BF16 truth / Q8.

Host-only: dequantizes stored blocks, weights squared error by imatrix input energy
(KL/output-error proxy: sum_ij (dW_ij)^2 * E[x_j^2]), aggregates by role and layer.
"""
import sys, os, json, struct, time
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs/phaseq"))
import outlier_eval as oe

OUT = os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".worktrees/t_d7b59065/logs_kl")
Q4 = "models/iris/nemotron-q4.iris"
Q8 = "models/iris/nemotron-q8.iris"
Q4BAL = "models/iris/nemotron-q4bal.iris"
Q4OUT1 = "models/iris/nemotron-q4-out1.iris"
BF16 = oe.BF16_SAFE

def load_iristore_q8(iris, name):
    e = iris.by_name[name]
    assert e["dtype"] == 1 and len(e["dims"]) == 2
    O, I = e["dims"]
    data = iris.read(name)
    nb = 2 + 32
    ng = I // 32
    assert len(data) == O * ng * nb, (len(data), O, I)
    raw = np.frombuffer(data, dtype=np.uint8).reshape(O, ng, nb)
    d = raw[:, :, 0:2].copy().view("<u2").reshape(O, ng)
    q = raw[:, :, 2:].copy().view(np.int8)
    df = oe.fp16_bits_to_f32(d).astype(np.float32)
    return (q.astype(np.float32) * df[:, :, None]).reshape(O, I)

def deq_variant(iris, name):
    """Dequantize a tensor as the engine would see it (dtype 1 = Q8_0, 2 = Q4 G128)."""
    e = iris.by_name[name]
    O, I = e["dims"]
    if e["dtype"] == 1:
        return load_iristore_q8(iris, name)
    blocks, I_, O_ = oe.load_iristore_q4(iris, name)
    return oe.deq_blocks(blocks, I_, O_)

def side_corrected(iris, name, bd, W):
    """q4-out1: apply stored Q8_0 residual side plane on outlier columns."""
    n8 = name + ".out8"
    if n8 not in iris.by_name:
        return bd
    e = iris.by_name[n8]
    O, Kp = e["dims"]
    data = iris.read(n8)
    ng = Kp // 32
    raw = np.frombuffer(data, dtype=np.uint8).reshape(O, ng, 34)
    d = raw[:, :, 0:2].copy().view("<u2").reshape(O, ng)
    q = raw[:, :, 2:].copy().view(np.int8)
    df = oe.fp16_bits_to_f32(d).astype(np.float32)
    Rq = (q.astype(np.float32) * df[:, :, None]).reshape(O, Kp)
    ni = iris.by_name[name + ".outidx"]
    cols = np.frombuffer(iris.read(name + ".outidx"), dtype="<u2").astype(np.int64)
    out = bd.copy()
    out[:, cols] = out[:, cols] + Rq[:, : len(cols)]
    return out

t0 = time.time()
q4f, q8f, balf, outf = IrisTuple = (oe.IrisFile(Q4), oe.IrisFile(Q8), oe.IrisFile(Q4BAL), oe.IrisFile(Q4OUT1))
try:
    imt = oe.load_imatrix()
    have_im = True
except Exception as e:
    print("imatrix load failed:", e)
    have_im = False

roles = {}
rows = []
for e in q4f.entries:
    r = oe.iris_role(e["name"])
    if not r:
        continue
    role, layer, short = r
    roles[e["name"]] = (role, layer, short)
print(f"roles mapped: {len(roles)} tensors, elapsed {time.time()-t0:.0f}s", flush=True)

def ex2_for(role, I):
    if not have_im:
        return np.ones(I, dtype=np.float32)
    try:
        s = oe.energy_of(imt, role, I)  # returns (sum2, counts) or sum2? check below
    except Exception:
        return np.ones(I, dtype=np.float32)
    return s

# energy_of returns sum2/counts? inspect
import inspect
print("energy_of source:", inspect.getsource(oe.energy_of)[-400:], flush=True)

t1 = time.time()
for name, (role, layer, short) in roles.items():
    e = q4f.by_name[name]
    if e["dtype"] != 2:
        continue
    O, I = e["dims"]
    W = oe.load_bf16_tensor(BF16, name)
    blk, I_, O_ = oe.load_iristore_q4(q4f, name)
    bd = oe.deq_blocks(blk, I_, O_)
    wq8 = load_iristore_q8(q8f, name)
    ex2 = ex2_for(role, I)
    def werr(D):
        E = W - D
        return float((E * E * ex2[None, :]).sum()), float((E * E).sum())
    tot = float((W * W * ex2[None, :]).sum())
    r4 = werr(bd); r8 = werr(wq8)
    # q4bal view
    eb = balf.by_name[name]
    dbal = load_iristore_q8(balf, name) if eb["dtype"] == 1 else bd
    rbal = werr(dbal)
    # q4-out1 view
    dout = side_corrected(outf, name, bd, W)
    rout = werr(dout)
    rows.append({
        "name": name, "role": role, "layer": layer, "short": short, "O": O, "I": I,
        "werr_q4": r4[0], "werr_q8": r8[0], "werr_bal": rbal[0], "werr_out1": rout[0],
        "werr_rel_q4": r4[0] / max(tot, 1e-30), "werr_rel_q8": r8[0] / max(tot, 1e-30),
        "werr_rel_bal": rbal[0] / max(tot, 1e-30), "werr_rel_out1": rout[0] / max(tot, 1e-30),
        "mse_q4": r4[1] / (O * I),
    })
    if len(rows) % 40 == 0:
        print(f"progress {len(rows)} tensors elapsed {time.time()-t1:.0f}s", flush=True)

print(f"all {len(rows)} dense tensors, elapsed {time.time()-t1:.0f}s", flush=True)
rows.sort(key=lambda r: -r["werr_q4"])
with open(f"{OUT}/tensor_werr.json", "w") as f:
    json.dump(rows, f, indent=0)

# aggregates
def agg(keyfn, label):
    a = {}
    for r in rows:
        k = keyfn(r)
        a.setdefault(k, {"n": 0, "q4": 0.0, "q8": 0.0, "bal": 0.0, "out1": 0.0})
        a[k]["n"] += 1
        for v in ("q4", "q8", "bal", "out1"):
            a[k][v] += r[f"werr_{v}"]
    return a

by_role = agg(lambda r: r["role"], "role")
by_short = agg(lambda r: r["short"], "short")
by_layer = agg(lambda r: f"L{r['layer']}", "layer")
firstlast = agg(lambda r: ("first6" if (r["layer"] is not None and r["layer"] < 6) else
                           ("last6" if (r["layer"] is not None and r["layer"] > 35) else "mid")), "band")
res = {"by_role": by_role, "by_short": by_short, "by_layer": by_layer, "firstlast": firstlast,
       "top30": rows[:30], "elapsed_s": time.time() - t0, "have_imatrix": have_im}
with open(f"{OUT}/tensor_werr_summary.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"by_role": by_role, "firstlast": firstlast}, indent=1)[:3000], flush=True)
print("ANALYSIS_DONE", time.time() - t0, flush=True)
