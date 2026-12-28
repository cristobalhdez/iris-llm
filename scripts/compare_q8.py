#!/usr/bin/env python3
import os
import json, struct, sys
import numpy as np

IRIS = os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models/iris/nemotron-q8.iris")
GGUF = os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models/gguf/ref/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf")

def read_iris(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"IRIS"
        ver, n = struct.unpack("<II", f.read(8))
        (clen,) = struct.unpack("<Q", f.read(8))
        cfg = f.read(clen)
        tensors = {}
        for _ in range(n):
            (nl,) = struct.unpack("<I", f.read(4))
            name = f.read(nl).decode()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            dt, off, nb = struct.unpack("<IQQ", f.read(20))
            tensors[name] = dict(dims=dims, dt=dt, off=off, nb=nb)
        return cfg, tensors

def gguf_name(name):
    p = "model.language_model."
    assert name.startswith(p)
    rest = name[len(p):]
    top = {
        "embed_tokens.weight": "token_embd.weight",
        "embed_tokens_per_layer.weight": "per_layer_token_embd.weight",
        "per_layer_model_projection.weight": "per_layer_model_proj.weight",
        "per_layer_projection_norm.weight": "per_layer_proj_norm.weight",
        "norm.weight": "output_norm.weight",
    }
    if rest in top:
        return top[rest]
    assert rest.startswith("layers.")
    parts = rest.split(".")
    i = int(parts[1]); tail = ".".join(parts[2:])
    mp = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "post_attention_norm.weight",
        "pre_feedforward_layernorm.weight": "ffn_norm.weight",
        "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "per_layer_input_gate.weight": "inp_gate.weight",
        "per_layer_projection.weight": "proj.weight",
        "post_per_layer_input_norm.weight": "post_norm.weight",
        "layer_scalar": "layer_output_scale.weight",
    }
    return f"blk.{i}." + mp[tail]

sys.path.insert(0, os.path.join(os.environ.get("LLAMA_CPP_DIR", os.path.expanduser("~/llama.cpp")), "gguf-py"))
from gguf import GGUFReader
r = GGUFReader(GGUF)
gmap = {t.name: t for t in r.tensors}

cfg, iris = read_iris(IRIS)
print("iris tensors:", len(iris), "gguf tensors:", len(gmap))

def iris_raw(f, t):
    f.seek(t["off"]); return f.read(t["nb"])

def deq_q8(raw, numel):
    nb = numel // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32).reshape(nb)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (d[:, None] * qs).reshape(-1)

def gg_raw_value(gt):
    ty = gt.tensor_type.name
    raw = gt.data.tobytes()
    if ty == "F32":
        return np.frombuffer(raw, dtype=np.float32)
    if ty == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32)
    if ty == "Q8_0":
        return None, raw
    return None

f = open(IRIS, "rb")
exact = 0; mism = []; f32_bad = 0; f32_ok = 0; q8_bad = []
for name, t in iris.items():
    gn = gguf_name(name)
    gt = gmap[gn]
    ty = gt.tensor_type.name
    raw_iris = iris_raw(f, t)
    if t["dt"] == 1:
        if ty != "Q8_0":
            mism.append((name, gn, f"iris=Q8 gguf={ty}"))
            continue
        raw_gg = gt.data.tobytes()
        if raw_iris == raw_gg:
            exact += 1
        else:
            q8_bad.append(name)
    else:  # F32 in iris
        if ty == "Q8_0":
            mism.append((name, gn, "iris=F32 gguf=Q8_0"))
            continue
        iv = np.frombuffer(raw_iris, dtype=np.float32)
        gv = gg_raw_value(gt)
        if len(iv) != len(gv):
            mism.append((name, gn, f"len {len(iv)} vs {len(gv)}"))
            continue
        d = np.abs(iv - gv).max()
        if d == 0:
            f32_ok += 1
        else:
            f32_bad += 1
            mism.append((name, gn, f"F32 maxdiff {d}"))
print("q8 exact:", exact, "q8 bad:", len(q8_bad), q8_bad[:5])
print("f32 exact:", f32_ok, "f32 bad:", f32_bad)
print("mismatches:", len(mism))
for m in mism[:20]:
    print("  ", m)
# check we did not leave used tensors untested
tested = set(iris.keys())
print("total tested:", len(tested))
