#!/usr/bin/env python3
"""Convert the Q8_0 DFlash drafter GGUF into IRIS draft container (IRIS v1 layout), bit-exact tensor bytes."""
import argparse, json, os, struct, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.join(os.environ.get("LLAMA_CPP_DIR", os.path.expanduser("~/llama.cpp")), "gguf-py"))
from gguf import GGUFReader

def field_val(r, key, default=None):
    f = r.fields.get(key)
    if f is None: return default
    try:
        vals = []
        for p in f.parts[5:] if len(f.parts) > 5 else []:
            try: vals.append(p.tolist())
            except Exception: pass
        # simpler: reader helper by type
        t = [x.name for x in f.types]
        if "ARRAY" in t:
            # last parts contain elements; join nested lists
            arr = []
            for p in f.parts:
                try: a = np.asarray(p)
                except Exception: continue
                if a.size > 0 and getattr(a, 'dtype', None) is not None and a.dtype.kind in 'biuf':
                    if a.size == 1: arr.append(a.item())
                    else: arr.extend(a.flatten().tolist())
            # hard to disambiguate metadata; use known keys directly below
        d = f.parts[f.data[0]]
        a = np.asarray(d)
        if a.size == 1: return a.item()
        return a.tolist()
    except Exception:
        return default

def get_scalar(r, key, default=None):
    f = r.fields.get(key)
    if f is None: return default
    for p in f.parts:
        a = np.asarray(p)
        if a.size == 1 and a.dtype.kind in 'biuf':
            # skip name bytes part
            if a.dtype == np.uint8 and a.size == 1 and len(f.parts)>... : pass
    # use f.data[0] (scalar value part)
    a = np.asarray(f.parts[f.data[0]])
    return a.item() if a.size == 1 else a.tolist()

def get_array(r, key, elem_dtype, default=None):
    f = r.fields.get(key)
    if f is None: return default
    # array parts: part0 offset, part1 name, part2 type, part3 count, part4 count? then elements
    # robust: collect parts whose dtype matches elem_dtype and skip metadata
    out = []
    for i, p in enumerate(f.parts):
        a = np.asarray(p)
        if i >= 5 and a.size >= 1 and a.dtype == np.dtype(elem_dtype):
            out.extend(a.flatten().tolist())
    return out or default

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=os.path.join(os.environ.get("IRIS_MODELS_DIR", os.path.expanduser("~/models")), "nemotron-3.5-bolt-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models/iris/dflash-q8.iris"))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    r = GGUFReader(a.gguf)
    cfg = {
        "architecture": "dflash",
        "name": "NVIDIA-Nemotron-3.5-Bolt-E4B-DFlash",
        "dflash": {
            "block_count": 5,
            "embedding_length": 2560,
            "feed_forward_length": 5120,
            "attention_head_count": 32,
            "attention_head_count_kv": 8,
            "attention_key_length": 128,
            "attention_value_length": 128,
            "rope_freq_base": 1000000.0,
            "attention_layer_norm_rms_epsilon": 1e-6,
            "block_size": 8,
            "embedding_scale": 50.59644317626953,
            "target_layers": [6, 12, 18, 24, 36],
            "sliding_window": 1024,
            "sliding_window_pattern": [True] * 5,
            "attention_causal": False,
            "target_feature_tap": "layer_input",
            "mask_token_id": 4,
            "spec_ref": "llama.cpp src/models/dflash.cpp"
        },
        "target_vocab": 262144,
        "target_hidden": 2560,
        "shared_token_embed": "model.language_model.embed_tokens.weight",
        "shared_lm_head": "model.language_model.embed_tokens.weight",
    }
    cfg_bytes = json.dumps(cfg, separators=(",", ":")).encode("utf-8")
    tensors = []
    for t in r.tensors:
        shape = [int(x) for x in t.shape]  # ggml [in,out] for 2D; reversed belin IRIS
        dims = list(reversed(shape)) if len(shape) >= 2 else shape
        tn = t.tensor_type.name if hasattr(t.tensor_type, "name") else str(t.tensor_type)
        if tn == "Q8_0" or tn == "q8_0":
            dtype = 1  # DType::Q8_0
        elif tn == "F32" or tn == "f32":
            dtype = 0
        else:
            raise RuntimeError(f"unsupported tensor type {tn} for {t.name}")
        raw = bytes(t.data.tobytes())
        if len(raw) != int(t.n_bytes):
            raise RuntimeError(f"raw size mismatch {t.name}: {len(raw)} vs {t.n_bytes}")
        tensors.append({"name": t.name, "dims": dims, "dtype": dtype, "data": raw, "gguf_shape": shape})
    # header
    hdr = bytearray()
    hdr += b"IRIS" + struct.pack("<IIQ", 1, len(tensors), len(cfg_bytes)) + cfg_bytes
    off = 0
    dstart = None
    # compute header size with placeholder offsets first
    def build_header(data_start):
        b = bytearray()
        b += b"IRIS" + struct.pack("<IIQ", 1, len(tensors), len(cfg_bytes)) + cfg_bytes
        pos = data_start
        for t in tensors:
            nb = len(t["data"])
            nm = t["name"].encode()
            b += struct.pack("<I", len(nm)) + nm
            b += struct.pack("<I", len(t["dims"]))
            for d in t["dims"]: b += struct.pack("<Q", int(d))
            b += struct.pack("<I", t["dtype"]) + struct.pack("<QQ", pos, nb)
            pos += nb
        while len(b) % 64 != 0: b += b"\x00"
        return bytes(b), pos
    # iterate to fixed point header size (header size independent of offset values)
    probe, total = build_header(0)
    dstart = len(probe)
    hb, total = build_header(dstart)
    if len(hb) != dstart: raise RuntimeError("header size instability")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(hb)
        for t in tensors:
            f.write(t["data"])
    print(f"wrote {a.out}: {len(tensors)} tensors, header {dstart} bytes, total {dstart+sum(len(t['data']) for t in tensors)} bytes")
    # verify roundtrip exact
    if a.verify:
        with open(a.out, "rb") as f:
            buf = f.read()
        if buf[:4] != b"IRIS": raise RuntimeError("magic")
        ver, nt, clen = struct.unpack_from("<IIQ", buf, 4)
        cj = buf[20:20+clen]
        pos = 20 + clen
        mism = 0
        byname = {t["name"]: t for t in tensors}
        for i in range(nt):
            nl, = struct.unpack_from("<I", buf, pos); pos += 4
            name = buf[pos:pos+nl].decode(); pos += nl
            nd, = struct.unpack_from("<I", buf, pos); pos += 4
            dims = list(struct.unpack_from("<" + "Q"*nd, buf, pos)); pos += 8*nd
            dtype, off, nb = struct.unpack_from("<IQQ", buf, pos); pos += 20
            t = byname[name]
            if dims != t["dims"] or dtype != t["dtype"] or nb != len(t["data"]) or buf[off:off+nb] != t["data"]:
                mism += 1
                print("MISMATCH", name)
        print(f"verify: tensors={nt} mismatches={mism} config_ok={cj==cfg_bytes} -> {'PASS' if mism==0 and cj==cfg_bytes else 'FAIL'}")
        if mism: sys.exit(1)

if __name__ == "__main__": main()
