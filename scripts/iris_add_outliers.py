#!/usr/bin/env python3
"""Add Phase Q outlier side-plane entries to an IRIS model (formulation a, K=1%).

Reads canonical row-major IRIS + original BF16 safetensors + imatrix GGUF; appends
<base>.out8 (Q8_0 [OUT,Kpad]) and <base>.outidx (U16 [K]) entries; base bytes unchanged.
"""
import os, sys, json, struct, hashlib, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, "logs/phaseq")
import outlier_eval as oe

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "models/iris/nemotron-q4.iris"
    dst = sys.argv[2] if len(sys.argv) > 2 else "models/iris/nemotron-q4-out1.iris"
    pct = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    t0 = time.time()
    iris = oe.IrisFile(src); imt = oe.load_imatrix()
    meta = oe.full_scope_meta(iris, imt, pct)
    print(f"side_quantize: base={src} tensors={len(meta)} pct={pct}", flush=True)
    side_entries = []
    payloads = {}
    for it in meta:
        W = oe.load_bf16_tensor(oe.BF16_SAFE, it["name"])
        blocks, I, O = oe.load_iristore_q4(iris, it["name"])
        bd = oe.deq_blocks(blocks, I, O)
        K = it["K"]; cols = it["cols"]; Kp = ((K + 31)//32)*32
        R = np.zeros((O, Kp), dtype=np.float32)
        R[:, :K] = W[:, cols] - bd[:, cols]
        out8 = oe.q8_blocks_bytes(R)
        outidx = cols.astype("<u2").tobytes()
        n8 = it["name"] + ".out8"; ni = it["name"] + ".outidx"
        side_entries.append({"name":n8,"dims":(O,Kp),"dtype":1,"nbytes":len(out8)})
        side_entries.append({"name":ni,"dims":(K,),"dtype":4,"nbytes":len(outidx)})
        payloads[n8] = out8; payloads[ni] = outidx
    # rebuild whole file: original entries unchanged + appended side entries
    all_entries = []
    for e in iris.entries:
        all_entries.append({"name":e["name"],"dims":e["dims"],"dtype":e["dtype"],"nbytes":e["nbytes"],
                            "orig_offset":e["offset"],"replaced":False})
    for se in side_entries:
        all_entries.append({"name":se["name"],"dims":se["dims"],"dtype":se["dtype"],"nbytes":se["nbytes"],
                            "orig_offset":0,"replaced":True})
    hdr = bytearray()
    hdr += b"IRIS" + struct.pack("<IIQ", iris.ver, len(all_entries), iris.cfg_len) + iris.cfg
    off = 0
    # first pass header size with zero offsets
    def build_header(offsets):
        h = bytearray()
        h += b"IRIS" + struct.pack("<IIQ", iris.ver, len(all_entries), iris.cfg_len) + iris.cfg
        for e, o in zip(all_entries, offsets):
            nm = e["name"].encode()
            h += struct.pack("<I", len(nm)) + nm
            h += struct.pack("<I", len(e["dims"])) + struct.pack("<" + "Q"*len(e["dims"]), *e["dims"])
            h += struct.pack("<IQQ", e["dtype"], o, e["nbytes"])
        while len(h) % 64 != 0: h.append(0)
        return h
    h0 = build_header([0]*len(all_entries))
    off = len(h0)
    offsets = []
    for e in all_entries:
        offsets.append(off); off += e["nbytes"]
    hdr = build_header(offsets)
    assert len(hdr) == len(h0)
    tmp = dst + ".tmp"
    base_hash = hashlib.sha256()
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(hdr)
        for e, o in zip(all_entries, offsets):
            if e["replaced"]:
                fo.write(payloads[e["name"]])
            else:
                fi.seek(e["orig_offset"])
                left = e["nbytes"]
                while left > 0:
                    chunk = fi.read(min(left, 64 << 20))
                    if not chunk: raise RuntimeError("short read base")
                    base_hash.update(chunk)
                    fo.write(chunk); left -= len(chunk)
        fo.flush(); os.fsync(fo.fileno())
    os.replace(tmp, dst)
    # verify parse + base payload hash equality
    v = oe.IrisFile(dst)
    assert len(v.entries) == len(iris.entries) + len(side_entries)
    h2 = hashlib.sha256()
    with open(dst, "rb") as f:
        for e in v.entries[:len(iris.entries)]:
            f.seek(e["offset"]); left = e["nbytes"]
            while left > 0:
                chunk = f.read(min(left, 64 << 20)); h2.update(chunk); left -= len(chunk)
    assert h2.hexdigest() == base_hash.hexdigest(), "base payload hash changed"
    side_bytes = sum(e["nbytes"] for e in side_entries)
    print(f"side_quantize: wrote {dst} entries={len(v.entries)} side_entries={len(side_entries)} side_bytes={side_bytes} base_sha_ok=1 elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
