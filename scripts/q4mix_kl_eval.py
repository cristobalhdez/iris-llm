#!/usr/bin/env python3
"""Evaluate T5, T64, and real wikitext-2-raw 512-token chunk KLD/PPL for .iris variants.

Measures KL(P_ref || P_cand), top-1/top-5 agreement, and next-token PPL on identical
token IDs against both `nemotron-q8.iris` (same engine) and optionally llama.cpp's
`Q8_0.gguf` (`baselines/ref/ref_logits`).
Caches are keyed by model size/mtime_ns and SHA-256 of the exact token sequence.
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import numpy as np

V = 262144


def logsoftmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def cache_key(path: str, tokens: list[int]) -> dict:
    st = os.stat(path)
    tok_hash = hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()
    return {"src_size": st.st_size, "src_mtime_ns": st.st_mtime_ns, "tok_sha256": tok_hash, "T": len(tokens), "V": V}


def cache_valid(out_path: str, meta_path: str, expected_bytes: int, key: dict) -> bool:
    if not (os.path.exists(out_path) and os.path.exists(meta_path)):
        return False
    if os.path.getsize(out_path) != expected_bytes:
        return False
    try:
        with open(meta_path) as f:
            return json.load(f) == key
    except Exception:
        return False


def write_meta(meta_path: str, key: dict):
    with open(meta_path, "w") as f:
        json.dump(key, f)


def load_iris_logits(path: str, expected_t: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    assert arr.size == expected_t * V, f"{path}: got {arr.size}, expected {expected_t * V}"
    return arr.reshape(expected_t, V)


def load_ref_logits(path: str, expected_t: int) -> np.ndarray:
    fsize = os.path.getsize(path)
    assert fsize >= 8, f"{path}: truncated header"
    with open(path, "rb") as f:
        t, v = struct.unpack("<ii", f.read(8))
        assert t > 0 and v == V, f"{path}: bad header t={t} v={v}"
        assert t == expected_t, f"{path}: token count {t} != expected {expected_t}"
        assert fsize == 8 + t * v * 4, f"{path}: size {fsize} != {8 + t * v * 4}"
        return np.fromfile(f, dtype=np.float32, count=t * v).reshape(t, v)


def metrics_against(ref: np.ndarray, cand: np.ndarray, tokens=None) -> tuple[dict, np.ndarray]:
    assert ref.shape == cand.shape, f"shape mismatch {ref.shape} != {cand.shape}"
    t, v = ref.shape
    if tokens is not None:
        assert len(tokens) == t
        assert all(0 <= int(tok) < v for tok in tokens), "token id out of vocab range"
    kls = np.empty(t, dtype=np.float64)
    nlls = np.empty(max(0, t - 1), dtype=np.float64)
    top1 = 0
    top5 = 0
    # Batch rows in float64 (~134 MiB per temp array at bs=64; caller holds ref+cand ~1 GiB at T=512).
    bs = 64
    for i0 in range(0, t, bs):
        i1 = min(t, i0 + bs)
        r64 = ref[i0:i1].astype(np.float64)
        c64 = cand[i0:i1].astype(np.float64)
        lr = logsoftmax(r64)
        lc = logsoftmax(c64)
        pr = np.exp(lr)
        kls[i0:i1] = (pr * (lr - lc)).sum(axis=-1)
        rt1 = np.argmax(r64, axis=-1)
        ct5 = np.argpartition(c64, -5, axis=-1)[:, -5:]
        ct1 = np.argmax(c64, axis=-1)
        top1 += int((rt1 == ct1).sum())
        top5 += int(sum(int(rt1[j]) in ct5[j] for j in range(i1 - i0)))
        if tokens is not None:
            for j in range(i1 - i0):
                pos = i0 + j
                if pos + 1 < t:
                    nlls[pos] = -lc[j, tokens[pos + 1]]
    out = {
        "T": t,
        "meanKL": float(kls.mean()),
        "medianKL": float(np.median(kls)),
        "p95KL": float(np.percentile(kls, 95)),
        "maxKL": float(kls.max()),
        "top1_pct": 100.0 * top1 / t,
        "top5_pct": 100.0 * top5 / t,
    }
    if tokens is not None and t > 1:
        out["ppl"] = float(np.exp(nlls.mean()))
    return out, kls


def tokenize_wiki_chunks(root: str, n_chunks: int, chunk_len: int = 512, tok_json: str = "") -> list[list[int]]:
    raw_path = os.path.join(root, "baselines/data/wikitext-2-raw/wiki.test.raw")
    tok_bin = os.path.join(root, "build/iris-tokenize")
    if not tok_json:
        tok_json = os.path.join(root, "models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json")
    need = n_chunks * chunk_len
    ids: list[int] = []
    # Tokenize in small slices (<=16 KiB) to avoid Linux MAX_ARG_STRLEN E2BIG.
    with open(raw_path, "r", encoding="utf-8") as f:
        while len(ids) < need:
            piece = f.read(16384)
            if not piece:
                break
            r = subprocess.run([tok_bin, "--tokenizer", tok_json, "--encode", piece],
                               capture_output=True, text=True, check=True)
            ids.extend(json.loads(r.stdout.strip()))
    assert len(ids) >= need, f"only tokenized {len(ids)} < {need}"
    return [ids[i * chunk_len:(i + 1) * chunk_len] for i in range(n_chunks)]


def run_iris(iris_bin: str, model: str, tokens: list[int], out_path: str):
    key = cache_key(model, tokens)
    meta_path = out_path + ".meta.json"
    if cache_valid(out_path, meta_path, len(tokens) * V * 4, key):
        return
    tok_s = ",".join(map(str, tokens))
    subprocess.run([iris_bin, "--model", model, "--tokens", tok_s,
                    "--logits-out", out_path, "--quiet"],
                   check=True, stdout=subprocess.DEVNULL)
    write_meta(meta_path, key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--models", default="nemotron-q8.iris,nemotron-q4.iris,nemotron-q4-out1.iris,nemotron-q4mix.iris,nemotron-q4mix-s2.iris,nemotron-q4mix-s3.iris,nemotron-q4bal.iris")
    ap.add_argument("--ref-model", default="nemotron-q8.iris")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--wiki-chunks", type=int, default=2)
    ap.add_argument("--out-dir", default="logs/q4mix_kl")
    ap.add_argument("--iris-bin", default="")
    ap.add_argument("--with-gguf-ref", action="store_true")
    args = ap.parse_args()

    root = args.root
    iris_bin = args.iris_bin or os.path.join(root, "build/iris-run")
    models_dir = os.path.join(root, "models/iris")
    out_dir = os.path.join(root, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    t5 = [2, 100, 200, 300, 400]
    with open(os.path.join(root, "logs/kl_b2_ref_t64.json")) as f:
        t64 = json.load(f)["tokens"]
    wiki_chunks = tokenize_wiki_chunks(root, args.wiki_chunks, 512, args.tokenizer) if args.wiki_chunks > 0 else []

    suites = [("t5", t5), ("t64", t64)] + [(f"wiki{i}", c) for i, c in enumerate(wiki_chunks)]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    capture_list = [args.ref_model] + [m for m in models if m != args.ref_model]
    ref_tag = args.ref_model.removeprefix("nemotron-").removesuffix(".iris")

    for m in capture_list:
        tag = m.removeprefix("nemotron-").removesuffix(".iris")
        mpath = os.path.join(models_dir, m)
        for sname, toks in suites:
            out_p = os.path.join(out_dir, f"{tag}_{sname}.bin")
            print(f"[capture] {tag} {sname} (T={len(toks)})", flush=True)
            run_iris(iris_bin, mpath, toks, out_p)

    gguf_ref_wiki0 = None
    if args.with_gguf_ref and wiki_chunks:
        ref_bin = os.path.join(root, "baselines/ref/ref_logits")
        gguf = os.path.join(root, "models/gguf/ref/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf")
        ref_p = os.path.join(out_dir, "gguf_q8_wiki0.bin")
        ref_meta = ref_p + ".meta.json"
        gkey = cache_key(gguf, wiki_chunks[0])
        if not cache_valid(ref_p, ref_meta, 8 + len(wiki_chunks[0]) * V * 4, gkey):
            print(f"[capture] gguf Q8_0.gguf wiki0 (T={len(wiki_chunks[0])})", flush=True)
            subprocess.run([ref_bin, "-m", gguf, "--tokens", ",".join(map(str, wiki_chunks[0])),
                            "-o", ref_p, "--ngl", "99", "--ctx", "1024"],
                           check=True, stdout=subprocess.DEVNULL)
            write_meta(ref_meta, gkey)
        gguf_ref_wiki0 = load_ref_logits(ref_p, len(wiki_chunks[0]))

    summary = {}
    for m in models:
        tag = m.removeprefix("nemotron-").removesuffix(".iris")
        summary[tag] = {}
        pooled_kls = []
        for sname, toks in suites:
            ref = load_iris_logits(os.path.join(out_dir, f"{ref_tag}_{sname}.bin"), len(toks))
            cand = load_iris_logits(os.path.join(out_dir, f"{tag}_{sname}.bin"), len(toks))
            met, kls = metrics_against(ref, cand, toks if sname.startswith("wiki") else None)
            summary[tag][sname] = met
            if sname.startswith("wiki"):
                pooled_kls.append(kls)
        if wiki_chunks:
            wkeys = [f"wiki{i}" for i in range(len(wiki_chunks))]
            all_kls = np.concatenate(pooled_kls)
            tot_t = sum(summary[tag][k]["T"] for k in wkeys)
            summary[tag]["wiki_avg"] = {
                "T": tot_t,
                "meanKL": float(all_kls.mean()),
                "medianKL": float(np.median(all_kls)),
                "p95KL": float(np.percentile(all_kls, 95)),
                "maxKL": float(all_kls.max()),
                "top1_pct": float(np.average([summary[tag][k]["top1_pct"] for k in wkeys], weights=[summary[tag][k]["T"] for k in wkeys])),
                "top5_pct": float(np.average([summary[tag][k]["top5_pct"] for k in wkeys], weights=[summary[tag][k]["T"] for k in wkeys])),
                "ppl": float(np.exp(np.mean([np.log(summary[tag][k]["ppl"]) for k in wkeys]))),
            }
        if gguf_ref_wiki0 is not None:
            cand0 = load_iris_logits(os.path.join(out_dir, f"{tag}_wiki0.bin"), len(wiki_chunks[0]))
            gmet, _ = metrics_against(gguf_ref_wiki0, cand0, wiki_chunks[0])
            summary[tag]["vs_gguf_q8_wiki0"] = gmet

    print(f"\n=== SUMMARY (vs {args.ref_model}) ===")
    hdr = f"{'variant':12s} | {'T5 KL':>7s} | {'T64 KL':>7s} | {'wiki KL':>8s} | {'top1%':>6s} | {'top5%':>6s} | {'PPL':>7s}"
    if gguf_ref_wiki0 is not None:
        hdr += f" | {'vsGGUF KL':>9s} | {'gTop1%':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for m in models:
        tag = m.removeprefix("nemotron-").removesuffix(".iris")
        s = summary[tag]
        row = f"{tag:12s} | {s['t5']['meanKL']:7.4f} | {s['t64']['meanKL']:7.4f}"
        if "wiki_avg" in s:
            w = s["wiki_avg"]
            row += f" | {w['meanKL']:8.4f} | {w['top1_pct']:6.2f} | {w['top5_pct']:6.2f} | {w['ppl']:7.2f}"
        else:
            row += " |    n/a   |   n/a  |   n/a  |    n/a "
        if gguf_ref_wiki0 is not None:
            g = s["vs_gguf_q8_wiki0"]
            row += f" | {g['meanKL']:9.4f} | {g['top1_pct']:6.2f}"
        print(row)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {os.path.join(out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
