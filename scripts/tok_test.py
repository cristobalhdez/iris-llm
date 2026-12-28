#!/usr/bin/env python3
"""Tokenizer parity test: iris-tokenize vs reference `tokenizers` library."""
import json, os, random, subprocess, sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok_json = os.path.join(root, "models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json")
tok_bin = os.path.join(root, "build/iris-tokenize")

def make_cases():
    cases = [
        "Hello world", " leading space", "trailing space ", "a  b", "   three", "tab\there",
        "café 😀", "<|turn>user\nhi<turn|>", "aą▁b", "\n\n", "", " ", "\n", "\r\n",
        "<pad><eos><bos><unk><mask>[multimodal]<unused0><unused5>",
        "<|channel>thought\nLet me think.<channel|>Answer<turn|>",
        "<|tool_call>call:search{\"q\":\"x\"}<tool_call|>",
        "mixed 123 !@#$%^&*()_+{}|:\"<>?`~[]\\;',./",
        "multilingual: 你好世界 مرحبا мир こんにちは 한글",
        "zero\u200bwidth and\u00a0nbsp",
        "<|image><|video|><|audio|>",
        "The quick brown fox jumps over the lazy dog. " * 5,
        "def f(x):\n    return x * 2\n\n# comment\n",
        "{\"a\": 1, \"b\": [true, null, 3.5]}",
    ]
    # wikitext lines
    try:
        with open(os.path.join(root, "baselines/data/wikitext-2-raw/wiki.test.raw")) as f:
            lines = [l.strip() for l in f if l.strip()]
        rnd = random.Random(7)
        cases += rnd.sample(lines, min(150, len(lines)))
    except Exception:
        pass
    # random ascii-ish and unicode strings
    rnd = random.Random(1234)
    alphabet = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:'\"()[]{}\n\t-_/<>=+*&^%$#@~`|\\éüñçабв你好😀▁"
    for _ in range(300):
        cases.append("".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 60))))
    # strings containing added token contents
    for a in ["<pad>", "<eos>", "<bos>", "<mask>", "<|turn>", "<turn|>", "<|channel>", "<channel|>"]:
        cases.append("pre " + a + " mid " + a + " post")
    return cases

def main():
    from tokenizers import Tokenizer
    ref = Tokenizer.from_file(tok_json)
    cases = make_cases()
    in_path = os.path.join(root, "logs/tok_in.json")
    out_path = os.path.join(root, "logs/tok_out.json")
    with open(in_path, "w") as f:
        json.dump(cases, f)
    r = subprocess.run([tok_bin, "--tokenizer", tok_json, "--encode-json", in_path, out_path], capture_output=True, text=True)
    if r.returncode != 0:
        print("iris-tokenize failed:", r.stderr); sys.exit(1)
    ours = json.load(open(out_path))
    bad = 0
    for s, o in zip(cases, ours):
        ref_ids = ref.encode(s, add_special_tokens=False).ids
        if list(o) != list(ref_ids):
            bad += 1
            if bad <= 12:
                print("ENCODE MISMATCH:", repr(s)[:120])
                print("  ref:", ref_ids[:40])
                print("  our:", o[:40])
    print(f"encode: {len(cases)-bad}/{len(cases)} matched")
    # decode parity (ReferenceDecoder default)
    dec_in = os.path.join(root, "logs/tok_dec_in.json")
    dec_out = os.path.join(root, "logs/tok_dec_out.json")
    with open(dec_in, "w") as f:
        json.dump(ours, f)
    r = subprocess.run([tok_bin, "--tokenizer", tok_json, "--decode-json", dec_in, dec_out], capture_output=True, text=True)
    if r.returncode != 0:
        print("iris-tokenize decode failed:", r.stderr); sys.exit(1)
    dec_ours = json.load(open(dec_out))
    dec_bad = 0
    for ids, d in zip(ours, dec_ours):
        ref_d = ref.decode(ids, skip_special_tokens=False)
        if d != ref_d:
            dec_bad += 1
            if dec_bad <= 8:
                print("DECODE MISMATCH:", ids[:30])
                print("  ref:", repr(ref_d)[:160])
                print("  our:", repr(d)[:160])
    print(f"decode: {len(cases)-dec_bad}/{len(cases)} matched")
    sys.exit(0 if bad == 0 and dec_bad == 0 else 1)

if __name__ == "__main__":
    main()
