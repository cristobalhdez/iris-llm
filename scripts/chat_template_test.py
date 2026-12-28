#!/usr/bin/env python3
"""Validate our C++ chat template rendering + tokenizer against llama-server (/apply-template, /tokenize)."""
import json, os, subprocess, sys, time, urllib.request, shlex, signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = ROOT + "/baselines/llama.cpp/build/bin/llama-server"
MODEL = os.path.join(os.environ.get("IRIS_MODELS_DIR", os.path.expanduser("~/models")), "nemotron-3.5-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf")
TOKJSON = ROOT + "/models/src/nemotron-3.5-bolt-e4b-bf16/tokenizer.json"
BASE = "http://127.0.0.1:18081"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from bench_prompts import PROMPTS

def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())

def main():
    flags = (f"{BIN} -m {MODEL} --alias nemotron-3.5-bolt-e4b --no-webui -ngl 99 -fa on -np 1 "
             f"-c 16384 -b 2048 -ub 512 --jinja --reasoning-format deepseek --reasoning-budget -1 "
             f"--host 127.0.0.1 --port 18081 --seed 1234")
    proc = subprocess.Popen(shlex.split(flags), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if r.status == 200: break
        except Exception:
            time.sleep(0.2)
    else:
        raise SystemExit("server did not start")

    cases = []
    for name, text in PROMPTS:
        for think in (True, False):
            cases.append({"label": f"{name}_think{int(think)}", "enable_thinking": think,
                          "messages": [{"role": "user", "content": text}]})
    for think in (True, False):
        cases.append({"label": f"multiturn_think{int(think)}", "enable_thinking": think,
                      "messages": [{"role": "user", "content": "Hello there."},
                                   {"role": "assistant", "content": "Hi! How can I help?"},
                                   {"role": "user", "content": "What is 2+2?"}]})
        cases.append({"label": f"system_user_think{int(think)}", "enable_thinking": think,
                      "messages": [{"role": "system", "content": "You are terse."},
                                   {"role": "user", "content": "Say hello."}]})

    in_path = ROOT + "/logs/chat_tmpl_in.json"
    out_path = ROOT + "/logs/chat_tmpl_out.json"
    with open(in_path, "w") as f:
        json.dump([{"messages": c["messages"], "enable_thinking": c["enable_thinking"]} for c in cases], f)
    r = subprocess.run([ROOT + "/build/iris-tokenize", "--tokenizer", TOKJSON, "--render-chat-json", in_path, out_path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("iris-tokenize failed:", r.stderr); sys.exit(1)
    ours = json.load(open(out_path))

    bad_str = bad_tok = 0
    for c, o in zip(cases, ours):
        body = {"model": "nemotron-3.5-bolt-e4b", "messages": c["messages"],
                "chat_template_kwargs": {"enable_thinking": c["enable_thinking"]}}
        ref = post("/apply-template", body)["prompt"]
        if isinstance(ref, list):
            ref = "".join(ref)
        # llama.cpp /apply-template omits <bos> (tokenizer adds BOS automatically); our renderer includes it
        ours_no_bos = o[5:] if o.startswith("<bos>") else o
        if ours_no_bos != ref:
            bad_str += 1
            print("STRING MISMATCH", c["label"])
            print("  ref:", repr(ref)[:400])
            print("  our:", repr(o)[:400])
        rtok = post("/tokenize", {"content": ref, "add_special": False}).get("tokens")
        # our tokenizer
        enc_in = ROOT + "/logs/chat_tmpl_enc_in.json"
        enc_out = ROOT + "/logs/chat_tmpl_enc_out.json"
        with open(enc_in, "w") as f: json.dump([o], f)
        subprocess.run([ROOT + "/build/iris-tokenize", "--tokenizer", TOKJSON, "--encode-json", enc_in, enc_out], check=True)
        otok = json.load(open(enc_out))[0]
        # llama.cpp chat completion prompt token ids = [bos(2)] + tokens(ref)
        if rtok is not None and otok != [2] + rtok:
            bad_tok += 1
            print("TOKEN MISMATCH", c["label"], "ref_n", len(rtok) + 1, "our_n", len(otok))
            for i, (a, b) in enumerate(zip([2] + rtok, otok)):
                if a != b: print("  first diff idx", i, a, b); break
    print(f"template strings: {len(cases)-bad_str}/{len(cases)} matched; tokens: {len(cases)-bad_tok}/{len(cases)} matched")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    sys.exit(0 if bad_str == 0 and bad_tok == 0 else 1)

if __name__ == "__main__":
    main()
