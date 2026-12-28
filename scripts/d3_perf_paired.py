#!/usr/bin/env python3
# Pre-registered paired clean-window perf gate: hybrid (A) vs row-major (B), spec-on.
import os, re, sys, json, time, hashlib, subprocess, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
CHAT64_SHA = "70493242818d02ff5a5502e75e16ad794c7b82cd310198a6afbf21675ec9bc12"
NORM = ["IRIS_NO_Q4_TILED","IRIS_NO_Q4_WMMA","IRIS_NO_Q4_TBATCH","IRIS_NO_Q8_TBATCH","IRIS_NO_WMMA",
        "IRIS_NO_VERIFY_DECODE_ATTN","IRIS_NO_DFLASH_BLOCK","IRIS_NO_DFLASH_SPEC","IRIS_DFLASH",
        "IRIS_DFLASH_SPEC","IRIS_DFLASH_PMIN","IRIS_DFLASH_SPEC_NMAX","IRIS_SPEC_FORCE_ROUNDS","IRIS_DFLASH_STAGED_VERIFY","IRIS_DFLASH_STAGED_AUTO","IRIS_DFLASH_SPEC_TRACE",
        "IRIS_D3_PREGATE_DIR","IRIS_D3_DUMP_KV","IRIS_D3_MULTI_FILE","IRIS_D3_MULTI_GEN",
        "IRIS_REF_ATTN","IRIS_REF_DECODE_ATTN","IRIS_PROFILE","IRIS_DUMP_DECODE_LOGITS",
        "IRIS_USE_Q4_TBATCH","IRIS_USE_WMMA16_PREFETCH","IRIS_USE_WMMA16_BN128",
        "IRIS_TILED_Q4_FORCE_BASE","IRIS_TILED_Q4_FORCE_PF","IRIS_TILED_Q4_FORCE_FALLBACK",
        "IRIS_USE_Q4_TILED","IRIS_Q4_GENERIC_TILED","IRIS_D3_PERF_ASSERT","IRIS_NO_Q4_BM64","IRIS_NO_Q4_SIDE","IRIS_NO_FUSE_ATTN_MLP"]
SMOKE = os.environ.get("IRIS_PERF_SMOKE") == "1"
STATE = os.environ.get("IRIS_PERF_STATE", "logs/d3_perf_paired_state.json")
OUT = os.environ.get("IRIS_PERF_OUT", "logs/d3_perf_paired_results.json")
WIN = os.environ.get("IRIS_PERF_WINDOW", time.strftime("win%Y%m%d-%H%M%S"))
chat = open("logs/d3_chat64_tokens.txt").read().strip()
assert hashlib.sha256((chat+"\n").encode()).hexdigest() == CHAT64_SHA, "chat64 sha mismatch"
p128 = [l.strip() for l in open("logs/d3_multi5_tokens.txt") if l.strip()]
assert len(p128) == 5
CONFIGS = [("chat64", chat, 64, 1)]
if not SMOKE:
    CONFIGS = [("chat64", chat, 64, 8), ("p128", None, 128, 8)]
state = {}
if os.path.exists(STATE):
    state = json.load(open(STATE))
state.setdefault("pairs", {})
def save():
    tmp = STATE + ".tmp"
    json.dump(state, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)
def arm_env(arm):
    e = os.environ.copy()
    for k in NORM: e.pop(k, None)
    e["IRIS_DFLASH"] = "1"; e["IRIS_DFLASH_SPEC"] = "1"; e["IRIS_D3_PERF_ASSERT"] = "1"
    if arm == "A": e["IRIS_USE_Q4_TILED"] = "1"
    else: e["IRIS_NO_Q4_TILED"] = "1"
    return e
def run_one(arm, tokstr, gen_n):
    cmd = ["./build/iris-run","--model","models/iris/nemotron-q4.iris","--tokens",tokstr,"--gen",str(gen_n),"--ignore-eos","1"]
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=arm_env(arm), timeout=300)
    except subprocess.TimeoutExpired:
        print(f"PERF_TIMEOUT arm={arm} gen={gen_n}", flush=True); raise
    if r.returncode != 0:
        print("PERF_RUN_FAIL", arm, r.stderr[-600:], flush=True); raise RuntimeError("run failed")
    m = re.search(r"generated (\d+) tokens in ([0-9.]+)s", r.stdout)
    if not m: raise RuntimeError("no generated line: " + r.stdout[-200:])
    toks = r.stdout.strip().split(":",1)[-1].strip()
    return float(m.group(1)), float(m.group(2)), toks
def pair_key(cfg, pair, confirmation):
    return f"{'conf:' if confirmation else ''}{cfg}:{pair}"
def run_config_pairs(cfg, tokstr, gen_n, npairs, confirmation):
    for i in range(npairs):
        key = pair_key(cfg, i, confirmation)
        if key in state["pairs"]: continue
        order = "AB" if i % 2 == 0 else "BA"
        rec = {"config":cfg,"pair":i,"order":order,"confirmation":confirmation,"window":WIN}
        for arm in order:
            if cfg == "chat64":
                n, sec, toks = run_one(arm, tokstr, gen_n)
                rec[f"t{arm}"] = sec; rec[f"tok{arm}"] = toks
            else:
                ts=[]; oks=[]
                for pi,pt in enumerate(p128):
                    n, sec, toks = run_one(arm, pt, gen_n)
                    ts.append(sec); oks.append(toks)
                    rec[f"p{pi}_t{arm}"] = sec
                rec[f"t{arm}"] = sum(ts); rec[f"tok{arm}"] = oks
        if rec["tokA"] != rec["tokB"]:
            print(f"PERF_IDENTITY_FAIL {cfg} pair={i}", flush=True); raise RuntimeError("token identity mismatch")
        if cfg == "chat64":
            rec["ratio"] = rec["tB"] / rec["tA"]
            print(f"PERF_PAIR {cfg} conf={int(confirmation)} pair={i} order={order} tA={rec['tA']:.3f} tB={rec['tB']:.3f} ratio={rec['ratio']:.3f} tok_eq=1", flush=True)
        else:
            rs = [rec[f"p{pi}_tB"]/rec[f"p{pi}_tA"] for pi in range(5)]
            rec["ratios"] = rs
            print(f"PERF_PAIR {cfg} conf={int(confirmation)} pair={i} order={order} suite_tA={rec['tA']:.3f} tB={rec['tB']:.3f} ratios=" + ",".join(f"{x:.3f}" for x in rs), flush=True)
        state["pairs"][key] = rec; save()
def metrics(prefix_conf=False):
    res = {}
    for cfg in ["chat64","p128"]:
        recs = [r for k,r in state["pairs"].items() if r["config"]==cfg and r.get("confirmation",False)==prefix_conf]
        if not recs: continue
        if cfg=="chat64":
            rs=[r["ratio"] for r in recs]
            res[cfg]={"median":statistics.median(rs),"worst":min(rs),"n":len(rs),"pass":statistics.median(rs)>1.00}
        else:
            perprompt=[[r["ratios"][pi] for r in recs] for pi in range(5)]
            allr=[x for row in perprompt for x in row]
            pmed=[statistics.median(row) for row in perprompt]
            res[cfg]={"median":statistics.median(allr),"worst":min(allr),"prompt_med":pmed,"n":len(allr),
                      "pass": statistics.median(allr)>1.00 and min(pmed)>=0.80 and min(allr)>=0.60}
    return res
if SMOKE:
    run_config_pairs("chat64", chat, 64, 1, False)
    m = metrics(False)
    print("PERF_SMOKE_METRICS", json.dumps(m), flush=True); sys.exit(0 if m["chat64"]["n"]==1 else 1)
# ensure all base pairs complete
for cfg,tokstr,gen_n,npairs in CONFIGS:
    run_config_pairs(cfg,tokstr,gen_n,npairs,False)
m = metrics(False)
ok = all(m[c]["pass"] for c in ["chat64","p128"])
print("PERF_BASE_METRICS", json.dumps(m), flush=True)
confirm_used=False; final_status="PASS" if ok else "FAIL"
if not ok:
    confirm_used=True
    for cfg,tokstr,gen_n,npairs in CONFIGS:
        run_config_pairs(cfg,tokstr,gen_n,npairs,True)
    mc = metrics(True)
    print("PERF_CONF_METRICS", json.dumps(mc), flush=True)
    reproduced=False
    for c in ["chat64","p128"]:
        if not m[c]["pass"] and not mc[c]["pass"]: reproduced=True
        if not m[c]["pass"] and mc[c]["pass"]:
            # individual trigger categories
            if m[c]["median"]<=1.0 and mc[c]["median"]<=1.0: reproduced=True
    if reproduced: final_status="CONFIRMED_FAIL"
    else: final_status="PASS_NOT_REPRODUCED"
out = {"status":final_status,"window":WIN,"confirmation_used":confirm_used,"base":m,
       "confirmation": metrics(True) if confirm_used else None,"chat64_sha":CHAT64_SHA}
json.dump(out, open(OUT+".tmp","w"), indent=1); os.replace(OUT+".tmp", OUT)
print("D3_PERF_PAIRED_STATUS", final_status, flush=True)
# promotion is allowed only on strict PASS (not confirmed fail)
sys.exit(0 if final_status=="PASS" else 1)
