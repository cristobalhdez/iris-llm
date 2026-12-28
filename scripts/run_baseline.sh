#!/usr/bin/env bash
set -uo pipefail
cd "${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BIN=baselines/llama.cpp/build/bin/llama-server
PPL=baselines/llama.cpp/build/bin/llama-perplexity
MODEL=${IRIS_MODELS_DIR:-$HOME/models}/nemotron-3.5-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
DRAFT=${IRIS_MODELS_DIR:-$HOME/models}/nemotron-3.5-bolt-e4b/dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf
COMMON="-m $MODEL --alias nemotron-3.5-bolt-e4b --no-webui -ngl 99 -fa on -c 16384 -np 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --jinja --reasoning-budget -1 --reasoning-format deepseek --temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.0 --host 127.0.0.1 --port 18081 --seed 1234"

restore() {
  # (Optional) restore your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
  # (Optional) restore your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
  # (Optional) restore your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
echo "[$(date -Is)] GPU services managed externally via IRIS_IDLE_UNITS"
}
trap restore EXIT

mkdir -p baselines/bench baselines/quality
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
sleep 1
echo "[$(date -Is)] GPU services handled externally via IRIS_IDLE_UNITS"
python3 scripts/bench_server.py --help >/dev/null
# clear polluted partial outputs from the earlier attempt
rm -f baselines/bench/nodraft.json* baselines/bench/nodraft_server.log baselines/bench/sweep_n*.json* baselines/bench/sweep_n*_server.log baselines/bench/draft.json* baselines/bench/draft_server.log baselines/quality/*.log baselines/quality/q8_logits.bin

echo "[$(date -Is)] ==== NODRAFT BASELINE ===="
python3 scripts/bench_server.py --server-cmd "$BIN $COMMON" --log baselines/bench/nodraft_server.log --out baselines/bench/nodraft.json --tag baseline_nodraft

echo "[$(date -Is)] ==== DRAFT SWEEP ===="
for n in 1 2 3 4 5 6 7; do
  echo "[$(date -Is)] sweep n=$n"
  python3 scripts/bench_server.py --server-cmd "$BIN $COMMON -md $DRAFT --spec-type draft-dflash --spec-draft-n-max $n" --log "baselines/bench/sweep_n${n}_server.log" --out "baselines/bench/sweep_n${n}.json" --tag "draft_sweep_n${n}" --tasks prompts --prompt-indices 0 --n-predict 256 --warmups 1 --runs 1
done

BEST=$(python3 -c '
import json, sys
best=None; bestv=-1
for n in range(1,8):
    try:
        d=json.load(open("baselines/bench/sweep_n%d.json" % n))
        ps=[r["timings"]["predicted_per_second"] for r in d["prompts"][0]["runs"]]
        v=sum(ps)/len(ps)
        print("n=%d: predicted_per_second=%.3f" % (n, v), file=sys.stderr)
        if v>bestv: bestv=v; best=n
    except Exception as e:
        print("n=",n,"err",e, file=sys.stderr)
print(best)
')
echo "[$(date -Is)] best spec-draft-n-max = $BEST"
echo "$BEST" > baselines/bench/draft_best_n.txt

echo "[$(date -Is)] ==== DRAFT BASELINE (n=$BEST) ===="
python3 scripts/bench_server.py --server-cmd "$BIN $COMMON -md $DRAFT --spec-type draft-dflash --spec-draft-n-max $BEST" --log baselines/bench/draft_server.log --out baselines/bench/draft.json --tag "baseline_draft_n$BEST"

echo "[$(date -Is)] ==== QUALITY TARGET (perplexity) ===="
"$PPL" -m models/gguf/ref/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf -f baselines/data/wikitext-2-raw/wiki.test.raw -c 512 --chunks 100 --save-all-logits baselines/quality/q8_logits.bin -ngl 99 -fa on > baselines/quality/q8_perplexity.log 2>&1
echo "q8 ppl rc=$?"
"$PPL" -m "$MODEL" -f baselines/data/wikitext-2-raw/wiki.test.raw -c 512 --chunks 100 --kl-divergence --kl-divergence-base baselines/quality/q8_logits.bin -ngl 99 -fa on > baselines/quality/ud_q4_perplexity.log 2>&1
echo "ud ppl rc=$?"

echo "[$(date -Is)] ==== BASELINE COMPLETE ===="
