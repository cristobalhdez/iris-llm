#!/usr/bin/env bash
set -uo pipefail
cd "${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BIN=baselines/llama.cpp/build/bin/llama-server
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
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
sleep 1
echo "[$(date -Is)] GPU services managed externally via IRIS_IDLE_UNITS"
python3 scripts/bench_server.py --server-cmd "$BIN $COMMON" --log baselines/bench/nodraft_clean_server.log --out baselines/bench/nodraft_clean.json --tag baseline_nodraft_clean
python3 scripts/bench_server.py --server-cmd "$BIN $COMMON -md $DRAFT --spec-type draft-dflash --spec-draft-n-max 4" --log baselines/bench/draft_clean_server.log --out baselines/bench/draft_clean.json --tag baseline_draft_n4_clean
echo "[$(date -Is)] ==== BASELINE CLEAN DONE ===="
