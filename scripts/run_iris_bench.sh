#!/usr/bin/env bash
set -uo pipefail
cd "${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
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
.venv/bin/python scripts/bench_iris.py --mode "$1" --out "${2:-baselines/bench/iris_bench.json}" --runs "${3:-3}" --n-predict "${4:-512}"
echo "[$(date -Is)] ==== IRIS BENCH DONE ===="
