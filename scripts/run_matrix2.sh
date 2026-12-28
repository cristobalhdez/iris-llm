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

PID=$(lsof -ti tcp:18081 2>/dev/null || true)
[ -n "$PID" ] && kill $PID 2>/dev/null
sleep 1
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
# (Optional) pause your own GPU services via IRIS_IDLE_UNITS + scripts/with_idle.sh
sleep 1
echo "[$(date -Is)] GPU services handled externally via IRIS_IDLE_UNITS"
.venv/bin/python scripts/bench_matrix.py --out baselines/bench/matrix_part2.json --raw-out baselines/bench/matrix2.raw.jsonl --sections promptlen,thinking,effort
echo "[$(date -Is)] ==== MATRIX PART2 COMPLETE ===="
