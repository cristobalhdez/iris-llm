#!/bin/bash
# Cron entry-point for the Q4 all-role tiled prefill gate (runs with fresh groups via cron).
set -uo pipefail
WT="${IRIS_WORKTREE:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$WT" || exit 1
LOCK=/tmp/pft_gate.lock
exec 9>"$LOCK"
flock -n 9 || exit 0
[ -f logs/pft_gate.done ] && exit 0
export PATH=/usr/local/bin:/usr/bin:/bin
bash scripts/prefill_tiled_gate.sh > logs/pft_gate.log 2>&1
echo "gate rc=$? finished $(date -Is)" >> logs/pft_gate.log
touch logs/pft_gate.done
