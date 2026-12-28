#!/usr/bin/env bash
# Run a command during a clean idle window.
# Set IRIS_IDLE_UNITS="unit1.service unit2.timer" to pause specific systemd units
# during the window and automatically restore whichever ones were active on entry.
# When IRIS_IDLE_UNITS is unset/empty, this wrapper simply executes "$@".
set -uo pipefail
if [ "${IDLE_WRAPPED:-0}" = "1" ] || [ -z "${IRIS_IDLE_UNITS:-}" ]; then
  exec "$@"
fi
UNITS="$IRIS_IDLE_UNITS"
declare -A WAS
for u in $UNITS; do
  if [ "$(systemctl is-active "$u" 2>/dev/null || true)" = "active" ]; then WAS[$u]=1; else WAS[$u]=0; fi
done
ROOT="${IRIS_IDLE_ROOT:-$(cd "$(dirname "$0")/.." 2>/dev/null && pwd || echo .)}"
WAS_FILE="$ROOT/logs/idle_was_${IRIS_PERF_WINDOW:-nowin}_$(date +%Y%m%d-%H%M%S)_$$.txt"
if mkdir -p "$ROOT/logs"; then
  { echo "window=${IRIS_PERF_WINDOW:-nowin}"; for u in $UNITS; do echo "$u=${WAS[$u]}"; done; } > "$WAS_FILE" || true
fi
restore() {
  local rc=$?
  for u in $UNITS; do
    if [ "${WAS[$u]}" = "1" ]; then
      sudo systemctl start "$u" 2>&1 || echo "[idle] WARN: restore $u failed" >&2
    fi
  done
  exit $rc
}
trap restore EXIT INT TERM HUP
for u in $UNITS; do
  if [ "${WAS[$u]}" = "1" ]; then
    sudo systemctl stop "$u" 2>/dev/null || true
  fi
done
sleep 1
export IDLE_WRAPPED=1
"$@"
exit $?
