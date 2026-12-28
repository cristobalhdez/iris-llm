#!/bin/bash
# Full D3a gate suite: run after every kernel landing; exits nonzero on any red gate.
set -euo pipefail
cd "$(dirname "$0")/.."
unset IRIS_FAST IRIS_NO_FAST
./scripts/d3_gate_pregate.sh
./scripts/d3_gate_equiv5.sh
./scripts/d3_gate_force.sh
./scripts/d3_gate_pmin_det.sh
echo "D3A_GATES_ALL PASS"
