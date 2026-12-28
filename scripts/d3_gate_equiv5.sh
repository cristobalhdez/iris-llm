#!/bin/bash
# Single-process 5 prompts x 128 tokens greedy speculative equivalence (100% identity required)
set -euo pipefail
cd "$(dirname "$0")/.."
env -u IRIS_DFLASH_SPEC_TRACE IRIS_DFLASH=1 IRIS_D3_MULTI_FILE=logs/d3_multi5_tokens.txt IRIS_D3_MULTI_GEN=128 \
  bash scripts/with_idle.sh ./build/iris-run --model models/iris/nemotron-q4.iris --tokens 2 --ignore-eos 1 | tee /tmp/d3_equiv5_gate.out
grep -q "MULTI_SUMMARY prompts=5 all_ident=1 token_identity=100.0000%" /tmp/d3_equiv5_gate.out
