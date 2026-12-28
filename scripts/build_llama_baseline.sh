#!/usr/bin/env bash
set -euo pipefail
ROOT="${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
BASE=$ROOT/baselines/llama.cpp
mkdir -p "$ROOT/baselines"
if [ ! -d "$BASE/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$BASE"
fi
cd "$BASE"
git rev-parse HEAD > "$ROOT/baselines/llama_commit.txt"
git log --oneline -1 >> "$ROOT/baselines/llama_commit.txt"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON 2>&1 | tail -30
cmake --build build -j "$(nproc)" 2>&1 | tail -40
echo "BUILD COMPLETE: $(ls build/bin/llama-server)"
