#!/usr/bin/env bash
set -uo pipefail
ROOT="${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SRC=$ROOT/models/src
REF=$ROOT/models/gguf/ref
MAIN=$SRC/nemotron-3.5-bolt-e4b-bf16
DFL=$SRC/nvidia-nemotron-3.5-bolt-e4b-dflash-nvfp4
mkdir -p "$MAIN" "$DFL" "$REF"

fetch() {
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  echo "[$(date -Is)] FETCH $dest"
  curl -fsSL --retry 5 --retry-delay 3 --retry-all-errors -C - -o "$dest" "$url"
  echo "[$(date -Is)] DONE $dest $(stat -c%s "$dest" 2>/dev/null || echo '?')"
}

base=https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/resolve/main
for f in README.md config.json generation_config.json processor_config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors.index.json; do
  fetch "$base/$f" "$MAIN/$f"
done
fetch "$base/model-frozen-shared-kv.safetensors" "$MAIN/model-frozen-shared-kv.safetensors"
fetch "$base/model-00001-of-00001.safetensors" "$MAIN/model-00001-of-00001.safetensors"

dflash=https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4/resolve/main
for f in README.md config.json hf_quant_config.json model.safetensors; do
  fetch "$dflash/$f" "$DFL/$f"
done

fetch "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash/resolve/main/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf" "$REF/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf"
fetch "https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf" "$REF/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf"

echo "[$(date -Is)] HASHING"
find "$SRC" "$REF" -type f \( -name '*.safetensors' -o -name '*.gguf' \) | sort | while read -r file; do
  sha256sum "$file"
done > "$ROOT/logs/sha256.txt"
echo "[$(date -Is)] ALL FETCH COMPLETE"
