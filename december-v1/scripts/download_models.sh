#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
mkdir -p models logs
log=logs/download.log
dl() {
  local url="$1" out="$2"
  echo "[$(date +%H:%M:%S)] START $out" >> "$log"
  curl -L -C - --retry 5 --retry-delay 3 -s -o "$out" "$url"
  echo "[$(date +%H:%M:%S)] DONE $out rc=$? size=$(stat -c%s "$out" 2>/dev/null)" >> "$log"
}

dl "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf" "models/Qwen3.5-9B-Q4_K_M.gguf" &
dl "https://huggingface.co/unsloth/gemma-4-12b-it-qat-GGUF/resolve/main/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf" "models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf" &
dl "https://huggingface.co/unsloth/gemma-4-12b-it-qat-GGUF/resolve/main/MTP/mtp-gemma-4-12B-it-Q4_0.gguf" "models/mtp-gemma-4-12B-it-Q4_0.gguf" &
dl "https://huggingface.co/unsloth/gemma-4-12b-it-qat-GGUF/resolve/main/mtp-gemma-4-12B-it.gguf" "models/mtp-gemma-4-12B-it.gguf" &
wait
dl "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" "models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" &
dl "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf" "models/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf" &
dl "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf" "models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf" &
wait
echo "[$(date +%H:%M:%S)] ALL_DONE" >> "$log"
