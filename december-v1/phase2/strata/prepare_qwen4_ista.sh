#!/usr/bin/env bash
# Prepare ISTA Qwen4 IQ3_XXS for Strata q4-lite (Windows, run from anywhere).
set -euo pipefail
ROOT="/c/Users/abhay/Downloads/llm-inference/work"
SRC="$ROOT/runtime/strata_src/Strata-main"
M="$ROOT/models/ista_qwen4_iq3xxs"
OUT="$M/strata"
SHARD1="$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
NGRAM="$M/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
mkdir -p "$OUT"
cd "$SRC/terminal"
echo "[$(date +%H:%M:%S)] split trunk"
if [ ! -f "$OUT/trunk.gguf" ]; then
  python tools/qwen4_split_gguf.py --gguf "$SHARD1" --out "$OUT/trunk.gguf"
fi
echo "[$(date +%H:%M:%S)] iq_pack"
if [ ! -f "$OUT/pack/dense.txt" ] && [ ! -f "$OUT/pack/pack.json" ]; then
  python tools/iq_pack.py --gguf "$OUT/trunk.gguf" --out "$OUT/pack" --compat-bf16
fi
echo "[$(date +%H:%M:%S)] profile"
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out "$OUT/expert-profile.bin"
echo "[$(date +%H:%M:%S)] done"
ls -lh "$OUT" "$OUT/pack" | head -40
