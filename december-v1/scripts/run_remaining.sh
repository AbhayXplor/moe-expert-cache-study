#!/usr/bin/env bash
# Sequential clean-window benchmark chain for the remaining arms.
set -u
cd /c/Users/abhay/Downloads/llm-inference/work
PY=python
run() {
  tag="$1"; arms="$2"; seq="$3"; prompts="$4"; max="$5"; server="${6:-$PWD/runtime/b13689/llama-server.exe}"
  echo "=== START $tag $(date +%H:%M:%S) ==="
  $PY scripts/run_clean.py --arms "$arms" --sequence "$seq" --tag "$tag" \
      --prompts "$prompts" --max-tokens "$max" --server "$server" \
      > "logs/${tag}_scheduler.out" 2>&1
  echo "=== END $tag rc=$? $(date +%H:%M:%S) ==="
}

run dense_v2 bench/arms_dense_v2.json \
  qwen35_ub512,qwen35_ub4096,qwen35_ub512,qwen35_ub4096,gemma4_base,gemma4_mtp4,gemma4_mtp6,gemma4_mtp4_q8kv,gemma4_base_q8kv,gemma4_base,gemma4_mtp4 \
  prose,long3k 128

run bonsai bench/arms_bonsai.json \
  bonsai_base_16k,bonsai_mtp3_16k,bonsai_base_16k,bonsai_mtp3_16k,bonsai_mtp3_32k \
  prose,long3k 128

run gptoss bench/arms_gptoss.json \
  gptoss_cpu,gptoss_ncmoe12,gptoss_cpu_eagle3,gptoss_ncmoe12_eagle3,gptoss_ncmoe16,gptoss_cpu_q8kv_eagle3 \
  prose,long3k 128

run qwen36 bench/arms_qwen36.json \
  old_base,old_cache2048,new_base,new_cache3072_s0,new_cache3072_s085,new_cache4096_s085,new_base,new_cache3072_s085,old_base \
  prose,long3k 128

echo "=== ALL DONE $(date +%H:%M:%S) ==="
