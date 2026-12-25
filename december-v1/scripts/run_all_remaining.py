#!/usr/bin/env python
"""Run all remaining benchmark suites sequentially in clean GPU windows."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
LOGS = os.path.join(WORK, "logs")
SERVER = os.path.join(WORK, "runtime", "b13689", "llama-server.exe")

JOBS = [
    ("dense_v2", "bench/arms_dense_v2.json",
     "qwen35_ub512,qwen35_ub4096,qwen35_ub512,qwen35_ub4096,gemma4_base,gemma4_mtp4,"
     "gemma4_mtp6,gemma4_mtp4_q8kv,gemma4_base_q8kv,gemma4_base,gemma4_mtp4", "prose,long3k", 128),
    ("bonsai", "bench/arms_bonsai.json",
     "bonsai_base_16k,bonsai_mtp3_16k,bonsai_base_16k,bonsai_mtp3_16k,bonsai_mtp3_32k", "prose,long3k", 128),
    ("gptoss", "bench/arms_gptoss.json",
     "gptoss_cpu,gptoss_ncmoe12,gptoss_cpu_eagle3,gptoss_ncmoe12_eagle3,gptoss_ncmoe16,"
     "gptoss_cpu_q8kv_eagle3", "prose,long3k", 128),
    ("qwen36", "bench/arms_qwen36.json",
     "old_base,old_cache2048,new_base,new_cache3072_s0,new_cache3072_s085,new_cache4096_s085,"
     "new_base,new_cache3072_s085,old_base", "prose,long3k", 128),
]

with open(os.path.join(LOGS, "run_all_remaining.out"), "w", encoding="utf-8", buffering=1) as out:
    for tag, arms, seq, prompts, maxtok in JOBS:
        out.write(f"=== START {tag} {time.strftime('%H:%M:%S')} ===\n")
        cmd = [sys.executable, os.path.join(HERE, "run_clean.py"), "--arms", arms,
               "--sequence", seq, "--tag", tag, "--prompts", prompts,
               "--max-tokens", str(maxtok), "--server", SERVER]
        logf = os.path.join(LOGS, f"{tag}_scheduler.out")
        with open(logf, "w", encoding="utf-8", errors="ignore") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=WORK).returncode
        out.write(f"=== END {tag} rc={rc} {time.strftime('%H:%M:%S')} ===\n")
    out.write(f"=== ALL DONE {time.strftime('%H:%M:%S')} ===\n")
