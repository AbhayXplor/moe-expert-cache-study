#!/usr/bin/env python
"""Inkling-2-Mini bench, then follow-up arms (gpt-oss/bonsai/Qwen4)."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
LOGS = os.path.join(WORK, "logs")
SERVER = os.path.join(WORK, "runtime", "b13689", "llama-server.exe")

JOBS = [
    ("inkling", "bench/arms_inkling.json",
     "inkling_base,inkling_s000,inkling_cache2304,inkling_cache4096,inkling_t8,"
     "inkling_dspark2,inkling_dspark3,inkling_base", "prose,long3k", 128),
    ("followup", "bench/arms_followup.json",
     "gptoss_ncmoe10,gptoss_ncmoe12_eagle3_n2,gptoss_ncmoe12_eagle3_n1,"
     "bonsai_mtp3_nopmin,bonsai_mtp4_nopmin,q4_mtppmin", "prose,long3k", 128),
]

with open(os.path.join(LOGS, "run_inkling_followup.out"), "w", encoding="utf-8", buffering=1) as out:
    for tag, arms, seq, prompts, maxtok in JOBS:
        out.write(f"=== START {tag} {time.strftime('%H:%M:%S')} ===\n")
        cmd = [sys.executable, os.path.join(HERE, "run_clean.py"), "--arms", arms,
               "--sequence", seq, "--tag", tag, "--prompts", prompts,
               "--max-tokens", str(maxtok), "--server", SERVER]
        with open(os.path.join(LOGS, f"{tag}_scheduler.out"), "w", encoding="utf-8", errors="ignore") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=WORK).returncode
        out.write(f"=== END {tag} rc={rc} {time.strftime('%H:%M:%S')} ===\n")
    out.write(f"=== ALL DONE {time.strftime('%H:%M:%S')} ===\n")
