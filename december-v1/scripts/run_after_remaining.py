#!/usr/bin/env python
"""Wait for the main benchmark chain, then run Qwen4 extras and the Qwen4 quality rerun."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
LOGS = os.path.join(WORK, "logs")
SERVER = os.path.join(WORK, "runtime", "b13689", "llama-server.exe")
MARK = os.path.join(LOGS, "run_all_remaining.out")
OUT = os.path.join(LOGS, "run_after_remaining.out")


def log(msg):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


while True:
    try:
        txt = open(MARK, "rb").read().replace(b"\x00", b"").decode("utf-8", "ignore")
    except OSError:
        txt = ""
    if "ALL DONE" in txt:
        break
    time.sleep(10)

log("main chain finished; starting qwen4_extras")
cmd = [sys.executable, os.path.join(HERE, "run_clean.py"),
       "--arms", "bench/arms_qwen4_extras.json",
       "--sequence", "q4_base_t8,q4_ub1024,q4_ub2048,q4_mtpmin,q4_t6,q4_dflash2_n4,q4_dflash2_n2,q4_noopoff,q4_base_t8",
       "--tag", "qwen4_extras", "--prompts", "prose,long3k", "--max-tokens", "128",
       "--server", SERVER]
with open(os.path.join(LOGS, "qwen4_extras_scheduler.out"), "w", encoding="utf-8", errors="ignore") as lf:
    rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=WORK).returncode
log(f"qwen4_extras done rc={rc}")

log("starting qwen4 long-context / TTFT run")
with open(os.path.join(LOGS, "qwen4_long.out"), "w", encoding="utf-8", errors="ignore") as lf:
    rc = subprocess.run([sys.executable, os.path.join(HERE, "bench.py"),
                         "--arms", "bench/arms_qwen4_extras.json",
                         "--sequence", "q4_base_t8", "--tag", "qwen4_long",
                         "--prompts", "prose,long8k", "--max-tokens", "64", "--ttft",
                         "--server", SERVER],
                        stdout=lf, stderr=subprocess.STDOUT, cwd=WORK).returncode
log(f"qwen4_long done rc={rc}")

log("starting qwen4 quality rerun")
with open(os.path.join(LOGS, "quality_qwen4.out"), "w", encoding="utf-8", errors="ignore") as lf:
    rc = subprocess.run([sys.executable, os.path.join(HERE, "quality.py"),
                         "--models", "bench/arms_quality.json", "--tag", "quality_qwen4",
                         "--only", "qwen4_35b", "--warmup", "320",
                         "--server", SERVER],
                        stdout=lf, stderr=subprocess.STDOUT, cwd=WORK).returncode
log(f"quality_qwen4 done rc={rc}")
log("ALL AFTER DONE")
