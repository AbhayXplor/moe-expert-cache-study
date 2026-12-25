#!/usr/bin/env python
"""
run_clean.py -- run a bench.py sequence one arm at a time, but only in clean GPU windows.

The laptop may run other jobs that use Ollama and hold 4-7 GB of VRAM. This wrapper:
  - waits until VRAM is low and no Ollama runner process exists;
  - if only idle Ollama runners hold VRAM and no matrix job is running, unloads them
    with `ollama stop <model>`;
  - runs one arm via bench.py as its own process (fresh server, fresh run JSON);
  - retries an arm if bench.py marked it contaminated or the process failed.
Merged single-arm JSONs are written to bench/runs/<tag>_merged.json.
Usage:
  python scripts/run_clean.py --arms bench/arms.json --sequence a,b,a --tag mytag [--prompts prose,long3k] [--max-tokens 128] [--retries 3]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import bench

RUNS = bench.RUNS
LOGS = bench.LOGS


def matrix_job_running():
    """True if another (non-this-project) script is actively using Ollama."""
    if bench.psutil is None:
        return False
    for p in bench.psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or [])
            if "llm-inference" in cmd or "run_clean" in cmd:
                continue
            if name.startswith("python") or name.startswith("node"):
                if "mg_" in cmd or "ollama" in cmd.lower():
                    return True
        except Exception:
            continue
    return False


def stop_idle_ollama():
    """Unload idle Ollama models only when no matrix job is active."""
    if matrix_job_running():
        return
    try:
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10).stdout
        names = []
        for line in ps.splitlines()[1:]:
            parts = line.split()
            if parts and not line.startswith("NAME"):
                names.append(parts[0])
        for n in names:
            print(f"  unloading idle Ollama model {n}", flush=True)
            subprocess.run(["ollama", "stop", n], capture_output=True, text=True, timeout=20)
    except Exception as e:
        print("  ollama stop failed:", e, flush=True)


def wait_window(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        g = bench.gpu_stats()
        used = g.get("vram_used_mib")
        ext = bench.external_tenants()
        if used is not None and used <= 250 and not ext and not matrix_job_running():
            return True
        if used is not None and used > 250 and ext:
            # models left loaded by a finished job; unload only if no job is running
            stop_idle_ollama()
        time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", default="prose,long3k")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--wait-timeout", type=int, default=900)
    ap.add_argument("--server", default=bench.SERVER)
    args = ap.parse_args()

    seq = [x.strip() for x in args.sequence.split(",") if x.strip()]
    merged = {"tag": args.tag, "parts": [], "arms": {}}
    merged_path = os.path.join(RUNS, f"{args.tag}_merged.json")
    for idx, arm in enumerate(seq):
        ok = False
        for attempt in range(args.retries + 1):
            print(f"\n### [{idx+1}/{len(seq)}] arm={arm} attempt={attempt+1}: waiting for clean GPU window", flush=True)
            if not wait_window(args.wait_timeout):
                print("  no clean window; will retry", flush=True)
                continue
            tag = f"{args.tag}__{idx:02d}_{arm}"
            cmd = [sys.executable, os.path.join(HERE, "bench.py"), "--arms", args.arms,
                   "--sequence", arm, "--tag", tag, "--prompts", args.prompts,
                   "--max-tokens", str(args.max_tokens), "--server", args.server]
            log = os.path.join(LOGS, f"{tag}.out")
            print("  running:", " ".join(cmd), flush=True)
            with open(log, "w", encoding="utf-8", errors="ignore") as lf:
                p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=WORK)
            jpath = os.path.join(RUNS, f"{tag}.json")
            data = None
            if p.returncode == 0 and os.path.exists(jpath):
                try:
                    data = json.load(open(jpath))
                except Exception:
                    data = None
            if data:
                entries = data["arms"].get(arm, [])
                bad = (not entries) or any(e.get("contaminated") or not e.get("load_ok", True) or
                                           any(g.get("error") or g.get("timings") == {} for g in e.get("generations", []))
                                           for e in entries)
                if not bad:
                    for e in entries:
                        merged["arms"].setdefault(arm, []).append(e)
                    merged["parts"].append(tag)
                    json.dump(merged, open(merged_path, "w"), indent=2)
                    print(f"  CLEAN: {arm} -> {[(g['prompt'], round(g['timings'].get('predicted_per_second', 0) or 0, 1)) for e in entries for g in e['generations']]}", flush=True)
                    ok = True
                    break
                print(f"  contaminated/failed result for {arm}", flush=True)
                print(open(log, errors="ignore").read()[-800:], flush=True)
            else:
                print("  bench failed; log tail:", flush=True)
                print(open(log, errors="ignore").read()[-800:], flush=True)
            # wait for VRAM drain after failed attempt
            time.sleep(5)
        if not ok:
            print(f"  !! could not get clean run for {arm} after {args.retries+1} attempts", flush=True)
    print(f"\nwrote {merged_path}", flush=True)


if __name__ == "__main__":
    main()
