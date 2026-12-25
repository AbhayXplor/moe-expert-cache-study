#!/usr/bin/env python
"""bench_strata.py - benchmark Strata server configs with the bench.py prompts and metrics.

Starts terminal/serve/server.py --engine strata --config <cfg> per arm, in clean GPU windows
only (VRAM <= 250 MiB, no external Ollama runner), warms up, sends the same PROMPTS as
bench.py with temperature 0 / seed 0 / cache_prompt false, records Strata's llama.cpp-style
timings, VRAM/RAM/temperature/power, optional streaming TTFT, and writes merged JSON to
bench/runs/<tag>_merged.json.

Usage:
  python scripts/bench_strata.py --arms phase2/strata/arms_strata.json \
      --sequence base,base --tag phase2_strata_base --prompts prose,long3k --max-tokens 128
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
import run_clean

RUNS = bench.RUNS
LOGS = bench.LOGS
STRATA_TERMINAL = os.path.join(WORK, "runtime", "strata_src", "Strata-main", "terminal")


def kill_tree(proc):
    kids = []
    if bench.psutil is not None:
        try:
            p = bench.psutil.Process(proc.pid)
            kids = p.children(recursive=True)
        except Exception:
            kids = []
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=12)
    except Exception:
        pass
    for k in kids:
        try:
            if k.is_running():
                k.terminate()
        except Exception:
            pass
    time.sleep(1)
    for k in kids:
        try:
            if k.is_running():
                k.kill()
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, text=True)


def wait_server_ready(port, proc, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with bench.urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", default="prose,long3k")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--load-timeout", type=int, default=1200)
    ap.add_argument("--ram-ceiling", type=float, default=55.0)
    ap.add_argument("--wait-clean", type=int, default=1200)
    ap.add_argument("--ttft", action="store_true")
    ap.add_argument("--max-long8k", action="store_true", help="also run long8k")
    args = ap.parse_args()

    arms_path = args.arms if os.path.isabs(args.arms) else os.path.join(WORK, args.arms)
    with open(arms_path) as f:
        arms = json.load(f)
    seq = [x.strip() for x in args.sequence.split(",") if x.strip()]
    for n in seq:
        if n not in arms:
            sys.exit(f"unknown arm {n}; have {list(arms)}")
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if args.max_long8k and "long8k" not in prompts:
        prompts.append("long8k")

    results = {"tag": args.tag, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
               "engine": "strata", "prompts": prompts, "max_tokens": args.max_tokens,
               "sequence": seq, "arms": {}}
    out_path = os.path.join(RUNS, f"{args.tag}.json")

    for name in seq:
        arm = arms[name]
        cfg_rel = arm["config"]
        cfg_path = cfg_rel if os.path.isabs(cfg_rel) else os.path.join(WORK, cfg_rel)
        with open(cfg_path) as f:
            cfg = json.load(f)
        clean = run_clean.wait_window(timeout=args.wait_clean)
        g_before = bench.gpu_stats()
        if not clean:
            entry = {"arm": name, "config": cfg_path, "contaminated": True,
                     "load_ok": False, "load_error": "no clean GPU window",
                     "gpu_before": g_before}
            results["arms"].setdefault(name, []).append(entry)
            print(f"  [{name}] NO CLEAN WINDOW (vram={g_before.get('vram_used_mib')})", flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            continue
        port = bench.free_port(8200)
        logpath = os.path.join(LOGS, f"{args.tag}_{name}_{time.strftime('%H%M%S')}.strata.log")
        print(f"\n=== strata arm={name} port={port} config={cfg_rel} vram_before={g_before.get('vram_used_mib')}", flush=True)
        logf = open(logpath, "w", encoding="utf-8", errors="ignore")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        cmd = [sys.executable, os.path.join("serve", "server.py"), "--engine", "strata",
               "--config", cfg_path, "--host", "127.0.0.1", "--port", str(port), "--no-api-key"]
        tload = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=STRATA_TERMINAL, env=env)
        wd = bench.Watchdog(proc, args.ram_ceiling)
        wd.start()
        entry = {"arm": name, "config": cfg_path, "config_json": cfg, "cmd": cmd,
                 "extra_body": arm.get("extra_body", {"reasoning_effort": "off"}),
                 "log": logpath, "generations": [], "gpu_idle_before": g_before,
                 "vram_idle_ok": True}
        if not wait_server_ready(port, proc, args.load_timeout):
            entry["load_ok"] = False
            entry["load_error"] = "server failed or health timeout"
            entry["watchdog_tripped"] = wd.tripped
            kill_tree(proc)
            wd.stop()
            logf.close()
            with open(logpath, errors="ignore") as f:
                entry["log_tail"] = f.read()[-6000:]
            results["arms"].setdefault(name, []).append(entry)
            print("  LOAD FAILED", flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            continue
        entry["load_ok"] = True
        entry["load_s"] = round(time.perf_counter() - tload, 2)
        entry["gpu_after_load"] = bench.gpu_stats()
        # warmup (not recorded)
        try:
            bench.chat(port, "Say hello in one word.", 8, entry["extra_body"], timeout=600)
        except Exception as e:
            entry["warmup_error"] = str(e)
        wt = arm.get("warmup_tokens", 320)
        if wt:
            try:
                wout = bench.chat(port, bench.PROMPTS["prose"], wt, entry["extra_body"], timeout=1800)
                entry["warmup_tokens"] = wt
                entry["warmup_decode_tps"] = round(wout["timings"].get("predicted_per_second", 0), 2)
                print(f"  [{name}] warmup {wt} tok decode={entry['warmup_decode_tps']} tok/s", flush=True)
            except Exception as e:
                entry["warmup_tokens_error"] = str(e)
        reps = arm.get("reps", 1)
        for rep in range(reps):
            for pn in prompts:
                if pn not in bench.PROMPTS:
                    continue
                if bench.external_tenants():
                    entry["contaminated"] = True
                    print("  !! external Ollama runner detected -- aborting arm", flush=True)
                    break
                prompt = bench.PROMPTS[pn]
                max_tok = arm.get("max_tokens", args.max_tokens)
                sampler = bench.Sampler()
                sampler.start()
                try:
                    t0 = time.perf_counter()
                    out = bench.chat(port, prompt, max_tok, entry["extra_body"], timeout=3600)
                    wall = time.perf_counter() - t0
                except Exception as e:
                    out = {"error": str(e), "content": "", "reasoning": "", "timings": {}, "wall_s": 0}
                    wall = 0
                sampler.stop()
                sampler.join(timeout=2)
                smp = sampler.samples

                def mx(k):
                    vals = [s[k] for s in smp if s.get(k) is not None]
                    return max(vals) if vals else None

                def avg(k):
                    vals = [s[k] for s in smp if s.get(k) is not None]
                    return round(sum(vals) / len(vals), 1) if vals else None

                rec = {"rep": rep, "prompt": pn, "wall_s": round(wall, 3),
                       "timings": out.get("timings", {}),
                       "content_chars": len(out.get("content", "")),
                       "reasoning_chars": len(out.get("reasoning", "")),
                       "out_hash": bench.sha(out.get("content", "") + "|" + out.get("reasoning", "")),
                       "peak_vram_mib": mx("vram_used_mib"), "peak_ram_gb": mx("ram_used_gb"),
                       "max_temp_c": mx("temp_c"), "avg_power_w": avg("power_w"),
                       "max_power_w": mx("power_w"), "gpu_util_avg": avg("gpu_util"),
                       "sm_mhz_avg": avg("sm_mhz"), "cpu_busy_avg": avg("cpu_busy_pct"),
                       "cpu_busy_max": mx("cpu_busy_pct")}
                if "error" in out:
                    rec["error"] = out["error"]
                if bench.external_tenants():
                    rec["contaminated"] = True
                    entry["contaminated"] = True
                entry["generations"].append(rec)
                t = rec["timings"]
                print(f"  [{name}] rep{rep} {pn} decode={t.get('predicted_per_second')} tok/s "
                      f"prefill={t.get('prompt_per_second')} tok/s prompt_n={t.get('prompt_n')} "
                      f"cache_n={t.get('cache_n')} pred_n={t.get('predicted_n')} "
                      f"draft={t.get('draft_n_accepted')}/{t.get('draft_n')} "
                      f"chars={rec['content_chars']} vram={rec['peak_vram_mib']} ram={rec['peak_ram_gb']}", flush=True)
            if entry.get("contaminated"):
                break
        if args.ttft:
            try:
                tt = bench.stream_ttft(port, bench.PROMPTS["long3k"], 16, entry["extra_body"])
                entry["ttft_long3k"] = tt
                print(f"  [{name}] TTFT long3k={tt['ttft_s'] and round(tt['ttft_s'], 3)}s", flush=True)
            except Exception as e:
                entry["ttft_error"] = str(e)
        entry["watchdog_tripped"] = wd.tripped
        entry["watchdog_peak_ram_gb"] = round(wd.peak, 2)
        wd.stop()
        kill_tree(proc)
        logf.close()
        with open(logpath, errors="ignore") as f:
            entry["log_tail"] = f.read()[-4000:]
        # let VRAM drain before next arm
        t0 = time.time()
        while time.time() - t0 < 60:
            g = bench.gpu_stats()
            if g.get("vram_used_mib") is not None and g["vram_used_mib"] <= 500:
                break
            time.sleep(1)
        results["arms"].setdefault(name, []).append(entry)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
