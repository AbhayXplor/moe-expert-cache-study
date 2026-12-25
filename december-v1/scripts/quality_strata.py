#!/usr/bin/env python
"""quality_strata.py - run quality.TESTS against a Strata server config.

Usage:
  python scripts/quality_strata.py --config phase2/strata/config_ista_df2_s2.json \
      --tag phase2_quality_strata_df2_s2 --warmup 320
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
import quality
import run_clean
import bench_strata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extra", default='{"reasoning_effort": "off"}')
    ap.add_argument("--warmup", type=int, default=320)
    ap.add_argument("--load-timeout", type=int, default=300)
    ap.add_argument("--wait-clean", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=600)
    args = ap.parse_args()
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(WORK, args.config)
    with open(cfg_path) as f:
        cfg = json.load(f)
    extra = json.loads(args.extra)
    out_path = os.path.join(bench.RUNS, f"{args.tag}.json")
    out = {"tag": args.tag, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "engine": "strata", "config": cfg_path,
           "engine_exe": bench.file_prov(cfg["exe"]), "tests": {}}

    if not run_clean.wait_window(timeout=args.wait_clean):
        out["contaminated"] = True
        out["error"] = "no clean GPU window"
        json.dump(out, open(out_path, "w"), indent=2)
        print("no clean GPU window", flush=True)
        return
    port = bench.free_port(8400)
    logpath = os.path.join(bench.LOGS, f"{args.tag}.strata.log")
    logf = open(logpath, "w", encoding="utf-8", errors="ignore")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    cmd = [sys.executable, os.path.join("serve", "server.py"), "--engine", "strata",
           "--config", cfg_path, "--host", "127.0.0.1", "--port", str(port), "--no-api-key"]
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                            cwd=bench_strata.STRATA_TERMINAL, env=env)
    wd = bench.Watchdog(proc, 55.0)
    wd.start()
    out["cmd"] = cmd
    out["log"] = logpath
    tload = time.perf_counter()
    if not bench_strata.wait_server_ready(port, proc, args.load_timeout):
        out["load_ok"] = False
        out["log_tail"] = open(logpath, errors="ignore").read()[-3000:]
        bench_strata.kill_tree(proc)
        wd.stop()
        logf.close()
        json.dump(out, open(out_path, "w"), indent=2)
        print("LOAD FAILED", flush=True)
        return
    out["load_ok"] = True
    out["load_s"] = round(time.perf_counter() - tload, 2)
    print(f"strata quality load_s={out['load_s']} port={port}", flush=True)
    try:
        if args.warmup > 0:
            filler = ("The archive records describe routine equipment checks and weather observations. " * 80)
            ask_out = quality.ask(port, [{"role": "user", "content": filler[:args.warmup * 4] + "\nReply with OK."}],
                                  extra, 8)
            out["warmup"] = {"wall_s": ask_out.get("wall_s"), "timings": ask_out.get("timings")}
            print(f"warmup wall={ask_out.get('wall_s'):.2f}s", flush=True)
        else:
            quality.ask(port, [{"role": "user", "content": "Say hi."}], extra, 8)
        passed = 0
        for tname, t in quality.TESTS:
            try:
                r = quality.ask(port, [{"role": "user", "content": t["prompt"]}], extra,
                                max(t.get("max_tokens", 400), args.max_tokens), tools=t.get("tools"))
                try:
                    ok = bool(t["check"](r))
                except Exception as e:
                    ok = False
                    r["check_error"] = str(e)
            except Exception as e:
                detail = str(e)
                try:
                    detail += " | " + e.read().decode(errors="ignore")[:300]
                except Exception:
                    pass
                r = {"error": detail, "content": ""}
                ok = False
            passed += int(ok)
            out["tests"][tname] = {"pass": ok, "content": r.get("content", ""),
                                   "error": r.get("error"),
                                   "reasoning_chars": len(r.get("reasoning", "")),
                                   "tool_calls": r.get("tool_calls"), "wall_s": r.get("wall_s"),
                                   "timings": r.get("timings")}
            print(f"  {tname}: {'PASS' if ok else 'FAIL'} ({len(r.get('content', ''))} chars, {r.get('wall_s') and round(r['wall_s'], 2)}s)", flush=True)
        out["score"] = f"{passed}/{len(quality.TESTS)}"
        out["passed"] = passed
        out["contaminated"] = bool(bench.external_tenants())
    finally:
        out["watchdog_tripped"] = wd.tripped
        out["watchdog_peak_ram_gb"] = round(wd.peak, 2)
        wd.stop()
        bench_strata.kill_tree(proc)
        logf.close()
        out["log_tail"] = open(logpath, errors="ignore").read()[-2000:]
        out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(out, open(out_path, "w"), indent=2)
        print(f"score={out.get('score')} wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
