#!/usr/bin/env python
"""Summarise raw bench JSONs in a compact form for checking report numbers.

Usage:
  python scripts/audit_numbers.py                 # all *_merged.json + p3 / phase2 strata runs
  python scripts/audit_numbers.py <json> ...
"""
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
RUNS = os.path.join(WORK, "bench", "runs")


def summarize(path):
    d = json.load(open(path, encoding="utf-8"))
    out = []
    for arm, entries in d.get("arms", {}).items():
        if not isinstance(entries, list):
            continue
        for idx, e in enumerate(entries):
            if not isinstance(e, dict):
                continue
            gens = e.get("generations", []) or []
            row = {"arm": f"{arm}[{idx}]", "prompts": {}}
            for g in gens:
                if not isinstance(g, dict):
                    continue
                t = g.get("timings", {}) or {}
                p = g.get("prompt", "?")
                row["prompts"].setdefault(p, []).append({
                    "dec": t.get("predicted_per_second"),
                    "pre": t.get("prompt_per_second"),
                    "vram": g.get("peak_vram_mib"),
                    "draft": f"{t.get('draft_n_accepted', '')}/{t.get('draft_n', '')}" if t.get("draft_n") else "",
                })
            tt = e.get("ttft_long3k")
            row["ttft"] = tt.get("ttft_s") if isinstance(tt, dict) else tt
            wm = e.get("warmup_decode_tps")
            row["warm"] = wm if isinstance(wm, (int, float)) or wm is None else (wm.get("tok_per_s") if isinstance(wm, dict) else None)
            row["ram"] = e.get("watchdog_peak_ram_gb")
            row["load_s"] = e.get("load_s")
            out.append(row)
    return out


def fmt(v, nd=1):
    return "" if not isinstance(v, (int, float)) else f"{v:.{nd}f}"


def main():
    files = sys.argv[1:]
    if not files:
        files = sorted(glob.glob(os.path.join(RUNS, "*_merged.json")))
        files += [os.path.join(RUNS, n) for n in ("p3_engine_ab.json", "p3_strata_flags.json",
                  "p3_strata_flags2.json", "phase2_strata_final.json", "phase2_strata_paired.json",
                  "phase2_strata_paired2.json", "phase2_strata_base_df2.json",
                  "phase2_strata_specsweep.json", "phase2_strata_tune.json", "qwen4_long.json")]
    for path in files:
        if not os.path.isfile(path):
            continue
        print("\n###", os.path.basename(path))
        print("| arm | prose | code | long3k | long8k | prefill3k | prefill8k | ttft3k | VRAM | draft(prose) | warmup |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for r in summarize(path):
            def mean(p, k):
                xs = [x[k] for x in r["prompts"].get(p, []) if x.get(k) is not None]
                return fmt(statistics.mean(xs), 1) if xs else ""
            def mx(p, k):
                xs = [x[k] for x in r["prompts"].get(p, []) if x.get(k) is not None]
                return f"{max(xs):.0f}" if xs else ""
            dr = ",".join(x["draft"] for x in r["prompts"].get("prose", []) if x["draft"])
            print(f"| {r['arm']} | {mean('prose','dec')} | {mean('code','dec')} | {mean('long3k','dec')} | {mean('long8k','dec')} | {mean('long3k','pre')} | {mean('long8k','pre')} | {fmt(r['ttft'],2)} | {mx('long3k','vram') or mx('prose','vram')} | {dr} | {fmt(r['warm'])} |")


if __name__ == "__main__":
    main()
