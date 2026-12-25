#!/usr/bin/env python
"""Print markdown tables from merged benchmark JSON files in bench/runs."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
RUNS = os.path.join(WORK, "bench", "runs")


def summarize(path):
    d = json.load(open(path))
    rows = []
    for arm, entries in d.get("arms", {}).items():
        for e in entries:
            gs = {g["prompt"]: g for g in e.get("generations", [])}
            def gv(p, key, default=0.0):
                g = gs.get(p, {})
                t = g.get("timings", {})
                return t.get(key, g.get(key, default))
            acc = []
            for g in gs.values():
                dn = g.get("timings", {}).get("draft_n", 0) or 0
                da = g.get("timings", {}).get("draft_n_accepted", 0) or 0
                if dn:
                    acc.append(f"{da}/{dn}")
            vram = max([g.get("peak_vram_mib") or 0 for g in gs.values()] + [0])
            rows.append({
                "arm": arm,
                "prose": round(gv("prose", "predicted_per_second"), 1),
                "long3k": round(gv("long3k", "predicted_per_second"), 1),
                "long8k": round(gv("long8k", "predicted_per_second"), 1) if "long8k" in gs else "",
                "prefill3k": round(gv("long3k", "prompt_per_second"), 0),
                "vram": round(vram),
                "accept": ",".join(acc),
                "cpu": round(max([g.get("cpu_busy_avg", 0) or 0 for g in gs.values()] + [0])),
            })
    return rows


def main():
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(RUNS, "*_merged.json")))
    for path in files:
        name = os.path.basename(path)
        print(f"\n### {name}")
        print("| arm | prose tok/s | long3k tok/s | long8k tok/s | prefill long3k | peak VRAM MiB | draft accept | CPU busy% |")
        print("|---|---|---|---|---|---|---|---|")
        for r in summarize(path):
            print(f"| {r['arm']} | {r['prose']} | {r['long3k']} | {r['long8k']} | {r['prefill3k']} | {r['vram']} | {r['accept']} | {r['cpu']} |")


if __name__ == "__main__":
    main()
