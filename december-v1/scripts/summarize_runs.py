#!/usr/bin/env python
"""Summarize bench/runs/*.json results into a compact table. Usage: python scripts/summarize_runs.py [tag-substring ...]"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "bench", "runs")


def summarize(path):
    try:
        d = json.load(open(path))
    except Exception as e:
        print("ERR", path, e); return
    tag = d.get("tag", os.path.basename(path))
    print(f"\n## {tag}  ({d.get('started','?')}) build={ (d.get('build') or '').splitlines()[0] if isinstance(d.get('build'), str) else ''}")
    for arm, entries in d.get("arms", {}).items():
        for e in entries:
            if not e.get("load_ok", True):
                print(f"  {arm}: LOAD FAIL {str(e.get('log_tail',''))[-120:]}"); continue
            parts = []
            for g in e.get("generations", []):
                t = g.get("timings") or {}
                dec = t.get("predicted_per_second")
                pre = t.get("prompt_per_second")
                dn, da = t.get("draft_n"), t.get("draft_n_accepted")
                extra = f" draft {da}/{dn}" if dn else ""
                err = " ERR" if g.get("error") else (" CONTAM" if g.get("contaminated") else "")
                parts.append(f"{g['prompt']}: dec={dec and round(dec,1)} pre={pre and round(pre,0)} vram={g.get('peak_vram_mib')} temp={g.get('max_temp_c')}{extra}{err}")
            if e.get("warmup_decode_tps"): parts.insert(0, f"warmup={e['warmup_decode_tps']}")
            if e.get("contaminated"): parts.append("[ARM CONTAMINATED]")
            print(f"  {arm}:"); [print("    " + p) for p in parts]


if __name__ == "__main__":
    subs = sys.argv[1:]
    for p in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        if subs and not any(s in os.path.basename(p) for s in subs):
            continue
        summarize(p)
