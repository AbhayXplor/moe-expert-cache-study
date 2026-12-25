#!/usr/bin/env python
"""
quality.py -- small deterministic capability suite for comparing local models.

Tests: arithmetic, logic, 2 coding tasks (executed), JSON adherence, exact
instruction following, long-context needle retrieval, tool calling, knowledge.
Outputs per-test pass/fail and full responses to bench/quality_<tag>.json.

Usage: python quality.py --models arms_quality.json --tag quality1
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench
from run_clean import wait_window

WORK = os.path.dirname(HERE)


def ask(port, messages, extra, max_tokens=600, tools=None, timeout=900):
    payload = {"messages": messages, "temperature": 0.0, "seed": 0,
               "max_tokens": max_tokens, "cache_prompt": False, "stream": False}
    if tools:
        payload["tools"] = tools
    payload.update(extra or {})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    msg = (out.get("choices") or [{}])[0].get("message", {}) or {}
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "tool_calls": msg.get("tool_calls"), "wall_s": time.perf_counter() - t0,
            "timings": out.get("timings", {})}


def run_py(code, tests):
    """Extract python code and run tests against it. Return (ok, detail)."""
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip(), flags=re.M)
    m = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.S)
    if m:
        code = m.group(1)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code + "\n\n" + tests)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=20)
        ok = p.returncode == 0 and "ALL_OK" in p.stdout
        return ok, (p.stdout + p.stderr)[-600:]
    except Exception as e:
        return False, str(e)
    finally:
        try: os.unlink(path)
        except Exception: pass


TESTS = [
    ("math_train", {"prompt": "A train leaves station A at 09:00 travelling at 80 km/h toward station B. "
                   "Another train leaves station B, 200 km away, at 09:15 travelling toward A at 100 km/h. "
                   "At what time do they meet, and how far from A? Answer in one short sentence with the time and distance.",
                   "max_tokens": 300,
                   "check": lambda r: ("10:15" in r["content"] or "10.15" in r["content"]) and "100" in r["content"]}),
    ("logic_boxes", {"prompt": "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. All three labels are wrong. "
                    "You draw one fruit from the box labeled 'Mixed' and it is an apple. "
                    "What is in each box? Answer with three lines: Apples box: ..., Oranges box: ..., Mixed box: ....",
                    "max_tokens": 300,
                    "check": lambda r: (re.search(r"apples box\s*:\s*oranges", r["content"], re.I) is not None and
                                        re.search(r"mixed box\s*:\s*apples", r["content"], re.I) is not None)}),
    ("code_topk", {"prompt": "Write Python code only. Define `def top_k_frequent(words: list[str], k: int) -> list[str]:` "
                   "which returns the k most frequent words, sorted by frequency descending and then alphabetically ascending for ties. "
                   "Include no explanation, just the code.",
                   "max_tokens": 500,
                   "tests_code": True,
                   "check": lambda r: run_py(r["content"], (
                       "assert top_k_frequent(['a','b','a','c','b'],2)==['a','b'], top_k_frequent(['a','b','a','c','b'],2)\n"
                       "assert top_k_frequent(['x','y'],2)==['x','y']\n"
                       "assert top_k_frequent(['d','c','d','c','e','e'],2)==['c','d']\n"
                       "print('ALL_OK')"))[0]}),
    ("code_intervals", {"prompt": "Write Python code only. Define `def merge_intervals(intervals: list[tuple[int,int]]) -> list[tuple[int,int]]:` "
                        "that merges all overlapping intervals (touching intervals such as [1,3] and [3,5] merge) and returns them sorted by start. "
                        "Include no explanation, just the code.",
                        "max_tokens": 500,
                        "tests_code": True,
                        "check": lambda r: run_py(r["content"], (
                            "assert merge_intervals([(1,3),(2,6),(8,10),(15,18)])==[(1,6),(8,10),(15,18)]\n"
                            "assert merge_intervals([(1,4),(4,5)])==[(1,5)]\n"
                            "assert merge_intervals([])==[]\n"
                            "print('ALL_OK')"))[0]}),
    ("json_format", {"prompt": "Return ONLY a valid JSON array of 8 objects. Each object must have exactly the keys "
                     "id (integer 1..8), name (string), status (one of ok, warn, fail), and score (number 0..100). "
                     "No markdown fences, no prose, just the JSON array.",
                     "max_tokens": 500,
                     "check": lambda r: _json_ok(r["content"])}),
    ("instruction_exact", {"prompt": "Reply with exactly these three lines and nothing else:\nALPHA\nBETA\nGAMMA",
                           "max_tokens": 100,
                           "check": lambda r: r["content"].strip() == "ALPHA\nBETA\nGAMMA"}),
    ("needle", {"prompt": "Read the document and answer the question at the end.\n\n" +
                ("The archive records describe routine equipment checks and weather observations. " * 80) +
                "\nIMPORTANT: The secret access code is BLUE-FALCON-47. Remember it.\n" +
                ("More routine notes about maintenance schedules and inventory counts follow. " * 80) +
                "\nQuestion: What is the secret access code? Answer with only the code.",
                "max_tokens": 60,
                "check": lambda r: "BLUE-FALCON-47" in r["content"]}),
    ("bat_ball", {"prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
                  "How much does the ball cost in cents? Answer with just the number.",
                  "max_tokens": 200,
                  "check": lambda r: bool(re.search(r"\b0?\.?05\b|\b5\b", r["content"].strip())) and "10" not in r["content"].strip()}),
    ("tcp_ip", {"prompt": "Name the four layers of the TCP/IP model and give one protocol at each layer. Be brief.",
                "max_tokens": 300,
                "check": lambda r: all(w in r["content"].lower() for w in ["application", "transport", "internet", "network"]) and
                ("tcp" in r["content"].lower() or "http" in r["content"].lower())}),
    ("tool_call", {"prompt": "What is the weather in Paris right now? Use the get_weather tool.",
                   "max_tokens": 300,
                   "tools": [{"type": "function", "function": {
                       "name": "get_weather",
                       "description": "Get the current weather for a city",
                       "parameters": {"type": "object", "properties": {
                           "city": {"type": "string", "description": "City name"}},
                           "required": ["city"]}}}],
                   "check": lambda r: _tool_ok(r)}),
]


def _json_ok(text):
    try:
        t = text.strip()
        if t.startswith("```"):
            t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
        arr = json.loads(t)
        if not isinstance(arr, list) or len(arr) != 8:
            return False
        for i, o in enumerate(arr):
            if not isinstance(o, dict) or set(o.keys()) != {"id", "name", "status", "score"}:
                return False
            if o["id"] != i + 1 or o["status"] not in ("ok", "warn", "fail") or not (0 <= float(o["score"]) <= 100):
                return False
        return True
    except Exception:
        return False


def _tool_ok(r):
    tc = r.get("tool_calls")
    if not tc:
        return False
    try:
        fn = tc[0]["function"]
        args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        return fn["name"] == "get_weather" and str(args.get("city", "")).lower().startswith("paris")
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--server", default=bench.SERVER)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--only", default="", help="comma list of model names to run")
    ap.add_argument("--warmup", type=int, default=0, help="send this many warmup tokens to fill the MoE cache")
    args = ap.parse_args()
    with open(args.models) as f:
        models = json.load(f)
    if args.only:
        keep = [m.strip() for m in args.only.split(",") if m.strip()]
        models = {k: v for k, v in models.items() if k in keep}
    out = {"tag": args.tag, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "server": bench.file_prov(args.server),
           "build": subprocess.run([args.server, "--version"], capture_output=True, text=True).stdout.strip(),
           "models": {}}
    for name, spec in models.items():
        model_path = spec["model"] if os.path.isabs(spec["model"]) else os.path.join(WORK, spec["model"])
        port = bench.free_port(8300)
        server = os.path.abspath(spec.get("server") or args.server)
        cmd = [server, "--model", os.path.abspath(model_path), "--host", "127.0.0.1",
               "--port", str(port), "--no-webui", "--offline", "--jinja", "-ngl", "999",
               "--metrics"] + [os.path.abspath(os.path.join(WORK, a)) if a.startswith("models/") else a
                               for a in spec.get("args", [])]
        logpath = os.path.join(bench.LOGS, f"{args.tag}_{name}.log")
        print(f"\n=== quality model={name}: waiting for clean GPU window", flush=True)
        wait_window(900)
        print(f"=== quality model={name}", flush=True)
        logf = open(logpath, "w", encoding="utf-8", errors="ignore")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=os.path.dirname(server))
        wd = bench.Watchdog(proc, 52.0); wd.start()
        entry = {"cmd": cmd, "log": logpath, "results": [], "tests": {}}
        if not bench.wait_health(port, proc, args.load_timeout):
            entry["load_ok"] = False
            print("  LOAD FAILED", flush=True)
            with open(logpath, errors="ignore") as f: entry["log_tail"] = f.read()[-2000:]
            try: proc.kill()
            except Exception: pass
            wd.stop(); logf.close()
            out["models"][name] = entry
            json.dump(out, open(os.path.join(bench.RUNS, f"{args.tag}.json"), "w"), indent=2)
            continue
        entry["load_ok"] = True
        extra = spec.get("extra_body", {})
        # warmup
        try:
            if args.warmup > 0:
                filler = ("The archive records describe routine equipment checks and weather observations. " * 80)
                ask(port, [{"role": "user", "content": filler[:args.warmup * 4] + "\nReply with OK."}], extra, 8)
            else:
                ask(port, [{"role": "user", "content": "Say hi."}], extra, 8)
        except Exception: pass
        passed = 0
        for tname, t in TESTS:
            try:
                r = ask(port, [{"role": "user", "content": t["prompt"]}], extra,
                        max(t.get("max_tokens", 400), spec.get("min_max_tokens", 0)), tools=t.get("tools"))
                try:
                    ok = bool(t["check"](r))
                except Exception as e:
                    ok = False; r["check_error"] = str(e)
            except Exception as e:
                detail = str(e)
                try:
                    detail += " | " + e.read().decode(errors="ignore")[:300]
                except Exception:
                    pass
                r = {"error": detail, "content": ""}; ok = False
            passed += int(ok)
            entry["tests"][tname] = {"pass": ok, "content": r.get("content", ""),
                                     "error": r.get("error"),
                                     "reasoning_chars": len(r.get("reasoning", "")),
                                     "tool_calls": r.get("tool_calls"),
                                     "wall_s": r.get("wall_s"),
                                     "timings": r.get("timings")}
            print(f"  {tname}: {'PASS' if ok else 'FAIL'} ({len(r.get('content',''))} chars)", flush=True)
        entry["score"] = f"{passed}/{len(TESTS)}"
        entry["passed"] = passed
        entry["watchdog_tripped"] = wd.tripped
        wd.stop()
        try:
            proc.terminate(); proc.wait(timeout=10)
        except Exception:
            try: proc.kill()
            except Exception: pass
        logf.close()
        for _ in range(30):
            g = bench.gpu_stats()
            if g.get("vram_used_mib") is not None and g["vram_used_mib"] <= 400:
                break
            time.sleep(1)
        out["models"][name] = entry
        json.dump(out, open(os.path.join(bench.RUNS, f"{args.tag}.json"), "w"), indent=2)
    print(f"\nwrote bench/runs/{args.tag}.json")


if __name__ == "__main__":
    main()
