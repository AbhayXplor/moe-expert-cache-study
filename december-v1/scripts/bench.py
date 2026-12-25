#!/usr/bin/env python
"""
bench.py -- controlled benchmark harness for local LLM inference on this laptop.

- Launches a fresh llama-server per arm (interleaved order supplied by caller).
- Measures decode and prefill through llama-server timings + wall clock.
- Streams one request to measure true time-to-first-token (TTFT).
- Samples VRAM, RAM, GPU temperature and power during every request.
- RAM watchdog: kills the server above --ram-ceiling GiB.
- Records provenance (binary build, model path/size/hash prefix, flags, timestamps,
  output sha256) in every result file.

Usage:
  python bench.py --arms arms.json --sequence a,b,a,b --tag myrun
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.request

try:
    import psutil
except Exception:
    psutil = None

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SERVER = os.path.join(WORK, "runtime", "b13689", "llama-server.exe")
RUNS = os.path.join(WORK, "bench", "runs")
LOGS = os.path.join(WORK, "logs")
os.makedirs(RUNS, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)

RAM_CEILING_GB = 55.0
POLL_S = 0.5


class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def ram_gb():
    m = MEMSTAT(); m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return (m.ullTotalPhys - m.ullAvailPhys) / 1024**3, m.ullTotalPhys / 1024**3


def nvidia_smi(fields):
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        vals = [v.strip() for v in out.split(",")]
        return vals
    except Exception:
        return [None] * len(fields)


def gpu_stats():
    v = nvidia_smi(["memory.used", "memory.total", "temperature.gpu", "power.draw",
                    "utilization.gpu", "clocks.sm"])
    def f(x):
        try: return float(x)
        except Exception: return None
    return {"vram_used_mib": f(v[0]), "vram_total_mib": f(v[1]), "temp_c": f(v[2]),
            "power_w": f(v[3]), "gpu_util": f(v[4]), "sm_mhz": f(v[5])}


PROMPTS = {
    "prose": ("Explain why reading weights from system RAM is roughly 80 times more expensive "
              "per byte than reading them from GPU memory, and what that implies for choosing "
              "where a mixture-of-experts model's weights should live. Be concrete and thorough."),
    "code": ("Write a Python function that takes a list of (timestamp, latency_ms) samples and "
             "returns the p50, p95, p99 and a rolling 60-second average. Include type hints and "
             "a docstring. Then explain any correctness trap."),
    "reason": ("A train leaves station A at 09:00 travelling 80 km/h. Another leaves station B, "
               "200 km away, at 09:15 travelling toward A at 100 km/h. At what time do they meet, "
               "and how far from A? Show your reasoning carefully."),
    "repeat": ("Output a JSON array of 25 objects. Every object must have exactly the same six "
               "keys in the same order: id, name, category, status, latency_ms, retries. Use "
               "plausible placeholder values. No prose, just the JSON array."),
    "long3k": ("Context material:\n" + ("The system reads expert weights from system memory and "
                "the transfer cost dominates the design. " * 300) +
               "\n\nIn one sentence, state what dominates the cost."),
    "long8k": ("Context material:\n" + ("The system reads expert weights from system memory and "
                "the transfer cost dominates the design. " * 800) +
               "\n\nIn one sentence, state what dominates the cost."),
}


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev = threading.Event()
        self.samples = []

    def run(self):
        while not self.stop_ev.is_set():
            used, total = ram_gb()
            g = gpu_stats()
            g["ram_used_gb"] = round(used, 2)
            g["ram_total_gb"] = round(total, 2)
            if psutil is not None:
                try:
                    g["cpu_busy_pct"] = psutil.cpu_percent(interval=None)
                except Exception:
                    pass
            self.samples.append(g)
            self.stop_ev.wait(POLL_S)

    def stop(self):
        self.stop_ev.set()


class Watchdog(threading.Thread):
    def __init__(self, proc, ceiling):
        super().__init__(daemon=True)
        self.proc = proc; self.ceiling = ceiling; self.peak = 0.0; self.tripped = False
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            used, _ = ram_gb()
            self.peak = max(self.peak, used)
            if used > self.ceiling:
                self.tripped = True
                print(f"  !! RAM {used:.1f} GB > ceiling {self.ceiling:.0f} -- killing", flush=True)
                try: self.proc.kill()
                except Exception: pass
                return
            self._stop.wait(1.0)

    def stop(self):
        self._stop.set()


def wait_health(port, proc, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def chat(port, prompt, max_tokens, extra_body, timeout=3600):
    payload = {"messages": [{"role": "user", "content": prompt}],
               "temperature": 0.0, "seed": 0, "max_tokens": max_tokens,
               "cache_prompt": False, "stream": False}
    payload.update(extra_body or {})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    wall = time.perf_counter() - t0
    msg = (out.get("choices") or [{}])[0].get("message", {}) or {}
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "timings": out.get("timings", {}), "wall_s": wall}


def stream_ttft(port, prompt, max_tokens, extra_body, timeout=3600):
    payload = {"messages": [{"role": "user", "content": prompt}],
               "temperature": 0.0, "seed": 0, "max_tokens": max_tokens,
               "cache_prompt": False, "stream": True}
    payload.update(extra_body or {})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; n = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                if first is None:
                    first = time.perf_counter() - t0
                n += 1
    return {"ttft_s": first, "chunks": n, "wall_s": time.perf_counter() - t0}


def external_tenants():
    """Other processes that hold the GPU: Ollama llama-server runners."""
    if psutil is None:
        return []
    out = []
    for p in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        try:
            name = (p.info.get("name") or "").lower()
            exe = (p.info.get("exe") or "")
            cmd = " ".join(p.info.get("cmdline") or [])
            if name == "llama-server.exe" and ("ollama" in exe.lower() or "ollama" in cmd.lower()):
                out.append({"pid": p.info["pid"], "name": name})
        except Exception:
            continue
    return out


def sha(s):
    return hashlib.sha256(s.encode("utf-8", "ignore")).hexdigest()[:16]


def file_prov(path):
    try:
        st = os.stat(path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            h.update(f.read(8 * 1024 * 1024))
        return {"path": path, "size": st.st_size, "mtime": int(st.st_mtime),
                "head_sha256": h.hexdigest()[:32]}
    except Exception as e:
        return {"path": path, "error": str(e)}


def free_port(start=8100):
    for p in range(start, start + 200):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p)); return p
            except OSError:
                continue
    raise RuntimeError("no port")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--sequence", required=True, help="comma list of arm names, e.g. a,b,a,b")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--server", default=SERVER)
    ap.add_argument("--prompts", default="prose,code,reason,repeat,long3k")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--ram-ceiling", type=float, default=RAM_CEILING_GB)
    ap.add_argument("--ttft", action="store_true", help="measure streaming TTFT on long3k")
    args = ap.parse_args()

    with open(args.arms) as f:
        arms = json.load(f)
    seq = [x.strip() for x in args.sequence.split(",") if x.strip()]
    for n in seq:
        if n not in arms:
            sys.exit(f"unknown arm {n}; have {list(arms)}")
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]

    server_abs = os.path.abspath(args.server if os.path.isabs(args.server) else os.path.join(WORK, args.server))
    build = subprocess.run([server_abs, "--version"], capture_output=True, text=True).stdout.strip()
    used0, total0 = ram_gb()
    g0 = gpu_stats()
    results = {"tag": args.tag, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
               "host": platform.node(), "server": file_prov(args.server), "build": build,
               "ram_before_gb": round(used0, 2), "ram_total_gb": round(total0, 2),
               "gpu_before": g0, "prompts": prompts, "max_tokens": args.max_tokens,
               "sequence": seq, "arms": {}}

    def wait_idle(limit_mib=600, timeout=60):
        """Wait until VRAM is near idle so no other tenant (e.g. Ollama) contaminates an arm."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            g = gpu_stats()
            if g.get("vram_used_mib") is not None and g["vram_used_mib"] <= limit_mib:
                return True
            time.sleep(1)
        return False

    for name in seq:
        arm = arms[name]
        model = arm["model"]
        model_abs = model if os.path.isabs(model) else os.path.join(WORK, model)
        idle_ok = wait_idle() and not external_tenants()
        if not idle_ok:
            # poll again briefly in case an external runner is still shutting down
            t_end = time.time() + 30
            while time.time() < t_end and (not idle_ok):
                time.sleep(1)
                idle_ok = wait_idle(limit_mib=600, timeout=2) and not external_tenants()
        gpu_idle_before = gpu_stats()
        port = free_port()
        extra_args = [os.path.abspath(os.path.join(WORK, a)) if a.startswith("models/") else a
                      for a in arm.get("args", [])]
        srv = arm.get("server") or args.server
        srv_abs = os.path.abspath(srv if os.path.isabs(srv) else os.path.join(WORK, srv))
        cmd = [srv_abs, "--model", os.path.abspath(model_abs),
               "--host", "127.0.0.1", "--port", str(port), "--no-webui", "--offline", "--jinja"]
        if not arm.get("no_ngl"):
            cmd += ["-ngl", "999"]
        cmd += ["--metrics"] + extra_args
        if arm.get("ctx") and "-c" not in extra_args:
            cmd += ["-c", str(arm["ctx"])]
        logpath = os.path.join(LOGS, f"{args.tag}_{name}_{time.strftime('%H%M%S')}.log")
        print(f"\n=== arm={name} port={port} args={' '.join(extra_args)}", flush=True)
        logf = open(logpath, "w", encoding="utf-8", errors="ignore")
        tload = time.perf_counter()
        child_env = os.environ.copy()
        for ek, ev in (arm.get("env") or {}).items():
            child_env[str(ek)] = str(ev)
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=os.path.dirname(srv_abs), env=child_env)
        wd = Watchdog(proc, args.ram_ceiling); wd.start()
        entry = {"arm": name, "model": file_prov(model_abs), "cmd": cmd,
                 "extra_body": arm.get("extra_body", {}), "env": arm.get("env", {}), "log": logpath, "generations": [],
                 "gpu_idle_before": gpu_idle_before, "vram_idle_ok": idle_ok}
        if not wait_health(port, proc, args.load_timeout):
            entry["load_ok"] = False
            entry["load_error"] = "server failed or health timeout"
            entry["watchdog_tripped"] = wd.tripped
            try: proc.kill()
            except Exception: pass
            wd.stop(); logf.close()
            with open(logpath, errors="ignore") as f:
                entry["log_tail"] = f.read()[-3000:]
            results["arms"].setdefault(name, []).append(entry)
            print("  LOAD FAILED", flush=True)
            with open(os.path.join(RUNS, f"{args.tag}.json"), "w") as f:
                json.dump(results, f, indent=2)
            continue
        entry["load_s"] = round(time.perf_counter() - tload, 2)
        entry["gpu_after_load"] = gpu_stats()
        # warmup (not recorded)
        try:
            chat(port, "Say hello in one word.", 8, arm.get("extra_body", {}), timeout=600)
        except Exception as e:
            entry["warmup_error"] = str(e)
        wt = arm.get("warmup_tokens", 0)
        if wt:
            try:
                wout = chat(port, PROMPTS["prose"], wt, arm.get("extra_body", {}), timeout=1200)
                entry["warmup_tokens"] = wt
                entry["warmup_decode_tps"] = round(wout["timings"].get("predicted_per_second", 0), 2)
                print(f"  [{name}] warmup {wt} tok decode={entry['warmup_decode_tps']} tok/s", flush=True)
            except Exception as e:
                entry["warmup_tokens_error"] = str(e)
        reps = arm.get("reps", 1)
        for rep in range(reps):
            for pn in prompts:
                if pn not in PROMPTS:
                    continue
                if external_tenants():
                    entry["contaminated"] = True
                    print("  !! external Ollama runner detected -- aborting arm", flush=True)
                    break
                prompt = PROMPTS[pn]
                max_tok = arm.get("max_tokens", args.max_tokens)
                sampler = Sampler(); sampler.start()
                try:
                    t0 = time.perf_counter()
                    out = chat(port, prompt, max_tok, arm.get("extra_body", {}))
                    wall = time.perf_counter() - t0
                except Exception as e:
                    out = {"error": str(e), "content": "", "reasoning": "", "timings": {}, "wall_s": 0}
                    wall = 0
                sampler.stop(); sampler.join(timeout=2)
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
                       "out_hash": sha(out.get("content", "") + "|" + out.get("reasoning", "")),
                       "peak_vram_mib": mx("vram_used_mib"),
                       "peak_ram_gb": mx("ram_used_gb"),
                       "max_temp_c": mx("temp_c"), "avg_power_w": avg("power_w"),
                       "max_power_w": mx("power_w"),
                       "gpu_util_avg": avg("gpu_util"), "sm_mhz_avg": avg("sm_mhz"),
                       "cpu_busy_avg": avg("cpu_busy_pct"), "cpu_busy_max": mx("cpu_busy_pct")}
                if "error" in out:
                    rec["error"] = out["error"]
                if external_tenants():
                    rec["contaminated"] = True
                    entry["contaminated"] = True
                entry["generations"].append(rec)
                pps = rec["timings"].get("predicted_per_second")
                pps_ps = rec["timings"].get("prompt_per_second")
                print(f"  [{name}] {pn} rep{rep} decode={pps and round(pps,2)} tok/s "
                      f"prefill={pps_ps and round(pps_ps,1)} tok/s prompt_n={rec['timings'].get('prompt_n')} "
                      f"pred_n={rec['timings'].get('predicted_n')} chars={rec['content_chars']} "
                      f"vram={rec['peak_vram_mib']} temp={rec['max_temp_c']}", flush=True)
        if args.ttft:
            try:
                tt = stream_ttft(port, PROMPTS["long3k"], 16, arm.get("extra_body", {}))
                entry["ttft_long3k"] = tt
                print(f"  [{name}] TTFT long3k={tt['ttft_s'] and round(tt['ttft_s'],3)}s", flush=True)
            except Exception as e:
                entry["ttft_error"] = str(e)
        entry["watchdog_tripped"] = wd.tripped
        entry["watchdog_peak_ram_gb"] = round(wd.peak, 2)
        wd.stop()
        try:
            proc.terminate(); proc.wait(timeout=10)
        except Exception:
            try: proc.kill()
            except Exception: pass
        # let VRAM drain: wait until memory is idle (max 60 s)
        wait_idle(limit_mib=500, timeout=60)
        logf.close()
        results["arms"].setdefault(name, []).append(entry)
        with open(os.path.join(RUNS, f"{args.tag}.json"), "w") as f:
            json.dump(results, f, indent=2)

    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(RUNS, f"{args.tag}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {os.path.join(RUNS, args.tag + '.json')}", flush=True)


if __name__ == "__main__":
    main()
