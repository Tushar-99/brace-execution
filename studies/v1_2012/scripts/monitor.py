"""Resource and progress monitor: CPU, RAM, GPU utilisation / memory, job registry progress.
Usage: python scripts/monitor.py [--every 30] [--log logs/monitor.csv] [--once]"""
import argparse
import csv
import glob
import json
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]


def gpu_stats():
    try:
        import pynvml
        pynvml.nvmlInit()
        out = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            u = pynvml.nvmlDeviceGetUtilizationRates(h)
            m = pynvml.nvmlDeviceGetMemoryInfo(h)
            out.append({"gpu": i, "util": u.gpu, "mem_used_mb": m.used // 2 ** 20, "mem_total_mb": m.total // 2 ** 20})
        return out
    except Exception:
        return []


def progress():
    st = {}
    for exp in ("train", "calls", "failed"):
        files = glob.glob(str(ROOT / "results" / "runs" / exp / "*.json"))
        done = sum(1 for f in files if json.load(open(f)).get("status") == "done")
        st[exp] = {"records": len(files), "done": done}
    st["claims"] = len(glob.glob(str(ROOT / "logs" / "claims" / "*.claim")))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=30)
    ap.add_argument("--log", default=str(ROOT / "logs" / "monitor.csv"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    new = not Path(a.log).exists()
    with open(a.log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "cpu_pct", "ram_used_gb", "gpu0_util", "gpu0_mem_mb", "gpu1_util", "gpu1_mem_mb",
                        "train_done", "calls_done", "failed"])
        while True:
            g = gpu_stats() + [{}, {}]
            p = progress()
            row = [time.strftime("%H:%M:%S"), psutil.cpu_percent(interval=1), round(psutil.virtual_memory().used / 2 ** 30, 1),
                   g[0].get("util"), g[0].get("mem_used_mb"), g[1].get("util"), g[1].get("mem_used_mb"),
                   p["train"]["done"], p["calls"]["done"], p["failed"]["records"]]
            w.writerow(row)
            f.flush()
            print(dict(zip(["time", "cpu", "ram_gb", "g0", "g0mem", "g1", "g1mem", "train", "calls", "failed"], row)), flush=True)
            if a.once:
                break
            time.sleep(a.every)


if __name__ == "__main__":
    main()
