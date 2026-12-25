"""Gate 0 checker: check.py MODEL [--seed N]. Run from the repo root.

Exit 0 only when attention and matrix both print PASS. Exit 3 when the machine is busy.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = "bench/baseline/llama-b13707/llama-bench"
RUNS = 5
ERR_LIMIT = 1e-3
LIMITS = {"attn": (7.0, 12.0), "mm": (24.0, 27.0)}
FILES = ["attn_q.bin", "attn_k.bin", "attn_v.bin", "attn_ref.bin", "mm_x_3072.bin", "mm_x_8192.bin", "mm_ref.bin"]


def fixtures(model, seed):
    d = os.path.join(HERE, "data", f"seed_{seed}")
    done = os.path.join(d, "done")
    if not os.path.exists(done):
        print(f"building fixtures in {d}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "make_fixtures.py"), d, model, "--seed", str(seed)], check=True)
        missing = [f for f in FILES if not os.path.exists(os.path.join(d, f))]
        if missing:
            sys.exit(f"fixture build left out {missing}")
        open(done, "w").close()
    return d


def machine_busy(model):
    r = subprocess.run([BENCH, "-m", model, "-p", "512", "-n", "64", "-r", "3", "-ngl", "99", "-fa", "on", "-o", "jsonl"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"llama-bench failed ({r.returncode}):\n{r.stderr}")
    pp = tg = 0.0
    for line in r.stdout.splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
            pp = row["avg_ts"]
        elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
            tg = row["avg_ts"]
    print(f"llama-bench prefill {pp:.1f} tok/s decode {tg:.1f} tok/s")
    return pp < 495 or tg < 46


def run(cmd):
    """Runs the harness RUNS times. Returns (lowest median, last output text) or (None, error text)."""
    medians = []
    for i in range(RUNS):
        if i:
            time.sleep(2)
        r = subprocess.run(cmd, capture_output=True, text=True)
        text = (r.stdout + r.stderr).strip()
        m = re.search(r"median_ms ([0-9.]+) best_ms ([0-9.]+)", text)
        if r.returncode != 0 or not m:
            return None, f"{' '.join(cmd)} exited {r.returncode}: {text}"
        print(f"  run {i + 1}: {m.group(0)}", flush=True)
        medians.append(float(m.group(1)))
    return min(medians), text


def max_err(out_path, ref_path):
    out = np.fromfile(out_path, "<f4")
    ref = np.fromfile(ref_path, "<f4")
    if out.shape != ref.shape:
        return float("inf"), f"size {out.size} floats, expected {ref.size}"
    if not np.isfinite(out).all():
        return float("inf"), f"{int((~np.isfinite(out)).sum())} non-finite values"
    return float(np.abs(out - ref).max()), ""


def verdict(name, score, err):
    ok_err = np.isfinite(err) and err <= ERR_LIMIT
    good, tune = LIMITS[name]
    if score is None or not ok_err or score > tune:
        return "STOP"
    return "PASS" if score <= good else "TUNE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    d = fixtures(a.model, a.seed)
    if machine_busy(a.model):
        print("MACHINE BUSY")
        sys.exit(3)
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    tests = {
        "attn": (["./gate0_run", "attn", d, os.path.join(out_dir, "attn.bin")], "attn_ref.bin"),
        "mm": (["./gate0_run", "mm", a.model, d, os.path.join(out_dir, "mm.bin")], "mm_ref.bin"),
    }
    results = {}
    for name, (cmd, ref) in tests.items():
        print(f"{name}:", flush=True)
        out = cmd[-1]
        if os.path.exists(out):
            os.remove(out)
        score, text = run(cmd)
        if score is None:
            print(f"  error: {text}")
            err = float("inf")
        else:
            err, why = max_err(out, os.path.join(d, ref))
            if why:
                print(f"  output: {why}")
        results[name] = verdict(name, score, err)
        shown = "none" if score is None else f"{score:.3f}"
        print(f"{name} max_abs_err {err:.3g} score_ms {shown} {results[name]}", flush=True)
    sys.exit(0 if all(v == "PASS" for v in results.values()) else 1)


if __name__ == "__main__":
    main()
