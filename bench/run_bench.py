"""Benchmark blood_cpp against llama.cpp b13707 (default and LLAMA_KV_ROWS_DISABLE=1).

Usage: bash tests/py.sh bench/run_bench.py [--quick] [--rounds 5] [--rest 10] [--model M] [--out F]

--quick runs one small round and checks only that every engine runs and gives valid numbers.
Raw JSON goes to bench/results/. A Markdown summary goes to stdout.
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

BASE = "bench/baseline/llama-b13707"
BLOOD = "./blood_cpp"
SHARED = "tests/prompts/shared_3072.txt"
ENGINES = ["blood_cpp", "llama_default", "llama_no_kv_rows"]
SUFFIXES_1TOK = [" A", " B", " C", " D", " E", " F", " G", " H",
                 " I", " J", " K", " L", " M", " N", " O", " P"]


def run(cmd, env_extra=None, timed=False):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    if timed:
        cmd = ["/usr/bin/time", "-l"] + cmd
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        sys.exit(f"FAIL: {' '.join(cmd)} exited {r.returncode}\n{r.stderr[-3000:]}")
    rss = None
    if timed:
        m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
        rss = int(m.group(1)) if m else None
    return r.stdout, wall, rss


def jsonl(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


def last_json(text):
    rows = jsonl(text)
    if not rows:
        sys.exit(f"FAIL: no JSON in output:\n{text[-2000:]}")
    return rows[-1]


def env_for(engine):
    return {"LLAMA_KV_ROWS_DISABLE": "1"} if engine == "llama_no_kv_rows" else None


def tok_count(model, path):
    out, _, _ = run([BLOOD, "tokenize", model, path])
    return len(json.loads(out))


def make_prompt(model, n_tokens, tmp):
    """Write a text file that blood_cpp tokenizes to exactly n_tokens (BOS included)."""
    base = open(SHARED, encoding="utf-8").read()
    text = base
    while True:
        p = os.path.join(tmp, "probe.txt")
        open(p, "w", encoding="utf-8").write(text)
        if tok_count(model, p) > n_tokens + 8:
            break
        text += "\n\n" + base
    path = os.path.join(tmp, f"prefix_{n_tokens}.txt")

    def count(nchars):
        open(path, "w", encoding="utf-8").write(text[:nchars])
        return tok_count(model, path)

    lo, hi = 1, len(text)
    while lo < hi:  # smallest char length with count >= n_tokens
        mid = (lo + hi) // 2
        if count(mid) >= n_tokens:
            hi = mid
        else:
            lo = mid + 1
    for nchars in range(lo, min(lo + 64, len(text) + 1)):
        if count(nchars) == n_tokens:
            return path
    sys.exit(f"FAIL: could not build an exact {n_tokens}-token prompt")


def agents_once(engine, model, prompts, P, ntg, tmp, npl=8, timed=False):
    if engine == "blood_cpp":
        sfx = os.path.join(tmp, f"suffixes_1tok_{npl}.json")
        json.dump(SUFFIXES_1TOK[:npl], open(sfx, "w"))
        out, _, rss = run([BLOOD, "agents", model, "--prefix", prompts[P], "--suffixes", sfx,
                           "-n", str(ntg), "--ignore-eos", "--json"], timed=timed)
        j = last_json(out)
        if j.get("prefix_len") != P or j.get("suffix_lens") != [1] * npl:
            sys.exit(f"FAIL: blood_cpp agents shape mismatch: prefix_len={j.get('prefix_len')} suffix_lens={j.get('suffix_lens')}")
        if any(len(t) != ntg for t in j["tokens"]):
            sys.exit("FAIL: blood_cpp agents did not decode -n tokens for every agent")
        res = {"step_ms": j["step_ms"], "step_gpu_ms": j["step_gpu_ms"], "steps": j["steps"],
               "agg_tok_s": (npl * 1000.0) / j["step_ms"], "prefill_tok_s": P * 1000.0 / j["prefill_ms"]}
    else:
        out, _, rss = run([f"{BASE}/llama-batched-bench", "-m", model, "-ngl", "99", "-fa", "on", "-c", "8192",
                           "-b", "2048", "-ub", "512", "-kvu", "-pps", "-npp", str(P), "-ntg", str(ntg),
                           "-npl", str(npl), "--output-format", "jsonl"], env_extra=env_for(engine), timed=timed)
        j = last_json(out)
        res = {"step_ms": 1000.0 * j["t_tg"] / j["tg"], "agg_tok_s": j["speed_tg"], "prefill_tok_s": j["speed_pp"]}
    if timed:
        res["peak_rss_bytes"] = rss
    return res


def single_once(engine, model, prompts, plens, ntg):
    """1-user decode tok/s and prefill tok/s at each prompt length."""
    res = {}
    if engine == "blood_cpp":
        decs = []
        for P in plens:
            out, _, _ = run([BLOOD, "generate", model, "--file", prompts[P], "-n", str(ntg), "--ignore-eos", "--json"])
            j = last_json(out)
            if len(j["tokens"]) != ntg or len(j["prompt_ids"]) != P:
                sys.exit("FAIL: blood_cpp generate gave the wrong token counts")
            res[f"prefill_{P}_tok_s"] = (P - 1) * 1000.0 / j["prefill_ms"]
            # generate prefills P-1 tokens and runs all ntg decode steps inside decode_ms.
            decs.append(ntg * 1000.0 / j["decode_ms"])
        res["decode_tok_s"] = decs[0]
    else:
        out, _, _ = run([f"{BASE}/llama-bench", "-m", model, "-p", ",".join(map(str, plens)), "-n", str(ntg),
                         "-r", "3", "-ngl", "99", "-fa", "on", "-o", "jsonl"], env_extra=env_for(engine))
        for row in jsonl(out):
            if row["n_gen"] == 0 and row["n_prompt"] > 0:
                res[f"prefill_{row['n_prompt']}_tok_s"] = row["avg_ts"]
            elif row["n_prompt"] == 0 and row["n_gen"] > 0:
                res["decode_tok_s"] = row["avg_ts"]
    return res


def ttft_once(engine, model, short):
    if engine == "blood_cpp":
        cmd = [BLOOD, "generate", model, "--file", short, "-n", "1", "--ignore-eos", "--json"]
    else:
        tool = "llama-completion" if os.path.exists(f"{BASE}/llama-completion") else "llama-cli"
        cmd = [f"{BASE}/{tool}", "-m", model, "-f", short, "-n", "1", "-ngl", "99", "-fa", "on", "-no-cnv"]
    run(cmd, env_extra=env_for(engine))  # warm the file cache
    _, wall, _ = run(cmd, env_extra=env_for(engine))
    return {"ttft_warm_ms": wall * 1000.0}


def health(model):
    out, _, _ = run([f"{BASE}/llama-bench", "-m", model, "-p", "512", "-n", "64", "-r", "3", "-ngl", "99",
                     "-fa", "on", "-o", "jsonl"])
    pp = tg = None
    for row in jsonl(out):
        if row["n_prompt"] > 0 and row["n_gen"] == 0:
            pp = row["avg_ts"]
        elif row["n_gen"] > 0 and row["n_prompt"] == 0:
            tg = row["avg_ts"]
    return {"prefill_tok_s": pp, "decode_tok_s": tg}


def binary_sizes():
    # Count only the @rpath dylibs actually linked by llama-batched-bench (via otool -L).
    out, _, _ = run(["otool", "-L", f"{BASE}/llama-batched-bench"])
    dylibs = []
    seen = set()
    for line in out.splitlines():
        m = re.search(r"@rpath/(\S+\.dylib)", line)
        if not m:
            continue
        real = os.path.realpath(os.path.join(BASE, m.group(1)))
        name = os.path.basename(real)
        if name not in seen and os.path.exists(real):
            seen.add(name)
            dylibs.append(name)
    dylibs.sort()
    llama = os.path.getsize(f"{BASE}/llama-batched-bench") + sum(os.path.getsize(f"{BASE}/{f}") for f in dylibs)
    return {"blood_cpp_bytes": os.path.getsize(BLOOD), "llama_batched_bench_plus_dylibs_bytes": llama,
            "llama_dylibs_counted": dylibs}


def machine():
    def sh(c):
        try:
            return subprocess.run(c, capture_output=True, text=True).stdout.strip()
        except OSError:
            return None
    return {"platform": platform.platform(), "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "mem_bytes": sh(["sysctl", "-n", "hw.memsize"]), "power": sh(["pmset", "-g", "batt"]),
            "python": platform.python_version()}


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
            out[key] = v
    return out


def summarize(samples):
    """samples: list of {engine: {metric: value}} -> {engine: {metric: {median, min, max, n}}}"""
    summ = {}
    for e in ENGINES:
        vals = {}
        for s in samples:
            for k, v in flatten(s.get(e, {})).items():
                vals.setdefault(k, []).append(v)
        summ[e] = {k: {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)} for k, v in vals.items()}
    return summ


def check_valid(sample):
    for e in ENGINES:
        for k, v in flatten(sample[e]).items():
            if not (v == v and v > 0 and v != float("inf")):
                sys.exit(f"FAIL: {e} {k} = {v} is not a valid positive number")


def one_round(order, model, prompts, cfg, tmp, rest):
    sample = {e: {} for e in ENGINES}
    first = True
    for e in order:
        for P in cfg["agent_lens"]:
            if not first:
                time.sleep(rest)
            first = False
            sample[e][f"agents8_{P}"] = agents_once(e, model, prompts, P, cfg["ntg"], tmp, npl=8, timed=(P == cfg["rss_len"]))
        for P in cfg.get("agent16_lens", []):
            if not first:
                time.sleep(rest)
            first = False
            sample[e][f"agents16_{P}"] = agents_once(e, model, prompts, P, cfg["ntg"], tmp, npl=16, timed=False)
        time.sleep(rest)
        sample[e]["single"] = single_once(e, model, prompts, cfg["single_lens"], cfg["single_ntg"])
        if cfg["ttft"]:
            time.sleep(rest)
            sample[e]["ttft"] = ttft_once(e, model, prompts["short"])
    return sample


def markdown(summ, sizes, discarded, rounds):
    lines = [f"Rounds kept: {rounds - discarded} of {rounds} (discarded by health check: {discarded})", "",
             "| metric | " + " | ".join(ENGINES) + " |", "|---|" + "---|" * len(ENGINES)]
    keys = sorted({k for e in ENGINES for k in summ[e]})
    for k in keys:
        cells = []
        for e in ENGINES:
            s = summ[e].get(k)
            cells.append("-" if s is None else f"{s['median']:.4g} ({s['min']:.4g} to {s['max']:.4g})")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", f"Binary size: blood_cpp {sizes['blood_cpp_bytes']} bytes, llama-batched-bench + dylibs "
              f"{sizes['llama_batched_bench_plus_dylibs_bytes']} bytes"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--rest", type=float, default=10)
    ap.add_argument("--model", default="models/l32-3b-q4_0.gguf")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.quick:
        cfg = {"agent_lens": [1024], "agent16_lens": [], "ntg": 16, "rss_len": None, "single_lens": [512], "single_ntg": 16, "ttft": False}
        rounds, rest, out = 1, 0.0, a.out or "bench/results/quick.json"
    else:
        cfg = {"agent_lens": [1024, 3072, 4096], "agent16_lens": [3072], "ntg": 64, "rss_len": 3072, "single_lens": [512, 3072],
               "single_ntg": 64, "ttft": True}
        rounds, rest = a.rounds, a.rest
        out = a.out or f"bench/results/bench_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"

    for p in [BLOOD, a.model, f"{BASE}/llama-batched-bench", f"{BASE}/llama-bench"]:
        if not os.path.exists(p):
            sys.exit(f"FAIL: missing {p}")

    with tempfile.TemporaryDirectory() as tmp:
        lens = sorted(set(cfg["agent_lens"] + cfg.get("agent16_lens", []) + cfg["single_lens"]))
        prompts = {P: make_prompt(a.model, P, tmp) for P in lens}
        short = os.path.join(tmp, "short.txt")
        open(short, "w").write("Hello there")
        prompts["short"] = short

        samples, checks = [], []
        for r in range(rounds):
            order = ENGINES if r % 2 == 0 else ENGINES[::-1]
            h = None if a.quick else health(a.model)
            print(f"round {r + 1}/{rounds} order={order} health={h}", file=sys.stderr, flush=True)
            s = one_round(order, a.model, prompts, cfg, tmp, rest)
            check_valid(s)
            samples.append({"round": r + 1, "order": order, "health": h, "results": s})
            if r + 1 < rounds:
                time.sleep(rest)

    discarded = 0
    if not a.quick:
        best = max(s["health"]["prefill_tok_s"] for s in samples)
        for s in samples:
            s["discarded"] = s["health"]["prefill_tok_s"] < 0.95 * best
        discarded = sum(s["discarded"] for s in samples)
    kept = [s["results"] for s in samples if not s.get("discarded")]
    summ = summarize(kept)
    sizes = binary_sizes()

    report = {
        "mode": "quick" if a.quick else "full",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine": machine(),
        "model": a.model,
        "config": cfg,
        "rounds": rounds,
        "rest_s": rest,
        "discarded_rounds": discarded,
        "notes": {
            "agents8_blood": "8 one-token suffixes, so all 8 agents decode -n tokens from the shared prefix; "
                             "this matches llama-batched-bench -npp P -ntg N -npl 8. agg_tok_s = 8000/step_ms, "
                             "prefill_tok_s = P*1000/prefill_ms",
            "agents8_llama": "step_ms = 1000*t_tg/tg, agg_tok_s = speed_tg, prefill_tok_s = speed_pp",
            "single_blood": "prefill covers P-1 tokens; decode_tok_s = n*1000/decode_ms across all n decode steps",
            "ttft": "wall clock of one warm process run with -n 1, after one untimed run",
            "rss": "peak_rss_bytes from /usr/bin/time -l on the 3,072-token 8-agent run",
        },
        "samples": samples,
        "summary": summ,
        "binary_size": sizes,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(markdown(summ, sizes, discarded, rounds))
    print(f"\nraw JSON: {out}")
    if a.quick:
        print("QUICK OK: all 3 engines ran and gave valid results")


if __name__ == "__main__":
    main()
