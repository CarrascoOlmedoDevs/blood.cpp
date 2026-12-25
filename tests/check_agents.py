"""M5 eight-agent check against tokens recorded from llama-server b13707. Frozen after review.

Usage (from the repo root): check_agents.py MODEL EXPECTED_JSON

Contract for M5-1's `agents` command (this script calls it exactly like this):

    ./blood_cpp agents MODEL --prefix FILE --suffixes FILE -n N [--ignore-eos] [--json]

  - --prefix FILE is UTF-8 text, tokenized like `blood_cpp tokenize` (BOS first).
  - --suffixes FILE is a JSON array of 8 UTF-8 strings. Each is tokenized on its own, WITHOUT BOS.
    Agent a's prompt is prefix_ids + suffix_ids[a].
  - --ignore-eos: every agent produces exactly N tokens and never picks 128001, 128008, or 128009,
    like llama-server's `ignore_eos: true`. The recorded `top2` leaves those IDs out.
  - --json: the LAST line of stdout is one JSON object:
        {"prefix_len": 3072, "suffix_lens": [8 ints], "tokens": [[N ints], ... 8 lists],
         "prefill_ms": <float>, "decode_ms": <float>, "steps": <int>, "step_ms": <float>}
    tokens[a] is agent a's generated tokens. steps is the number of decode steps executed.
    step_ms is the median time of one decode step for all 8 agents. Other stdout lines are ignored.

Checks (all must pass):
  1. Parity: shared_3072.txt + suffixes.json, -n 64. prefix_len and suffix_lens must equal the
     recorded ones. Each agent's 64 tokens must match the server running that agent alone, under
     the greedy tie rule (docs/PLAN.md section 7): at the first difference i, it passes only if
     top2[i][0] logprob - top2[i][1] logprob < 0.03 and our token is top2[i][1]'s ID. At most 1 of
     8 agents may pass that way, and each is printed. Timings are printed, not gated.
  2. Same suffix: the first 256 characters of the shared text, 8 copies of suffix 0, -n 16.
     All 8 streams must be identical.
  3. Swap: the same short prefix, the 8 suffixes, -n 16, then again with suffixes 2 and 5 swapped.
     Streams 2 and 5 must swap, and the other 6 must not change.
"""
import json
import os
import subprocess
import sys
import tempfile

TIE_GAP = 0.03
MAX_TIES = 1
SHORT_CHARS = 256
SHORT_N = 16


def run(model, prefix_path, suffixes, n, tmp):
    spath = os.path.join(tmp, "suffixes.json")
    with open(spath, "w", encoding="utf-8") as f:
        json.dump(suffixes, f, ensure_ascii=False)
    cmd = ["./blood_cpp", "agents", model, "--prefix", prefix_path, "--suffixes", spath, "-n", str(n), "--ignore-eos", "--json"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"agents exited {r.returncode}: {r.stderr.strip()[-500:]}")
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if not lines:
        raise RuntimeError("agents printed nothing")
    out = json.loads(lines[-1])
    toks = [[int(t) for t in row] for row in out["tokens"]]
    if len(toks) != len(suffixes) or any(len(row) != n for row in toks):
        raise RuntimeError(f"want {len(suffixes)} streams of {n} tokens, got {[len(row) for row in toks]}")
    out["tokens"] = toks
    return out


def parity(model, expected, tmp):
    n = expected["n_predict"]
    agents = expected["agents"]
    sufs = [e["suffix"] for e in agents]
    out = run(model, expected["shared_file"], sufs, n, tmp)
    ok = True
    if int(out["prefix_len"]) != len(expected["shared_ids"]):
        print(f"FAIL parity: prefix_len {out['prefix_len']}, want {len(expected['shared_ids'])}")
        ok = False
    want_lens = [len(e["suffix_ids"]) for e in agents]
    if [int(x) for x in out["suffix_lens"]] != want_lens:
        print(f"FAIL parity: suffix_lens {out['suffix_lens']}, want {want_lens}")
        ok = False
    bad, ties = [], []
    for a, e in enumerate(agents):
        got, want = out["tokens"][a], e["tokens"]
        if got == want:
            continue
        i = next(j for j in range(n) if got[j] != want[j])
        (id0, lp0), (id1, lp1) = e["top2"][i]
        gap = lp0 - lp1
        if gap < TIE_GAP and got[i] == id1:
            print(f"TIE agent {a} at token {i}: server {id0} ({lp0:.4f}), ours {got[i]} = second ({lp1:.4f}), gap {gap:.4f}")
            ties.append(a)
        else:
            print(f"FAIL agent {a} at token {i}: server {want[i]}, ours {got[i]}, top2 {e['top2'][i]}")
            bad.append(a)
    if len(ties) > MAX_TIES:
        print(f"FAIL: {len(ties)} agents used the tie path, at most {MAX_TIES} may")
    dms = float(out["decode_ms"])
    tps = len(agents) * n * 1000.0 / dms if dms > 0 else 0.0
    print(f"step_ms {float(out['step_ms']):.2f}, steps {out['steps']}, prefill_ms {float(out['prefill_ms']):.1f}, "
          f"decode_ms {dms:.1f}, aggregate {tps:.1f} tok/s (reported, not gated)")
    print(f"parity: {len(agents) - len(bad)}/{len(agents)} agents pass, {len(ties)} by tie")
    return ok and not bad and len(ties) <= MAX_TIES and len(agents) == 8


def same_suffix(model, short_path, sufs, tmp):
    out = run(model, short_path, [sufs[0]] * 8, SHORT_N, tmp)
    ok = all(row == out["tokens"][0] for row in out["tokens"])
    if not ok:
        print("FAIL same suffix: streams differ:", out["tokens"])
    return ok


def swap(model, short_path, sufs, tmp):
    a = run(model, short_path, sufs, SHORT_N, tmp)["tokens"]
    swapped = list(sufs)
    swapped[2], swapped[5] = swapped[5], swapped[2]
    b = run(model, short_path, swapped, SHORT_N, tmp)["tokens"]
    want = list(a)
    want[2], want[5] = want[5], want[2]
    ok = b == want
    if not ok:
        print("FAIL swap: changed streams:", [k for k in range(8) if b[k] != want[k]])
    return ok


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: check_agents.py MODEL EXPECTED_JSON")
    model, expected = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8"))
    sufs = [e["suffix"] for e in expected["agents"]]
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        short_path = os.path.join(tmp, "short.txt")
        with open(expected["shared_file"], encoding="utf-8") as f:
            short = f.read()[:SHORT_CHARS]
        with open(short_path, "w", encoding="utf-8") as f:
            f.write(short)
        for name, fn in (("parity", lambda: parity(model, expected, tmp)),
                         ("same suffix", lambda: same_suffix(model, short_path, sufs, tmp)),
                         ("swap", lambda: swap(model, short_path, sufs, tmp))):
            try:
                results[name] = fn()
            except Exception as ex:
                print(f"FAIL {name}: {ex}")
                results[name] = False
            print(f"{name}: {'PASS' if results[name] else 'FAIL'}")
    ok = all(results.values())
    print(f"check_agents {model}:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
