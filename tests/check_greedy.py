"""M4 greedy parity check against tokens recorded from llama-server b13707. Frozen after review.

Usage (from the repo root): check_greedy.py MODEL EXPECTED_JSON

Contract for M4-2's `generate` command (this script calls it exactly like this):

    ./blood_cpp generate MODEL --file PROMPT_FILE -n 64 --ignore-eos --json

  - PROMPT_FILE is UTF-8 text, tokenized like `blood_cpp tokenize` (BOS first).
  - --ignore-eos: always produce exactly N tokens, and never pick an end-of-generation token
    (128001, 128008, 128009). llama-server's `ignore_eos: true` does the same: it bans those IDs
    while sampling, although its `top_logprobs` still lists them. The recorded `top2` therefore
    leaves them out (`top2_excludes` in EXPECTED_JSON).
  - --json: the LAST line of stdout is one JSON object:
        {"prompt_ids": [...], "tokens": [...N ints...], "prefill_ms": <float>, "decode_ms": <float>}
    prefill_ms is the time to prefill prompt tokens 0..n-2; decode_ms is the time for all N decode
    steps (the first step feeds the last prompt token). Other stdout lines are ignored.

Greedy tie rule (docs/PLAN.md section 7): a prompt passes if all 64 tokens match. Otherwise, at
the first differing index i, it passes only if top2[i][0] logprob - top2[i][1] logprob < 0.03
and our token is top2[i][1]'s ID. At most 2 of the 20 prompts may pass that way, and each is
printed. prompt_ids must equal the recorded ones. Median tok/s is printed, not gated.
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile

TIE_GAP = 0.03
MAX_TIES = 2


def run(model, prompt, n, tmp):
    path = os.path.join(tmp, "prompt.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(prompt)
    r = subprocess.run(["./blood_cpp", "generate", model, "--file", path, "-n", str(n), "--ignore-eos", "--json"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"generate exited {r.returncode}: {r.stderr.strip()[-500:]}")
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if not lines:
        raise RuntimeError("generate printed nothing")
    return json.loads(lines[-1])


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: check_greedy.py MODEL EXPECTED_JSON")
    model, expected = sys.argv[1], json.load(open(sys.argv[2]))
    n = expected["n_predict"]
    entries = expected["entries"]
    bad, ties, pre, dec = [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for k, e in enumerate(entries):
            try:
                out = run(model, e["prompt"], n, tmp)
                got = [int(t) for t in out["tokens"]]
                ids = [int(t) for t in out["prompt_ids"]]
                pms, dms = float(out["prefill_ms"]), float(out["decode_ms"])
            except Exception as ex:
                print(f"FAIL prompt {k}: {ex}")
                bad.append(k)
                continue
            if ids != e["prompt_ids"]:
                print(f"FAIL prompt {k}: prompt_ids differ from the recorded ones")
                bad.append(k)
                continue
            if pms > 0 and len(ids) > 1:
                pre.append((len(ids) - 1) * 1000.0 / pms)
            if dms > 0:
                dec.append(n * 1000.0 / dms)
            want = e["tokens"]
            if len(got) != n:
                print(f"FAIL prompt {k}: got {len(got)} tokens, want {n}")
                bad.append(k)
                continue
            if got == want:
                continue
            i = next(j for j in range(n) if got[j] != want[j])
            (id0, lp0), (id1, lp1) = e["top2"][i]
            gap = lp0 - lp1
            if gap < TIE_GAP and got[i] == id1:
                print(f"TIE prompt {k} at token {i}: server {id0} ({lp0:.4f}), ours {got[i]} = second ({lp1:.4f}), gap {gap:.4f}")
                ties.append(k)
            else:
                print(f"FAIL prompt {k} at token {i}: server {want[i]}, ours {got[i]}, top2 {e['top2'][i]}")
                bad.append(k)
    if len(ties) > MAX_TIES:
        print(f"FAIL: {len(ties)} prompts used the tie path, at most {MAX_TIES} may")
    if pre:
        print(f"median prefill {statistics.median(pre):.1f} tok/s, median decode {statistics.median(dec) if dec else 0:.1f} tok/s (reported, not gated)")
    ok = not bad and len(ties) <= MAX_TIES and len(entries) == 20
    print(f"check_greedy {model}: {len(entries) - len(bad)}/{len(entries)} prompts pass, {len(ties)} by tie:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
