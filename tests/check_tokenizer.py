"""Checks `blood_cpp tokenize` against llama-tokenize. Frozen.

Runs both tools on every prompt in PROMPTS_JSON and on 200 fixed random slices of
docs/blood-ref/references/language.md. Token IDs must be identical on every case.

Usage: check_tokenizer.py MODEL LLAMA_TOKENIZE BLOOD_CPP PROMPTS_JSON
"""
import json
import os
import random
import subprocess
import sys
import tempfile

CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "blood-ref", "references", "language.md")


def last_json_line(cmd):
    """Runs cmd and parses its last stdout line as a JSON list of IDs, the way ref_tokenizer.py does."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    if r.returncode != 0 or not lines:
        raise RuntimeError(f"exit {r.returncode}: {r.stderr.strip()[-300:] or r.stdout.strip()[-300:]}")
    ids = json.loads(lines[-1])
    if not isinstance(ids, list) or not all(isinstance(x, int) for x in ids):
        raise RuntimeError(f"not a list of ints: {lines[-1][:200]}")
    return ids


def cases(prompts_path):
    prompts = json.load(open(prompts_path, encoding="utf-8"))
    out = [(f"prompt {i}", p) for i, p in enumerate(prompts)]
    text = open(CORPUS, encoding="utf-8").read()
    rng = random.Random(42)
    for i in range(200):
        size = rng.randint(1, 400)
        start = rng.randrange(0, max(1, len(text) - size))
        out.append((f"slice {i} [{start}:{start + size}]", text[start : start + size]))
    return out, len(prompts)


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    model, llama, blood, prompts_path = sys.argv[1:]
    all_cases, n_prompts = cases(prompts_path)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k, (name, s) in enumerate(all_cases):
            path = os.path.join(tmp, f"case{k}.txt")
            with open(path, "wb") as f:
                f.write(s.encode("utf-8"))
            want = last_json_line([llama, "-m", model, "-f", path, "--ids", "--no-escape"])
            try:
                got = last_json_line([blood, "tokenize", model, path])
            except Exception as e:  # blood_cpp crashed or printed something unparsable
                bad += 1
                print(f"FAIL {name} {s[:60]!r}: blood_cpp error: {e}")
                continue
            if got != want:
                bad += 1
                at = next((j for j, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
                print(f"FAIL {name} {s[:60]!r}: first diff at {at}, len want {len(want)} got {len(got)}")
                print(f"  want {want[max(0, at - 3) : at + 5]}")
                print(f"  got  {got[max(0, at - 3) : at + 5]}")
    total = len(all_cases)
    if bad:
        print(f"tokenizer FAILED: {bad} of {total} cases differ ({n_prompts} prompts + {total - n_prompts} slices)")
        sys.exit(1)
    print(f"tokenizer ok: {n_prompts} prompts + {total - n_prompts} slices")


if __name__ == "__main__":
    main()
