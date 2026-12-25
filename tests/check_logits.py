"""M4 numeric check against the NumPy reference. Frozen after review.

Usage (from the repo root): check_logits.py M1 M3

For each model, on prompt 0 of tests/prompts/greedy.json (tokenized by ./blood_cpp tokenize):
  1. tests/ref_numpy.py MODEL IDS TMP/ref  -> ref.hidden.npy [layers, n, n_embd], ref.logits.npy [n_vocab]
  2. ./gate0_run model MODEL TMP/ids.bin TMP/out (ids.bin: little-endian u32 IDs)
       -> out.layer0.bin f32 [n, n_embd], hidden state after layer 0's second residual add
       -> out.logits.bin f32 [n_vocab], logits for the last token
     gate0_run runs bcpp.Graph.debug_forward: prefill tokens 0..n-2, last token through the decode step.
Checks, all values finite:
  layer 0 hidden state  max_abs_err <= 5e-3
  all n_vocab log-probabilities (log_softmax of logits)  max_abs_err <= 0.03
Exits 0 only when both models pass both checks.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HIDDEN_TOL = 5e-3
LOGPROB_TOL = 0.03
HERE = os.path.dirname(os.path.abspath(__file__))


def log_softmax(z):
    z = z.astype(np.float64)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def tokenize(model, text, tmp):
    path = os.path.join(tmp, "prompt.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run(["./blood_cpp", "tokenize", model, path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"blood_cpp tokenize failed: {r.stderr.strip()}")
    return json.loads(r.stdout)


def check(model):
    prompt = json.load(open(os.path.join(HERE, "prompts", "greedy.json")))[0]
    with tempfile.TemporaryDirectory() as tmp:
        ids = tokenize(model, prompt, tmp)
        print(f"{model}: prompt 0 {prompt!r}, {len(ids)} tokens")
        ref = os.path.join(tmp, "ref")
        r = subprocess.run([sys.executable, os.path.join(HERE, "ref_numpy.py"), model, json.dumps(ids), ref])
        if r.returncode != 0:
            print("FAIL: ref_numpy.py failed")
            return False
        hidden0 = np.load(ref + ".hidden.npy")[0]
        ref_logits = np.load(ref + ".logits.npy")
        np.array(ids, dtype="<u4").tofile(os.path.join(tmp, "ids.bin"))
        out = os.path.join(tmp, "out")
        r = subprocess.run(["./gate0_run", "model", model, os.path.join(tmp, "ids.bin"), out])
        if r.returncode != 0:
            print(f"FAIL: gate0_run model exited {r.returncode}")
            return False
        try:
            layer0 = np.fromfile(out + ".layer0.bin", dtype="<f4")
            logits = np.fromfile(out + ".logits.bin", dtype="<f4")
        except OSError as e:
            print(f"FAIL: missing output: {e}")
            return False
        ok = True
        if layer0.size != hidden0.size:
            print(f"FAIL: layer0 has {layer0.size} floats, want {hidden0.size}")
            return False
        if logits.size != ref_logits.size:
            print(f"FAIL: logits has {logits.size} floats, want {ref_logits.size}")
            return False
        layer0 = layer0.reshape(hidden0.shape)
        if not np.isfinite(layer0).all():
            print(f"FAIL: layer0 has {int((~np.isfinite(layer0)).sum())} non-finite values")
            ok = False
        else:
            err = float(np.abs(layer0 - hidden0).max())
            good = err <= HIDDEN_TOL
            print(f"{'ok' if good else 'FAIL'}: layer 0 hidden max_abs_err {err:.6f} (limit {HIDDEN_TOL})")
            ok &= good
        if not np.isfinite(logits).all():
            print(f"FAIL: logits have {int((~np.isfinite(logits)).sum())} non-finite values")
            ok = False
        else:
            err = float(np.abs(log_softmax(logits) - log_softmax(ref_logits)).max())
            good = err <= LOGPROB_TOL
            print(f"{'ok' if good else 'FAIL'}: log-prob max_abs_err {err:.6f} over {logits.size} tokens (limit {LOGPROB_TOL})")
            print(f"   argmax ours {int(logits.argmax())} ref {int(ref_logits.argmax())}")
            ok &= good
        return ok


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: check_logits.py M1 M3")
    results = []
    for model in sys.argv[1:]:
        try:
            results.append(check(model))
        except Exception as e:  # a crash is a failure, reported plainly
            print(f"FAIL: {model}: {e}")
            results.append(False)
    print("check_logits:", "PASS" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
