"""Gate 0 fixtures: make_fixtures.py OUT_DIR MODEL [--seed N]

Writes raw little-endian arrays drawn from numpy.random.default_rng(seed), and the f32
references computed from them. Draw order is fixed: attn_q, attn_k, attn_v, mm_x_3072, mm_x_8192.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from ref_numpy import Model  # noqa: E402

L, B, H, G, P, D = 28, 8, 24, 8, 3072, 128
ROWS = 8
SLICE = 16384


def attention(q, k, v):
    """q f32 [L, B, H, D], k and v f32 [L, G, P, D] -> f32 [L, B, H*D]."""
    r = H // G
    out = np.empty((L, B, H * D), np.float32)
    scale = np.float32(1.0 / np.sqrt(D))
    for l in range(L):
        ql = q[l].reshape(B, G, r, D)
        s = np.einsum("bgrd,gpd->bgrp", ql, k[l]) * scale
        w = np.exp(s - s.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        out[l] = np.einsum("bgrp,gpd->bgrd", w, v[l]).reshape(B, H * D)
    return out


def matmuls(m, x3, x8):
    """y = x @ W.T for every 2-D weight, in GGUF order, as f32 [8, n_out] each."""
    parts = []
    for name in m.order:
        t = m.tensors[name]
        if len(t.shape) != 2:
            continue
        n_in, n_out = int(t.shape[0]), int(t.shape[1])
        x = {3072: x3, 8192: x8}[n_in]
        y = np.empty((ROWS, n_out), np.float32)
        for i in range(0, n_out, SLICE):
            w = m.weight(name, slice(i, i + SLICE))
            y[:, i:i + len(w)] = x @ w.T
        parts.append(y.ravel())
    return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    put = lambda name, arr: arr.astype(arr.dtype.newbyteorder("<")).tofile(os.path.join(a.out_dir, name))

    rng = np.random.default_rng(a.seed)
    q = rng.standard_normal((L, B, H, D), dtype=np.float32)
    k = rng.standard_normal((L, G, P, D), dtype=np.float32).astype(np.float16)
    v = rng.standard_normal((L, G, P, D), dtype=np.float32).astype(np.float16)
    x3 = rng.standard_normal((ROWS, 3072), dtype=np.float32)
    x8 = rng.standard_normal((ROWS, 8192), dtype=np.float32)

    put("attn_q.bin", q)
    put("attn_k.bin", k)
    put("attn_v.bin", v)
    put("attn_ref.bin", attention(q, k.astype(np.float32), v.astype(np.float32)))
    del k, v
    put("mm_x_3072.bin", x3)
    put("mm_x_8192.bin", x8)
    put("mm_ref.bin", matmuls(Model(a.model), x3, x8))
    print(f"fixtures seed {a.seed} in {a.out_dir}")


if __name__ == "__main__":
    main()
