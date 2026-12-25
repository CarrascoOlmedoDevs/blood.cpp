"""NumPy reference for Llama GGUF files. Frozen: only the reviewer may change it.

Verified on 2026-12-25 against llama.cpp b13707 (Metal) on l32-1b-q4_0.gguf: the largest
difference over all 128,256 next-token log-probabilities was 0.0077.

Usage: ref_numpy.py MODEL IDS_JSON OUT_PREFIX [--layers N]
Writes OUT_PREFIX.hidden.npy [layers, tokens, n_embd], after each layer's second residual add,
and, when every layer ran, OUT_PREFIX.logits.npy [n_vocab] for the last token.
"""
import json
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


class Model:
    def __init__(self, path):
        reader = GGUFReader(path)
        self.tensors = {t.name: t for t in reader.tensors}
        self.order = [t.name for t in reader.tensors]
        get = lambda key: reader.fields[key].contents()
        self.n_layer = get("llama.block_count")
        self.n_embd = get("llama.embedding_length")
        self.n_head = get("llama.attention.head_count")
        self.n_kv = get("llama.attention.head_count_kv")
        self.head_dim = get("llama.attention.key_length")
        self.n_vocab = get("llama.vocab_size")
        self.eps = get("llama.attention.layer_norm_rms_epsilon")
        base = get("llama.rope.freq_base")
        steps = np.arange(0, self.head_dim, 2) / self.head_dim
        self.inv_freq = (1.0 / base**steps / self.weight("rope_freqs.weight")).astype(np.float32)

    def weight(self, name, rows=slice(None)):
        """Weight as float32 [n_out, n_in], or [n] for a 1-D tensor."""
        t = self.tensors[name]
        return dequantize(t.data[rows], t.tensor_type).astype(np.float32)


def rms_norm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope(x, pos, inv_freq):
    """x is [n, heads, head_dim]; rotates adjacent pairs (2i, 2i+1)."""
    angle = np.outer(pos, inv_freq).astype(np.float32)[:, None]
    c, s = np.cos(angle), np.sin(angle)
    a, b = x[..., 0::2], x[..., 1::2]
    y = np.empty_like(x)
    y[..., 0::2] = a * c - b * s
    y[..., 1::2] = a * s + b * c
    return y


def layer(m, l, x):
    n, name = len(x), lambda s: f"blk.{l}.{s}.weight"
    pos = np.arange(n)
    h = rms_norm(x, m.weight(name("attn_norm")), m.eps)
    q = rope((h @ m.weight(name("attn_q")).T).reshape(n, m.n_head, m.head_dim), pos, m.inv_freq)
    k = rope((h @ m.weight(name("attn_k")).T).reshape(n, m.n_kv, m.head_dim), pos, m.inv_freq)
    v = (h @ m.weight(name("attn_v")).T).reshape(n, m.n_kv, m.head_dim)
    k, v = (np.repeat(t, m.n_head // m.n_kv, axis=1) for t in (k, v))
    score = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(m.head_dim)
    score = np.where(np.tril(np.ones((n, n), bool)), score, -np.inf)
    w = np.exp(score - score.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    out = np.einsum("hij,jhd->ihd", w, v).reshape(n, -1)
    x = x + out @ m.weight(name("attn_output")).T
    h = rms_norm(x, m.weight(name("ffn_norm")), m.eps)
    gate = h @ m.weight(name("ffn_gate")).T
    up = h @ m.weight(name("ffn_up")).T
    return x + (gate / (1.0 + np.exp(-gate)) * up) @ m.weight(name("ffn_down")).T


def lm_head(m, x, step=16384):
    h = rms_norm(x, m.weight("output_norm.weight"), m.eps)
    head = "output.weight" if "output.weight" in m.tensors else "token_embd.weight"
    parts = [h @ m.weight(head, slice(i, i + step)).T for i in range(0, m.n_vocab, step)]
    return np.concatenate(parts, axis=-1)


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def main():
    path, ids, prefix = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
    m = Model(path)
    layers = int(sys.argv[5]) if len(sys.argv) > 5 else m.n_layer
    x, hidden = m.weight("token_embd.weight", np.array(ids)), []
    for l in range(layers):
        x = layer(m, l, x)
        hidden.append(x)
    np.save(prefix + ".hidden.npy", np.stack(hidden))
    if layers == m.n_layer:
        logits = lm_head(m, x[-1])
        np.save(prefix + ".logits.npy", logits)
        lp = log_softmax(logits)
        print("top5", [(int(i), round(float(lp[i]), 4)) for i in np.argsort(-lp)[:5]])


if __name__ == "__main__":
    main()
