"""M3 kernel checks: kernel_cases.py MODEL_1B MODEL_3B

For each case, writes inputs and DIR/params.bin to tests/fixtures/<case>/, runs
`./gate0_run kernel NAME DIR`, and compares the outputs with NumPy (tests/ref_numpy.py and
PLAN.md section 4.7). params.bin is little-endian u32: B, H, G, D, then the words that
gate0/kernel_run.blood lists for NAME. DIR/model.gguf links to the model file.

Limits (PLAN.md, M3): every float output is finite with max_abs_err <= 1e-3. argmax and
kv_store match exactly, after rounding the reference to half. Exit status 1 if any case fails.
"""
import os
import shutil
import subprocess
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ref_numpy import Model, rms_norm, rope  # noqa: E402

FIX = os.path.join(HERE, "fixtures")
RUN = os.path.join(ROOT, "gate0_run")
TOL = 1e-3
CHUNK = 512        # bcpp.PREFIX_CHUNK
TAIL_CAP = 512     # T
KV_LAYERS = 2      # caches hold two layers; every case binds layer 1
JUNK = 100.0       # K and V slots a kernel must not read
NAN32 = 0x7FC00000

results = []


def rng_for(name):
    return np.random.default_rng(zlib.crc32(name.encode()))


def u32(x):
    return [int(x) & 0xFFFFFFFF]


def u64(x):
    return [int(x) & 0xFFFFFFFF, int(x) >> 32]


def f32bits(x):
    return [int(np.float32(x).view(np.uint32))]


def put(d, name, arr):
    np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tofile(os.path.join(d, name))


def get(d, name, dtype):
    return np.fromfile(os.path.join(d, name), dtype=np.dtype(dtype).newbyteorder("<"))


def tensor_words(t, row0=0, n_out=None):
    """TensorRef words for rows row0 .. row0 + n_out of GGUF tensor t."""
    full = int(t.shape[1])
    row_bytes = int(t.n_bytes) // full
    n_out = full if n_out is None else n_out
    return u64(int(t.data_offset) + row0 * row_bytes) + [int(t.tensor_type), int(t.shape[0]), n_out, row_bytes]


def run_case(case, kernel, m, b, words, inputs, check):
    """Writes the fixture, runs the kernel, and records PASS or FAIL from check(dir)."""
    d = os.path.join(FIX, case)
    os.makedirs(d)
    put(d, "params.bin", np.array([b, m.n_head, m.n_kv, m.head_dim] + words, np.uint32))
    for name, arr in inputs.items():
        put(d, name, arr)
    os.symlink(m.path, os.path.join(d, "model.gguf"))
    try:
        p = subprocess.run([RUN, "kernel", kernel, d], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return record(case, False, "timeout after 300 s")
    if p.returncode != 0:
        lines = p.stderr.strip().splitlines() or [f"exit {p.returncode}"]
        return record(case, False, f"gate0_run exit {p.returncode}: {lines[-1]}")
    try:
        ok, detail = check(d)
    except Exception as e:  # a missing or short output file
        ok, detail = False, f"cannot check: {e}"
    record(case, ok, detail)


def record(case, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {case}: {detail}", flush=True)


def close(got, ref):
    got = np.asarray(got, np.float64).ravel()
    ref = np.asarray(ref, np.float64).ravel()
    if got.size != ref.size:
        return False, f"size {got.size}, expected {ref.size}"
    if not np.isfinite(got).all():
        return False, f"{int((~np.isfinite(got)).sum())} non-finite values"
    err = float(np.abs(got - ref).max()) if got.size else 0.0
    return err <= TOL, f"max_abs_err {err:.3e}"


def all_of(*checks):
    ok = all(c[0] for c in checks)
    return ok, "; ".join(c[1] for c in checks)


# ---- ops.metal ----

def embed_cases(m, tag):
    t = m.tensors["token_embd.weight"]
    assert int(t.tensor_type) == 14, "token_embd.weight is not Q6_K"
    for n in (1, 8, 33):
        case = f"{tag}_embed_q6_K_n{n}"
        edge = [128255] if n == 1 else [0, 128000, 128255]
        tokens = np.array(edge + list(rng_for(case).integers(0, m.n_vocab, n - len(edge))), np.uint32)
        ref = m.weight("token_embd.weight", tokens.astype(np.int64))
        run_case(case, "embed_q6_K", m, 1, tensor_words(t) + [n], {"tokens.bin": tokens},
                 lambda d, ref=ref: close(get(d, "out.bin", np.float32), ref))


def rms_norm_cases(m, tag):
    w = m.weight("blk.0.attn_norm.weight")
    e = m.n_embd
    for n in (1, 7, 8, 33, 512):
        case = f"{tag}_rms_norm_n{n}"
        x = rng_for(case).standard_normal((n, e), dtype=np.float32) * 2
        ref = rms_norm(x.astype(np.float64), w.astype(np.float64), m.eps)
        run_case(case, "rms_norm", m, 1, [n, e] + f32bits(m.eps), {"x.bin": x, "w.bin": w},
                 lambda d, ref=ref: close(get(d, "out.bin", np.float32), ref))


def positions(rng, n, top):
    edge = [3072] if n == 1 else [0, 1, 3072]
    return np.array(edge + list(rng.integers(0, top, n - len(edge))), np.uint32)


def rope_q_cases(m, tag):
    h, dim = m.n_head, m.head_dim
    for n in (1, 8, 33):
        case = f"{tag}_rope_q_n{n}"
        rng = rng_for(case)
        q = rng.standard_normal((n, h, dim), dtype=np.float32)
        pos = positions(rng, n, 4096)
        ref = rope(q, pos.astype(np.int64), m.inv_freq)
        run_case(case, "rope_q", m, 1, [n], {"q.bin": q, "inv_freq.bin": m.inv_freq, "pos.bin": pos},
                 lambda d, ref=ref: close(get(d, "out.bin", np.float32), ref))


def same_half(got, ref, name):
    got, ref = got.view(np.uint16), ref.view(np.uint16)
    if got.size != ref.size:
        return False, f"{name} size {got.size}, expected {ref.size}"
    bad = int((got != ref).sum())
    return bad == 0, f"{name} {bad} of {ref.size} halves differ"


def kv_store_cases(m, tag):
    g, dim = m.n_kv, m.head_dim
    for layout in ("shared", "tail"):
        for n in (1, 8, 33):
            case = f"{tag}_kv_store_{layout}_n{n}"
            rng = rng_for(case)
            if layout == "shared":
                cap = 3080                                   # P
                slots = positions(rng, n, cap) if n == 1 else None
                if slots is None:
                    rest = rng.choice(np.setdiff1d(np.arange(cap), [0, 1, 3072]), n - 3, replace=False)
                    slots = np.concatenate([[0, 1, 3072], rest]).astype(np.uint32)
                pos = slots
                row_base = slots.astype(np.int64) * dim
                head_stride = cap * dim
                layer_el = g * cap * dim
                cache_el = KV_LAYERS * layer_el
            else:
                agents, prefix_len = 8, 3072
                agent_stride = KV_LAYERS * g * TAIL_CAP * dim
                pairs = [(7, 511)] if n == 1 else [(0, 0), (7, 511), (3, 1)]
                cells = rng.choice(np.setdiff1d(np.arange(agents * TAIL_CAP), [a * TAIL_CAP + t for a, t in pairs]),
                                   n - len(pairs), replace=False)
                pairs += [(int(c) // TAIL_CAP, int(c) % TAIL_CAP) for c in cells]
                a_ids = np.array([a for a, _ in pairs], np.int64)
                t_ids = np.array([t for _, t in pairs], np.int64)
                pos = (prefix_len + t_ids).astype(np.uint32)
                row_base = a_ids * agent_stride + t_ids * dim
                head_stride = TAIL_CAP * dim
                layer_el = g * TAIL_CAP * dim
                cache_el = agents * agent_stride
            k = rng.standard_normal((n, g * dim), dtype=np.float32)
            v = rng.standard_normal((n, g * dim), dtype=np.float32)
            kc = np.full(cache_el, 0x5A5A, np.uint16).view(np.float16)
            vc = np.full(cache_el, 0x2A2A, np.uint16).view(np.float16)
            krot = rope(k.reshape(n, g, dim), pos.astype(np.int64), m.inv_freq).astype(np.float16)
            vh = v.reshape(n, g, dim).astype(np.float16)
            k_ref, v_ref = kc.copy(), vc.copy()
            for i in range(n):
                for j in range(g):
                    at = layer_el + int(row_base[i]) + j * head_stride
                    k_ref[at:at + dim] = krot[i, j]
                    v_ref[at:at + dim] = vh[i, j]
            words = [n, head_stride] + u64(2 * layer_el) + [2 * cache_el]
            inputs = {"k.bin": k, "v.bin": v, "kc.bin": kc, "vc.bin": vc, "inv_freq.bin": m.inv_freq,
                      "pos.bin": pos, "row_base.bin": row_base.astype(np.uint32)}
            run_case(case, "kv_store", m, 1, words, inputs,
                     lambda d, kr=k_ref, vr=v_ref: all_of(same_half(get(d, "kc_out.bin", np.float16), kr, "K"),
                                                         same_half(get(d, "vc_out.bin", np.float16), vr, "V")))


def pair_cases(m, tag, kernel, width):
    for rows in (1, 8, 33):
        case = f"{tag}_{kernel}_n{rows}"
        rng = rng_for(case)
        a = rng.standard_normal(rows * width, dtype=np.float32) * 3
        b = rng.standard_normal(rows * width, dtype=np.float32) * 3
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        ref = a64 / (1.0 + np.exp(-a64)) * b64 if kernel == "swiglu" else a64 + b64
        run_case(case, kernel, m, 1, [rows * width], {"a.bin": a, "b.bin": b},
                 lambda d, ref=ref: close(get(d, "out.bin", np.float32), ref))


def argmax_cases(m, tag):
    vocab = m.n_vocab
    for n in (1, 8):
        case = f"{tag}_argmax_n{n}"
        rng = rng_for(case)
        z = rng.standard_normal((8, vocab), dtype=np.float32) * 4
        z[1, 777] = z[1, 99999] = 50.0            # tie: expect 777
        z[2, 0] = 50.0                            # first ID
        z[3, vocab - 1] = 50.0                    # last ID
        z[4, 5] = z[4, vocab - 1] = 50.0          # tie across the row: expect 5
        z[6] = 0.0                                # every ID ties: expect 0
        z[7, 64000:64002] = 50.0                  # neighbors tie: expect 64000
        z = z[[1]] if n == 1 else z
        ref = np.argmax(z, axis=1).astype(np.uint32)   # first maximum, the lowest ID
        assert n == 1 or list(ref[1:5]) == [777, 0, vocab - 1, 5]

        def check(d, ref=ref):
            got = get(d, "out.bin", np.uint32)
            if got.size != ref.size:
                return False, f"size {got.size}, expected {ref.size}"
            return bool((got == ref).all()), f"got {got.tolist()}, expected {ref.tolist()}"
        run_case(case, "argmax", m, 1, [n, vocab], {"logits.bin": z}, check)


# ---- attention ----

def plain_attention(q, keys, values, scale):
    """q [Dh], keys and values [N, Dh], float64. An empty token set gives 0, as attn_merge does."""
    if len(keys) == 0:
        return np.zeros(q.shape), -np.inf, 0.0, np.zeros(q.shape)
    s = scale * (keys @ q)
    mx = s.max()
    w = np.exp(s - mx)
    o = w @ values
    return o / w.sum(), mx, w.sum(), o


def kv_halves(rng, shape):
    return rng.standard_normal(shape, dtype=np.float32).astype(np.float16)


def attn_tail_cases(m, tag):
    h, g, dim = m.n_head, m.n_kv, m.head_dim
    r = h // g
    scale = 1.0 / np.sqrt(dim)
    cap = 3072
    tails8 = [0, 1, 7, 511, 3, 100, 256, 50]
    tails1 = [0, 1, 7, 511, 300]
    for b in (1, 8):
        for i, prefix_len in enumerate((0, 1, 255, 257, 3072)):
            case = f"{tag}_attn_tail_b{b}_p{prefix_len}"
            rng = rng_for(case)
            tails = np.array(tails8[i:] + tails8[:i] if b == 8 else [tails1[i]], np.uint32)
            q = rng.standard_normal((b, h, dim), dtype=np.float32)
            k = kv_halves(rng, (g, cap, dim))
            v = kv_halves(rng, (g, cap, dim))
            k[:, prefix_len:] = JUNK
            v[:, prefix_len:] = JUNK
            agent_stride = KV_LAYERS * g * TAIL_CAP * dim
            tk = np.full((b, KV_LAYERS, g, TAIL_CAP, dim), JUNK, np.float16)
            tv = np.full((b, KV_LAYERS, g, TAIL_CAP, dim), JUNK, np.float16)
            for a in range(b):
                tk[a, 1, :, :tails[a]] = kv_halves(rng, (g, int(tails[a]), dim))
                tv[a, 1, :, :tails[a]] = kv_halves(rng, (g, int(tails[a]), dim))
            k64, v64, tk64, tv64 = (x.astype(np.float64) for x in (k, v, tk, tv))
            out = np.zeros((b, h, dim))
            tail_ref = []                       # (agent, head, m, z, o / z) of the tail part
            for a in range(b):
                for hh in range(h):
                    kv = hh // r
                    t = int(tails[a])
                    keys = np.concatenate([k64[kv, :prefix_len], tk64[a, 1, kv, :t]])
                    vals = np.concatenate([v64[kv, :prefix_len], tv64[a, 1, kv, :t]])
                    out[a, hh] = plain_attention(q[a, hh].astype(np.float64), keys, vals, scale)[0]
                    norm, mx, z, _ = plain_attention(q[a, hh].astype(np.float64), tk64[a, 1, kv, :t], tv64[a, 1, kv, :t], scale)
                    tail_ref.append((a, hh, mx, z, norm))
            parts = (prefix_len + CHUNK - 1) // CHUNK
            words = [prefix_len, cap, TAIL_CAP, agent_stride] + u64(2 * g * TAIL_CAP * dim)
            inputs = {"q.bin": q, "k.bin": k, "v.bin": v, "tk.bin": tk, "tv.bin": tv, "tail_len.bin": tails}

            def check(d, out=out, tail_ref=tail_ref, parts=parts, b=b):
                po = get(d, "part_o.bin", np.float32).reshape(parts + 1, b, h, dim)[parts]
                pm = get(d, "part_ms.bin", np.float32).reshape(parts + 1, b, h, 2)[parts]
                got_m, ref_m, got_n, ref_n, empty_bad = [], [], [], [], 0
                for a, hh, mx, z, norm in tail_ref:
                    if z == 0.0:
                        empty_bad += int(pm[a, hh, 1] != 0.0)
                        continue
                    got_m.append(pm[a, hh, 0])
                    ref_m.append(mx)
                    got_n.append(po[a, hh] / pm[a, hh, 1])
                    ref_n.append(norm)
                ok_m, msg_m = close(got_m, ref_m)
                ok_n, msg_n = close(np.array(got_n), np.array(ref_n))
                return all_of((ok_m, f"tail m {msg_m}"), (ok_n, f"tail o/z {msg_n}"),
                              (empty_bad == 0, f"{empty_bad} empty tails with z != 0"),
                              (lambda c: (c[0], f"merged {c[1]}"))(close(get(d, "out.bin", np.float32), out)))
            run_case(case, "attn_tail", m, b, words, inputs, check)


def attn_prefill_cases(m, tag):
    h, g, dim = m.n_head, m.n_kv, m.head_dim
    r = h // g
    scale = 1.0 / np.sqrt(dim)
    cap = 1024
    for pos0 in (0, 512):
        for n in (1, 7, 33, 512):
            case = f"{tag}_attn_prefill_n{n}_pos{pos0}"
            rng = rng_for(case)
            q = rng.standard_normal((n, h, dim), dtype=np.float32)
            k = kv_halves(rng, (g, cap, dim))
            v = kv_halves(rng, (g, cap, dim))
            k[:, pos0 + n:] = JUNK
            v[:, pos0 + n:] = JUNK
            k64, v64 = k.astype(np.float64), v.astype(np.float64)
            out = np.zeros((n, h, dim))
            for hh in range(h):
                kv = hh // r
                s = scale * np.einsum("id,jd->ij", q[:, hh].astype(np.float64), k64[kv, :pos0 + n])
                mask = np.arange(pos0 + n)[None, :] <= (pos0 + np.arange(n))[:, None]
                s = np.where(mask, s, -np.inf)
                w = np.exp(s - s.max(-1, keepdims=True))
                out[:, hh] = (w / w.sum(-1, keepdims=True)) @ v64[kv, :pos0 + n]
            run_case(case, "attn_prefill", m, 1, [n, pos0, cap], {"q.bin": q, "k.bin": k, "v.bin": v},
                     lambda d, out=out: close(get(d, "out.bin", np.float32), out))


# ---- matmul_pre.metal ----

def mm_pre_cases(m, tag):
    vocab = m.n_vocab
    picks = [("blk.0.attn_q.weight", 2, 0, None), ("blk.2.ffn_down.weight", 2, 0, None),
             ("blk.0.ffn_down.weight", 3, 0, None),
             ("token_embd.weight", 14, 0, 4096), ("token_embd.weight", 14, vocab - 4096, 4096)]
    for name, ty, row0, n_out in picks:
        t = m.tensors[name]
        assert int(t.tensor_type) == ty, f"{name} is type {int(t.tensor_type)}, expected {ty}"
        rows = slice(row0, row0 + n_out) if n_out else slice(None)
        w = m.weight(name, rows).astype(np.float64)
        short = f"{name.replace('.weight', '').replace('.', '_')}_r{row0}"
        for n in (1, 7, 8, 33, 512):
            case = f"{tag}_mul_mm_pre_{short}_n{n}"
            x = rng_for(case).standard_normal((n, int(t.shape[0])), dtype=np.float32)
            ref = x.astype(np.float64) @ w.T
            run_case(case, "mul_mm_pre", m, 1, tensor_words(t, row0, n_out) + [n], {"x.bin": x},
                     lambda d, ref=ref: close(get(d, "out.bin", np.float32), ref))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: kernel_cases.py MODEL_1B MODEL_3B")
    if not os.access(RUN, os.X_OK):
        sys.exit(f"missing {RUN}: run blood build gate0.main --release -o gate0_run")
    shutil.rmtree(FIX, ignore_errors=True)
    os.makedirs(FIX)
    for tag, path in (("1b", sys.argv[1]), ("3b", sys.argv[2])):
        m = Model(path)
        m.path = os.path.abspath(path)
        ffn = int(m.tensors["blk.0.ffn_gate.weight"].shape[1])
        embed_cases(m, tag)
        rms_norm_cases(m, tag)
        rope_q_cases(m, tag)
        kv_store_cases(m, tag)
        pair_cases(m, tag, "swiglu", ffn)
        pair_cases(m, tag, "add", m.n_embd)
        argmax_cases(m, tag)
        attn_tail_cases(m, tag)
        attn_prefill_cases(m, tag)
        mm_pre_cases(m, tag)
    failed = results.count(False)
    print(f"kernel_cases: {len(results) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
