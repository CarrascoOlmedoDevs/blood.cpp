"""Reference Llama-3 tokenizer, written the way src/tokenizer.blood must work. Frozen.

Verified on 2026-12-25: token IDs identical to llama-tokenize b13707 on all 20 prompts in
tests/prompts/tokenizer.json. It needs no merge list: in this vocabulary a lower token ID is
always an earlier merge (checked on all 280,147 merges), so the ID is the merge rank.

Usage: ref_tokenizer.py MODEL LLAMA_TOKENIZE PROMPTS_JSON
"""
import json
import os
import subprocess
import sys
import tempfile
import unicodedata

from gguf import GGUFReader

SPACE = {*range(9, 14), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000}
is_l = lambda c: unicodedata.category(c)[0] == "L"
is_n = lambda c: unicodedata.category(c)[0] == "N"
is_s = lambda c: ord(c) in SPACE
is_other = lambda c: not (is_l(c) or is_n(c) or is_s(c))


def split(s):
    """The llama-bpe pre-tokenizer. The rules are tried in this order at each position."""
    i, n, out = 0, len(s), []
    while i < n:
        st, c = i, s[i]
        if c == "'":  # 1. contractions, any case
            for size, words in ((2, ("re", "ve", "ll")), (1, ("s", "t", "m", "d"))):
                if s[i + 1 : i + 1 + size].lower() in words:
                    i += 1 + size
                    break
            if i > st:
                out.append(s[st:i])
                continue
        j = i + 1 if c not in "\r\n" and not is_l(c) and not is_n(c) else i
        if j < n and is_l(s[j]):  # 2. letters, with one optional leading symbol or space
            while j < n and is_l(s[j]):
                j += 1
            i = j
        elif is_n(c):  # 3. one to three digits
            while i < n and i - st < 3 and is_n(s[i]):
                i += 1
        else:
            j = i + 1 if c == " " else i
            if j < n and is_other(s[j]):  # 4. symbols, optional leading space, trailing newlines
                while j < n and is_other(s[j]):
                    j += 1
                while j < n and s[j] in "\r\n":
                    j += 1
                i = j
            else:  # 5. whitespace: through the last newline, else leave one space for the next word
                while j < n and is_s(s[j]):
                    j += 1
                last_nl = max((k for k in range(i, j) if s[k] in "\r\n"), default=-1)
                i = last_nl + 1 if last_nl >= 0 else (j - 1 if j < n and j - i > 1 else j)
        out.append(s[st:i])
    return out


class Tokenizer:
    def __init__(self, path):
        fields = GGUFReader(path).fields
        toks, types = fields["tokenizer.ggml.tokens"], fields["tokenizer.ggml.token_type"]
        text = [bytes(toks.parts[i]).decode() for i in toks.data]
        kind = [int(types.parts[i][0]) for i in types.data]
        plain = [*range(33, 127), *range(161, 173), *range(174, 256)]  # GPT-2 byte alphabet
        rest = [b for b in range(256) if b not in plain]
        to_byte = {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(rest)}
        self.rank = {bytes(to_byte[c] for c in t): i for i, t in enumerate(text) if kind[i] == 1}
        self.special = sorted(((t, i) for i, t in enumerate(text) if kind[i] == 3), key=lambda x: -len(x[0]))
        self.bos = fields["tokenizer.ggml.bos_token_id"].contents()

    def bpe(self, word):
        if word in self.rank:
            return [self.rank[word]]
        parts = [word[i : i + 1] for i in range(len(word))]
        while len(parts) > 1:
            best, at = min((self.rank.get(parts[i] + parts[i + 1], 1 << 30), i) for i in range(len(parts) - 1))
            if best == 1 << 30:
                break
            parts[at : at + 2] = [parts[at] + parts[at + 1]]
        return [self.rank[p] for p in parts]

    def encode(self, s, bos=True):
        out, plain, i = [self.bos] if bos else [], "", 0
        flush = lambda t: [x for w in split(t) for x in self.bpe(w.encode())]
        while i < len(s):
            hit = next(((t, k) for t, k in self.special if s.startswith(t, i)), None)
            if hit:
                out += flush(plain) + [hit[1]]
                plain, i = "", i + len(hit[0])
            else:
                plain, i = plain + s[i], i + 1
        return out + flush(plain)


def main():
    tok, bad = Tokenizer(sys.argv[1]), 0
    prompts = json.load(open(sys.argv[3], encoding="utf-8"))
    for p in prompts:
        with tempfile.NamedTemporaryFile("wb", delete=False) as f:
            f.write(p.encode())
        cmd = [sys.argv[2], "-m", sys.argv[1], "-f", f.name, "--ids"]
        want = json.loads(subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()[-1])
        os.unlink(f.name)
        got = tok.encode(p)
        if got != want:
            bad += 1
            print("DIFF", repr(p), "want", want, "got", got)
    print("prompts", len(prompts), "mismatches", bad)
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
