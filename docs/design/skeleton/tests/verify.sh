#!/usr/bin/env bash
# Frozen. Run from the repo root: bash tests/verify.sh g0|m1|m2|m3|m4|m5|m6
# Raw output goes to verify-output/. The last line is PASS or FAIL.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.blood/bin:$PATH"
M1=models/l32-1b-q4_0.gguf
M3=models/l32-3b-q4_0.gguf
LC=bench/baseline/llama-b13707
run() { printf '\n$ %s\n' "$*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
py() { run bash tests/py.sh "$@"; }
same() { printf '\n$ %s  (compare with %s)\n' "$1" "$2"; bash -c "$1" | diff - "$2" || { echo "FAILED: $1"; exit 1; }; }

base() {
  run shasum -a 256 -c docs/FROZEN.sha256
  run blood check
  run blood test src
  run blood build bcpp.main --release -o blood_cpp
  run blood build gate0.main --release -o gate0_run
  run ./blood_cpp selfcheck
}
g0() { base; py gate0/check.py "$M3"; }
m1() {
  base
  same "./blood_cpp info $M1" tests/expected/info_1b.txt
  same "./blood_cpp info $M3" tests/expected/info_3b.txt
}
m2() {
  m1
  py tests/ref_tokenizer.py "$M1" "$LC/llama-tokenize" tests/prompts/tokenizer.json
  py tests/check_tokenizer.py "$M1" "$LC/llama-tokenize" ./blood_cpp tests/prompts/tokenizer.json
}
m3() { m2; py tests/kernel_cases.py "$M1" "$M3"; }
m4() {
  m3
  py tests/check_logits.py "$M1" "$M3"
  py tests/check_greedy.py "$M1" tests/expected/greedy_1b.json
  py tests/check_greedy.py "$M3" tests/expected/greedy_3b.json
}
m5() { m4; py tests/check_agents.py "$M3" tests/expected/agents_3b.json; }
m6() { m5; run blood lint; py bench/run_bench.py --quick; }

stage="${1:-}"
case "$stage" in g0|m1|m2|m3|m4|m5|m6) ;; *) echo "usage: bash tests/verify.sh g0|m1|m2|m3|m4|m5|m6"; exit 2 ;; esac
mkdir -p verify-output
log="verify-output/$stage-$(date -u +%Y%m%dT%H%M%SZ).log"
( "$stage" ) 2>&1 | tee "$log"
if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo PASS | tee -a "$log"; else echo FAIL | tee -a "$log"; exit 1; fi
