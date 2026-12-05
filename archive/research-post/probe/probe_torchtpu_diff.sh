#!/bin/bash
# CPU-only probe: what changed between two torch-tpu wheels, for the claims the post makes.
# Downloads both cp313 wheels from PyPI into .cache/ (gitignored), checks their sha256 against
# PyPI, unpacks them and writes a summary to results/probe/torchtpu030/.
#   bash scripts/probe_torchtpu_diff.sh [OLD=0.2.0] [NEW=0.3.0]
set -eu
cd "$(dirname "$0")/.."
OLD=${1:-0.2.0}; NEW=${2:-0.3.0}
C=$PWD/.cache; OUT=$PWD/results/probe/torchtpu030
mkdir -p "$OUT"
for v in $OLD $NEW; do
  mkdir -p "$C/wheels/$v" "$C/src/$v"
  read -r url sha < <(curl -s "https://pypi.org/pypi/torch-tpu/$v/json" | python3 -I -c \
    "import json,sys;u=[u for u in json.load(sys.stdin)['urls'] if '-cp313-cp313-' in u['filename']][0];print(u['url'],u['digests']['sha256'])")
  whl="$C/wheels/$v/$(basename "$url")"
  [ -f "$whl" ] || curl -sSL -o "$whl" "$url"
  echo "$sha  $whl" | sha256sum -c --quiet
  [ -d "$C/src/$v/torch_tpu" ] || (cd "$C/src/$v" && unzip -q "$whl")
done
A=$C/src/$OLD/torch_tpu; B=$C/src/$NEW/torch_tpu
{
  echo "# torch-tpu $OLD -> $NEW, cp313 wheels from PyPI (sha256 checked)"
  echo; echo "## bundled XLA commit"
  echo "$OLD $(cat "$A/include/XLA_COMMIT")"; echo "$NEW $(cat "$B/include/XLA_COMMIT")"
  echo; echo "## Python files added or removed (excluding empty __init__.py)"
  diff -rq -x '*.so' -x '__init__.py' "$A" "$B" | grep '^Only' | sed "s#$C/src/##" || true
  echo; echo "## Python files changed: lines differing"
  diff -rq -x '*.so' "$A" "$B" | grep '^Files' | awk '{print $2}' | while read -r f; do
    r=${f#"$A"/}; echo "$(diff "$A/$r" "$B/$r" | grep -c '^[<>]') $r"; done | sort -rn
  echo; echo "## claims the post makes, checked in the sources"
  echo "- splash autograd.Function has setup_context (issue #7278):"
  for v in $OLD $NEW; do echo "  $v: $(grep -c 'def setup_context' "$C/src/$v/torch_tpu/_internal/ops/splash_attention.py")"; done
  echo "- SingleTraceTrainer gradient path for plain tensors is func.grad_and_value:"
  for v in $OLD $NEW; do echo "  $v: $(grep -c 'func.grad_and_value' "$C/src/$v/torch_tpu/_internal/optimizers/single_trace_trainer.py")"; done
  echo "- SingleTraceTrainer handles tensor subclasses (SimpleFSDP):"
  for v in $OLD $NEW; do echo "  $v: $(grep -c '_unwrap_subclass' "$C/src/$v/torch_tpu/_internal/optimizers/single_trace_trainer.py")"; done
  echo "- Python mentions of 'gelu' outside tests:"
  for v in $OLD $NEW; do echo "  $v: $(grep -rl --include='*.py' -i 'gelu' "$C/src/$v/torch_tpu" | grep -vc test || true)"; done
  echo "- 'Kiln' strings in the torch 2.14 glue library (FlashAttention moved to Kiln in $NEW):"
  for v in $OLD $NEW; do echo "  $v: $(strings -n 8 "$C/src/$v/torch_tpu/csrc/common/glue_2_14_0/libpywrap_2_14_0_common.so" | grep -ci kiln)"; done
  echo "- allow_excess_precision Python wrapper unchanged:"
  echo "  precision.py differing lines: $(diff "$A/_internal/precision/precision.py" "$B/_internal/precision/precision.py" | grep -c '^[<>]')"
} > "$OUT/wheel_diff.txt"

# How the 0.2.0 trainer lowered SDPA in the small GPT (seq 256): XLA ops or a Pallas custom call.
D=results/raw/2026-12-01-v5e/dumps_investigate/gpt_trainer
if [ -d "$D" ]; then
  f=$(ls -S "$D"/*after_optimizations*.txt | head -1)
  {
    echo "# $OLD trainer GPT step (seq 256), $(basename "$f")"
    echo "## custom_call targets"; grep -o 'custom_call_target="[^"]*"' "$f" | sort | uniq -c
    echo "## ops tied to SDPA in metadata"; grep -o 'op_name="[^"]*scaled_dot[^"]*"' "$f" | sort | uniq -c
  } > "$OUT/sdpa_lowering_020_seq256.txt"
fi
echo "wrote $OUT"
