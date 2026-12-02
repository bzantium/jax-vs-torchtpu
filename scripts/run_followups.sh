#!/bin/bash
# Every follow-up stage after run_all.sh (docs/plan.md E26, C2, E31-E34). The 0.3.0 tag ran them in this
# set but partly in another order (logs/progress.txt); issue_checks reads the dumps of earlier stages.
#   GIT_SHA=... bash scripts/run_followups.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
for s in investigate attn_precision layout checks gpt_defaults scale compiled_autograd gelu_dump issue_checks h2d nonblocking flashflag samecode; do
  bash scripts/run_$s.sh "${1:?run name}"
done
