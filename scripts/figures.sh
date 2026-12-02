#!/bin/bash
# Light and dark figures in docs/figures, drawn with plotkit (a uv dependency, see pyproject.toml).
#   bash scripts/figures.sh [results/raw/RUN]
# With a run directory that has the E6 block profiles (bench/trace_*), the block timeline
# (results/timeline_block.json) is rebuilt from them first; without one, the committed file is used.
set -eu
cd "$(dirname "$0")/.."
if [ $# -ge 1 ] && ls "$1"/bench/trace_* >/dev/null 2>&1; then
  uv run python analysis/timeline.py "$1/bench"
fi
uv run python analysis/plots.py
uv run python analysis/diagrams.py     # program_boundaries, fuse_split
uv run python analysis/animations.py   # program_boundaries_anim
uv run python analysis/cover.py        # cover candidates and cover.png
