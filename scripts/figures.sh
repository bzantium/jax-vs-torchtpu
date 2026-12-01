#!/bin/bash
# Light and dark figures in docs/figures, drawn with plotkit (a uv dependency, see pyproject.toml).
set -eu
cd "$(dirname "$0")/.."
uv run python analysis/plots.py
