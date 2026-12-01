#!/bin/bash
# Light and dark figure sets in docs/figures (needs matplotlib; fonts in docs/fonts).
set -eu
cd "$(dirname "$0")/.."
python analysis/plots.py
PLOTS_THEME=brand_dark PLOTS_SUFFIX=-dark python analysis/plots.py
