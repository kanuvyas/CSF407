#!/usr/bin/env bash
# Reproduces the results used in REPORT.md. CPU only.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p results
python3 src/run_lab.py                  # writes results/run_output.txt and the figures
python3 -m pytest -v tests | tee results/pytest.txt
