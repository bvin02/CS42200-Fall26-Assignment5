#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
A5_PYTHON_BIN="${A5_PYTHON_BIN:-.venv/bin/python}"
"$A5_PYTHON_BIN" -m unittest discover -s tests -v
if [[ "${1:-}" == "--collect" ]]; then
  "$A5_PYTHON_BIN" benchmark.py --output results
elif [[ -n "${1:-}" ]]; then
  echo "Usage: ./run.sh [--collect]" >&2
  exit 2
fi
"$A5_PYTHON_BIN" analyze.py --output results
"$A5_PYTHON_BIN" render_report.py --output results
"$A5_PYTHON_BIN" audit_results.py
