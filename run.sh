#!/bin/sh
# Download ASQ, rebuild everything in results/ and figures/, then run the tests.
# The tests come last because one of them compares the README with results/.
set -e
cd "$(dirname "$0")"
python scripts/download.py
python src/analyse.py
python src/independent_check.py
python src/figures.py
python -m pytest -q
