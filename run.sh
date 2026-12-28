#!/bin/sh
# Download ASQ, run the tests, and rebuild everything in results/ and figures/.
set -e
cd "$(dirname "$0")"
python scripts/download.py
python -m pytest -q
python src/analyse.py
python src/independent_check.py
python src/figures.py
