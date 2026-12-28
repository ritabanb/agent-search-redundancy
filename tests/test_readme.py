"""The README table must match results/by_family.csv."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {"gpt-oss": "gpt_oss", "Search-R1": "search_r1", "AutoRefine": "Autorefine"}
COLUMNS = ["repeated_query_rate", "seen_document_rate", "zero_new_document_rate", "shared_cache_hit_rate", "per_session_cache_hit_rate"]


def test_readme_table_matches_results():
    with open(ROOT / "results" / "by_family.csv", newline="") as f:
        rows = {(r["family"], r["metric"]): r for r in csv.DictReader(f)}
    lines = [line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith("| ")]
    table = {cells[0]: cells[1:] for cells in ([c.strip() for c in line.strip("|").split("|")] for line in lines)}
    for label, family in FAMILIES.items():
        want = [rows[family, COLUMNS[0]]["collections"]]
        want += [f"{100 * float(rows[family, m]['lowest']):.1f} to {100 * float(rows[family, m]['highest']):.1f}%" for m in COLUMNS]
        assert table[label] == want
