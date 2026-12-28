"""Recompute the seen-document rate for one collection in SQL, sharing no code with load.py or metrics.py.

A returned document counts as seen if its first appearance in the session was at an earlier search.
"""

import csv
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = ("msmarco-dev", "BM25_k3", "search_r1", "Qwen-7B")  # the largest with one run per question and matching numbering

SQL = """
WITH later AS (
    SELECT q.qid, q.iteration FROM q
    WHERE q.iteration > (SELECT MIN(iteration) FROM q AS f WHERE f.qid = q.qid)
      AND NOT EXISTS (SELECT 1 FROM q AS e WHERE e.qid = q.qid AND e.iteration < q.iteration AND e.text = q.text)
), first AS (
    SELECT qid, docid, MIN(iteration) AS iteration FROM d GROUP BY qid, docid
)
SELECT COUNT(*), SUM(first.iteration < d.iteration)
FROM d JOIN later USING (qid, iteration) JOIN first ON first.qid = d.qid AND first.docid = d.docid
"""


def main():
    csv.field_size_limit(10**9)
    folder = ROOT.joinpath("data", "asq", "traces", *NAME)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE q (qid TEXT, iteration INTEGER, text TEXT)")
    db.execute("CREATE TABLE d (qid TEXT, iteration INTEGER, docid TEXT, rank INTEGER)")
    for table, file in [("q", "iter_queries.tsv"), ("d", "retrieved_docs.tsv")]:
        with open(folder / file, encoding="utf8", newline="") as f:
            rows = list(csv.reader(f, delimiter="\t"))[1:]
        if table == "q":
            rows = [(q, i, re.sub(r"\s+", " ", t).strip().lower()) for q, i, t in rows]
        db.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)
    db.execute("CREATE INDEX qi ON q (qid, iteration)")
    db.execute("CREATE INDEX di ON d (qid, iteration)")
    counted, seen = db.execute(SQL).fetchone()

    with open(ROOT / "results" / "by_collection.csv", newline="") as f:
        main_row = next(r for r in csv.DictReader(f) if (r["query_set"], r["retriever"], r["family"], r["model"]) == NAME)
    expected = int(main_row["documents_counted"]), int(main_row["documents_already_seen"])
    match = (counted, seen) == expected
    with open(ROOT / "results" / "independent_check.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["collection", "method", "documents_counted", "documents_already_seen", "seen_document_rate"])
        out.writerow(["/".join(NAME), "main analysis", *expected, f"{expected[1] / expected[0]:.4f}"])
        out.writerow(["/".join(NAME), "SQL", counted, seen, f"{seen / counted:.4f}"])
    print("independent check:", "match" if match else "MISMATCH", (counted, seen), expected)
    sys.exit(0 if match else 1)


if __name__ == "__main__":
    main()
