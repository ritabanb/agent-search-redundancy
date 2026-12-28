import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def collection(tmp_path):
    """Write a small collection. queries: (qid, iteration, text); docs: (qid, iteration, docid, rank)."""

    def write(queries, docs):
        for name, header, rows in [
            ("iter_queries", ["qid", "iteration", "llm_query"], queries),
            ("retrieved_docs", ["qid", "iteration", "docid", "rank"], docs),
            ("answers", ["qid", "answer"], [(q, "x") for q in dict.fromkeys(r[0] for r in queries)]),
        ]:
            lines = ["\t".join(map(str, r)) for r in [header, *rows]]
            (tmp_path / f"{name}.tsv").write_text("\n".join(lines) + "\n")
        return tmp_path

    return write
