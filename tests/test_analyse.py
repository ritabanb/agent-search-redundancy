import pytest

from analyse import TRACES, compare_retrievers, describe, documents_per_search, family_ranges
from load import Session


def row(retriever, reranked, k, rate, family="f", model="m", query_set="s"):
    return {"query_set": query_set, "retriever": retriever, "family": family, "model": model, "reranked": reranked,
            "documents_requested": k, "sessions": 10, "repeated_query_rate": rate, "seen_document_rate": rate,
            "zero_new_document_rate": rate}


def test_collection_name_gives_depth_and_reranking():
    d = describe(TRACES / "hotpotqa-test" / "BM25_k100_electra_k5" / "gpt_oss" / "gpt-oss-20b")
    assert (d["query_set"], d["family"], d["reranked"], d["documents_requested"]) == ("hotpotqa-test", "gpt_oss", "yes", 5)
    assert describe(TRACES / "s" / "BM25_k10" / "f" / "m")["reranked"] == "no"


def test_family_ranges_keep_families_apart():
    rows = [row("BM25_k3", "no", 3, 0.1), row("BM25_k5", "no", 5, 0.4), row("BM25_k3", "no", 3, 0.9, family="g")]
    got = [(r["family"], r["collections"], r["lowest"], r["highest"]) for r in family_ranges(rows, ["seen_document_rate"])]
    assert got == [("f", 2, 0.1, 0.4), ("g", 1, 0.9, 0.9)]


def test_retrievers_are_compared_only_where_everything_else_matches():
    rows = [
        row("BM25_k3", "no", 3, 0.5), row("BM25_k100_electra_k3", "yes", 3, 0.2), row("BM25_k10", "no", 10, 0.6),
        row("BM25_k3", "no", 3, 0.7, model="other"),  # has no partner
        row("BM25_k100_electra_k3", "yes", 3, 0.7, query_set="other"),  # has no partner
    ]
    got = [(r["change"], r["from"], r["to"], r["seen_document_rate_change"]) for r in compare_retrievers(rows)]
    assert got == [("re-ranking added", "BM25_k3", "BM25_k100_electra_k3", pytest.approx(-0.3)),
                   ("3 to 10 documents", "BM25_k3", "BM25_k10", pytest.approx(0.1))]


def test_documents_per_search_counts_every_search_with_matched_documents():
    sessions = [Session("a", ["x", "y"], [("1", "2", "3"), ()]), Session("b", ["x"], None)]
    assert documents_per_search(sessions) == {
        "documents_per_search_mean": 1.5, "documents_per_search_min": 0, "documents_per_search_max": 3}
