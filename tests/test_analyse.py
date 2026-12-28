import pytest

from analyse import (TRACES, compare_retrievers, compare_shared_questions, describe, documents_per_search, family_ranges,
                     overlap_shares)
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


def test_overlap_shares_split_seen_documents_across_groups():
    def band(similarity, seen, rule="r"):
        return {"query_set": "s", "retriever": "x", "family": "f", "model": "m", "word_rule": rule, "similarity": similarity,
                "documents_already_seen": seen}

    names = ["below 0.25", "0.25 to 0.5", "0.5 to 0.75", "0.75 or above"]
    rows = overlap_shares([band(n, d) for n, d in zip(names, [1, 2, 3, 4])] + [band(n, d, "q") for n, d in zip(names, [3, 1, 0, 0])])
    assert [r["word_rule"] for r in rows] == ["r", "q"]
    assert [rows[0][n] for n in names] == [0.1, 0.2, 0.3, 0.4]
    assert rows[0]["documents_already_seen"] == 10
    assert [r["share_at_0.5_or_above"] for r in rows] == [pytest.approx(0.7), 0]


def test_shared_questions_leave_out_questions_seen_on_one_side_only():
    # counts are (later, repeats, documents, documents seen, new queries, queries with nothing new)
    before = [("q1", (4, 1, 6, 3, 3, 1)), ("q2", (2, 0, 4, 1, 2, 0)), ("only before", (90, 0, 9, 9, 9, 9))]
    after = [("q2", (1, 0, 2, 1, 1, 0)), ("q1", (2, 0, 8, 1, 2, 1)), ("only after", (50, 0, 5, 0, 5, 0))]
    r = compare_shared_questions(before, after)
    assert r["shared_questions"] == 2
    assert (r["follow_up_searches_from"], r["follow_up_searches_to"]) == (6, 3)
    assert (r["follow_ups_per_session_from"], r["follow_ups_per_session_to"]) == (3, 1.5)
    assert (r["seen_document_rate_from"], r["seen_document_rate_to"]) == (0.4, 0.2)
    assert r["seen_document_rate_change"] == pytest.approx(-0.2)
    assert (r["zero_new_document_rate_from"], r["zero_new_document_rate_to"]) == (pytest.approx(1 / 5), pytest.approx(1 / 3))
