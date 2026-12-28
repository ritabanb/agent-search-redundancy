import numpy as np
import pytest

from load import Session
from metrics import (later_searches, new_documents_by_step, plain_words, rates_by_similarity, rates_with_intervals, session_counts,
                     spaced_words, word_similarity)

# Search 2 rewords search 1 and brings back b again plus a new document c.
# Search 3 repeats search 1 exactly. Search 4 shares no words with the others but still brings back a.
WORKED = Session("q", ["red fox", "red fox jumps", "red fox", "blue whale song"],
                 [("a", "b"), ("b", "c"), ("a", "b"), ("d", "a")])


def test_word_similarity_is_shared_words_over_all_words():
    assert word_similarity("red fox", "red fox jumps") == pytest.approx(2 / 3)
    assert word_similarity("red red fox", "fox red") == 1
    assert word_similarity("red", "blue") == 0


def test_punctuation_is_not_a_difference_unless_splitting_on_spaces():
    assert word_similarity('"red fox"', "red fox?", plain_words) == 1
    assert word_similarity('"red fox"', "red fox?", spaced_words) == 0
    assert word_similarity("?", "!", plain_words) == 0  # no words at all


def test_later_searches_uses_the_chosen_word_rule():
    s = Session("q", ["red fox", '"red" fox'], [("a",), ("b",)])
    assert later_searches(s)[0].similarity == 1
    assert later_searches(s, spaced_words)[0].similarity == pytest.approx(1 / 3)
    assert not later_searches(s)[0].repeat  # still not an exact repeat


def test_first_search_is_not_counted_and_repeats_are_flagged():
    got = later_searches(WORKED)
    assert [(s.step, s.repeat, s.returned, s.new) for s in got] == [(2, False, 2, 1), (3, True, 2, 0), (4, False, 2, 1)]


def test_similarity_uses_the_closest_earlier_query():
    s = Session("q", ["red fox", "blue whale", "blue whale song"], [("a",), ("b",), ("c",)])
    assert [x.similarity for x in later_searches(s)] == [0, pytest.approx(2 / 3)]


def test_rates_on_worked_example():
    rates = rates_with_intervals([session_counts(WORKED)], seed=0)
    assert rates["repeated_query_rate"][0] == pytest.approx(1 / 3)
    assert rates["seen_document_rate"][0] == pytest.approx(2 / 4)  # searches 2 and 4 only
    assert rates["zero_new_document_rate"][0] == 0


def test_zero_new_counts_searches_where_everything_was_seen():
    s = Session("q", ["a", "b", "c"], [("1", "2"), ("2", "1"), ("1", "3")])
    rates = rates_with_intervals([session_counts(s)], seed=0)
    assert rates["zero_new_document_rate"][0] == pytest.approx(1 / 2)
    assert rates["seen_document_rate"][0] == pytest.approx(3 / 4)


def test_search_that_returns_nothing_counts_as_no_new_document():
    s = Session("q", ["a", "b"], [("1",), ()])
    assert rates_with_intervals([session_counts(s)], seed=0)["zero_new_document_rate"][0] == 1


def test_session_without_matched_documents_only_counts_towards_repeats():
    unmatched = Session("q", ["a", "a", "b"], None)
    rates = rates_with_intervals([session_counts(WORKED), session_counts(unmatched)], seed=0)
    assert rates["repeated_query_rate"][0] == pytest.approx(2 / 5)
    assert rates["seen_document_rate"][0] == pytest.approx(2 / 4)


def test_question_run_twice_does_not_carry_documents_across_runs():
    runs = [Session("q", ["a"], [("1",)]), Session("q", ["a", "b"], [("1",), ("2",)])]
    rates = rates_with_intervals([session_counts(r) for r in runs], seed=0)
    assert rates["repeated_query_rate"][0] == 0
    assert rates["seen_document_rate"][0] == 0


def test_interval_resamples_sessions_not_searches():
    # 400 sessions of 50 later searches; in half of them every query is a repeat.
    # Resampling sessions gives a standard error of sqrt(.25 / 400) = 0.025; searches would give 0.0035.
    counts = [(50, 50, 0, 0, 0, 0)] * 200 + [(50, 0, 0, 0, 0, 0)] * 200
    rate, low, high = rates_with_intervals(counts, seed=1)["repeated_query_rate"]
    assert rate == 0.5
    assert high - low == pytest.approx(2 * 1.96 * 0.025, rel=0.15)


def test_new_documents_by_step_includes_repeats_and_hides_rare_steps():
    short = Session("p", ["x", "y"], [("1", "2"), ("3", "4")])
    rows = new_documents_by_step([WORKED, short], min_sessions=2)
    assert rows == [{"step": 2, "sessions": 2, "new_documents": 1.5, "documents_returned": 2.0}]
    all_rows = new_documents_by_step([WORKED, short], min_sessions=1)
    assert [r["new_documents"] for r in all_rows] == [1.5, 0, 1]


def test_similarity_groups_put_boundaries_in_the_upper_group():
    def pair(first, second, docs):
        return Session("q", [first, second], [("a", "b"), docs])

    sessions = [
        pair("p q r s", "p", ("a", "b")),  # 1/4 -> 0.25 to 0.5
        pair("p q", "p", ("a", "c")),  # 1/2 -> 0.5 to 0.75
        pair("p q r s", "p q r", ("c", "d")),  # 3/4 -> 0.75 or above
        pair("p", "q", ("b", "c")),  # 0 -> below 0.25
        pair("p", "p", ("a", "b")),  # exact repeat, left out
    ]
    rows = rates_by_similarity([s for x in sessions for s in later_searches(x)])
    assert [r["share_of_searches"] for r in rows] == [0.25] * 4
    assert [(r["similarity"], r["searches"], r["seen_document_rate"], r["zero_new_document_rate"]) for r in rows] == [
        ("below 0.25", 1, 0.5, 0),
        ("0.25 to 0.5", 1, 1, 1),
        ("0.5 to 0.75", 1, 0.5, 0),
        ("0.75 or above", 1, 0, 0),
    ]


def test_second_search_only_ignores_later_searches_and_repeats():
    # In WORKED the second search returns b (seen) and c (new). Searches 3 and 4 must not count.
    repeat_second = Session("p", ["x", "x", "y"], [("1",), ("1",), ("1",)])
    everything_seen = Session("r", ["x", "y"], [("1", "2"), ("2", "1")])
    single = Session("s", ["x"], [("1",)])
    counts = [session_counts(s, last_step=2) for s in (WORKED, repeat_second, everything_seen, single)]
    rates = rates_with_intervals(counts, seed=0)
    assert rates["seen_document_rate"][0] == pytest.approx(3 / 4)
    assert rates["zero_new_document_rate"][0] == pytest.approx(1 / 2)
    assert rates["repeated_query_rate"][0] == pytest.approx(1 / 3)


def test_similarity_groups_count_documents_already_seen():
    rows = rates_by_similarity(later_searches(WORKED))  # search 2: similarity 2/3, sees b; search 4: similarity 0, sees a
    assert {r["similarity"]: r["documents_already_seen"] for r in rows} == {
        "below 0.25": 1, "0.25 to 0.5": 0, "0.5 to 0.75": 1, "0.75 or above": 0}
