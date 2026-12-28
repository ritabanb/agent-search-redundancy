from load import load_collection, normalise


def test_normalise_lowercases_trims_and_collapses_whitespace():
    assert normalise("  Who  Wrote\tthis ") == "who wrote this"


def test_queries_and_documents_are_grouped_by_session_in_order(collection):
    folder = collection(
        [("q1", 0, "A b"), ("q1", 1, "c"), ("q2", 0, "d")],
        [("q1", 0, 11, 1), ("q1", 0, 12, 2), ("q1", 1, 13, 1), ("q2", 0, 14, 1)],
    )
    sessions, checks = load_collection(folder)
    assert [(s.queries, s.docs) for s in sessions] == [
        (["a b", "c"], [("11", "12"), ("13",)]),
        (["d"], [("14",)]),
    ]
    assert checks["traces"] == 2
    assert checks["queries_in_file"] == 3


def test_question_run_twice_gives_two_sessions(collection):
    folder = collection(
        [("q1", 0, "a"), ("q2", 0, "b"), ("q1", 0, "a"), ("q1", 1, "c")],
        [("q1", 0, 1, 1), ("q2", 0, 2, 1), ("q1", 0, 3, 1), ("q1", 1, 4, 1)],
    )
    sessions, checks = load_collection(folder)
    assert [s.queries for s in sessions] == [["a"], ["b"], ["a", "c"]]
    assert [s.docs for s in sessions] == [[("1",)], [("2",)], [("3",), ("4",)]]
    assert checks["questions_searched_in_two_runs"] == 1


def test_question_run_twice_in_a_row_gives_two_sessions(collection):
    folder = collection([("q1", 0, "a"), ("q1", 0, "a")], [("q1", 0, 1, 1), ("q1", 0, 1, 1)])
    sessions, checks = load_collection(folder)
    assert [s.docs for s in sessions] == [[("1",)], [("1",)]]
    assert checks["questions_searched_in_two_runs"] == 1


def test_empty_queries_are_removed_and_counted(collection):
    folder = collection([("q1", 0, ""), ("q1", 1, "a"), ("q2", 0, " ")], [("q1", 1, 5, 1)])
    sessions, checks = load_collection(folder)
    assert [(s.queries, s.docs) for s in sessions] == [(["a"], [("5",)])]
    assert checks["empty_queries"] == 2
    assert checks["empty_queries_with_documents"] == 0
    assert checks["sessions"] == 1


def test_search_without_documents_keeps_its_place(collection):
    folder = collection([("q1", 0, "a"), ("q1", 1, "b"), ("q1", 2, "c")], [("q1", 0, 1, 1), ("q1", 2, 2, 1)])
    sessions, checks = load_collection(folder)
    assert sessions[0].docs == [("1",), (), ("2",)]
    assert checks["documents_matched_by"] == "iteration"


def test_mismatched_numbering_is_matched_by_order(collection):
    # queries are numbered 1, 3 and documents 0, 1; in q2 one search has no documents, so it cannot be matched
    folder = collection(
        [("q1", 1, "a"), ("q1", 3, "b"), ("q2", 1, "c"), ("q2", 2, "d")],
        [("q1", 0, 1, 1), ("q1", 1, 2, 1), ("q2", 0, 3, 1)],
    )
    sessions, checks = load_collection(folder)
    assert checks["documents_matched_by"] == "order"
    assert sessions[0].docs == [("1",), ("2",)]
    assert sessions[1].docs is None
    assert checks["sessions_without_matched_documents"] == 1


def test_repeated_queries_with_different_documents_are_reported(collection):
    folder = collection(
        [("q1", 0, "a"), ("q1", 1, "A "), ("q2", 0, "b"), ("q2", 1, "b")],
        [("q1", 0, 1, 1), ("q1", 1, 1, 1), ("q2", 0, 1, 1), ("q2", 1, 2, 1)],
    )
    _, checks = load_collection(folder)
    assert checks["repeats_checked"] == 2
    assert checks["repeats_with_different_documents"] == 1


def test_question_with_two_traces_but_one_search_run_is_one_session(collection):
    folder = collection([("q1", 0, "a")], [("q1", 0, 1, 1)])
    (folder / "answers.tsv").write_text("qid\tanswer\nq1\tx\nq1\ty\nq2\tz\n")
    sessions, checks = load_collection(folder)
    assert len(sessions) == 1
    assert checks["traces"] == 3
    assert checks["questions_with_two_traces"] == 1
    assert checks["questions_searched_in_two_runs"] == 0
