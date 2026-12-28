"""Read one ASQ collection into sessions. A session is one agent run on one question."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass

csv.field_size_limit(10**9)


@dataclass
class Session:
    qid: str
    queries: list  # normalised text of each search, in order
    docs: list | None  # document ids returned by each search, or None if they cannot be matched


def normalise(text):
    return " ".join(text.lower().split())


def read_tsv(path):
    with open(path, encoding="utf8", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        yield from rows


def read_runs(rows):
    """Group consecutive rows of (qid, position, value) into runs: [(qid, [(position, value), ...]), ...].

    A new run starts when the question changes, or when the position fails to increase,
    which happens when the same question is run twice.
    """
    runs = []
    for qid, position, value in rows:
        if not runs or runs[-1][0] != qid or position <= runs[-1][1][-1][0]:
            runs.append((qid, []))
        runs[-1][1].append((position, value))
    return runs


def load_collection(folder):
    """Return (sessions with at least one query, counts describing the files)."""
    query_runs = read_runs((q, int(i), normalise(text)) for q, i, text in read_tsv(folder / "iter_queries.tsv"))
    doc_runs = read_runs((q, (int(i), int(rank)), doc) for q, i, doc, rank in read_tsv(folder / "retrieved_docs.tsv"))

    docs_of = defaultdict(list)  # qid -> one {iteration: [docid, ...]} per run
    for qid, rows in doc_runs:
        lists = defaultdict(list)
        for (iteration, _), doc in rows:
            lists[iteration].append(doc)
        docs_of[qid].append(lists)

    runs_per_question = Counter(qid for qid, _ in query_runs)
    for qid, n in runs_per_question.items():
        if len(docs_of[qid]) > n or (n > 1 and len(docs_of[qid]) != n):
            raise ValueError(f"{folder}: a question has {n} query runs and {len(docs_of[qid])} document runs")

    paired, seen_runs = [], Counter()
    for qid, rows in query_runs:
        lists = docs_of[qid][seen_runs[qid]] if docs_of[qid] else {}
        seen_runs[qid] += 1
        paired.append((qid, rows, lists))

    # Some collections number iterations differently in the two files. There, documents can only be
    # matched by order, and only in sessions where every query has a document list.
    same_numbering = all(lists.keys() <= {i for i, _ in rows} for _, rows, lists in paired)

    sessions, empty, empty_with_docs = [], 0, 0
    for qid, rows, lists in paired:
        empty += sum(not text for _, text in rows)
        empty_with_docs += sum(not text and i in lists for i, text in rows)
        rows = [(i, text) for i, text in rows if text]
        if not rows:
            continue
        if same_numbering:
            docs = [tuple(lists.get(i, ())) for i, _ in rows]
        elif len(lists) == len(rows):
            docs = [tuple(lists[i]) for i in sorted(lists)]
        else:
            docs = None
        sessions.append(Session(qid, [text for _, text in rows], docs))

    traces = Counter(qid for qid, _ in read_tsv(folder / "answers.tsv"))
    checked, different = compare_repeats(sessions)
    return sessions, {
        "traces": sum(traces.values()),
        "queries_in_file": sum(len(rows) for _, rows in query_runs),
        "empty_queries": empty,
        "empty_queries_with_documents": empty_with_docs,
        "sessions": len(sessions),
        "questions_with_two_traces": sum(n > 1 for n in traces.values()),
        "questions_searched_in_two_runs": sum(n > 1 for n in runs_per_question.values()),
        "documents_matched_by": "iteration" if same_numbering else "order",
        "sessions_without_matched_documents": sum(s.docs is None for s in sessions),
        "repeats_checked": checked,
        "repeats_with_different_documents": different,
    }


def compare_repeats(sessions):
    """Identical queries in one session should return the same documents in the same order."""
    checked = different = 0
    for s in sessions:
        first = {}
        for query, docs in zip(s.queries, s.docs or ()):
            if query in first:
                checked += 1
                different += docs != first[query]
            else:
                first[query] = docs
    return checked, different
