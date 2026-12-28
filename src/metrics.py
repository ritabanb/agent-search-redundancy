"""Metrics 1 to 5. Only searches after a session's first are counted."""

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

RESAMPLES = 1_000
SIMILARITY_GROUPS = [("below 0.25", 0, 0.25), ("0.25 to 0.5", 0.25, 0.5), ("0.5 to 0.75", 0.5, 0.75), ("0.75 or above", 0.75, 2)]


@dataclass
class Search:
    step: int  # 2 for the second search of the session
    repeat: bool  # the normalised query matches an earlier one exactly
    similarity: float | None  # highest similarity to an earlier query, None for repeats
    returned: int | None  # documents returned, None if they could not be matched
    new: int | None  # documents not returned earlier in the session


def plain_words(query):
    """Words with punctuation ignored, so that adding quotes or a question mark is not a change."""
    return set(re.findall(r"\w+", query))


def spaced_words(query):
    """Words split on spaces only. Reported as a check on the choice above."""
    return set(query.split())


def word_similarity(a, b, words=plain_words):
    """Jaccard similarity: words in both queries over words in either."""
    a, b = words(a), words(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def later_searches(session, words=plain_words):
    out, seen = [], set(session.docs[0]) if session.docs else None
    for i in range(1, len(session.queries)):
        query, earlier = session.queries[i], set(session.queries[:i])
        repeat = query in earlier
        returned = new = None
        if session.docs:
            docs = set(session.docs[i])
            returned, new = len(docs), len(docs - seen)
            seen |= docs
        out.append(Search(i + 1, repeat, None if repeat else max(word_similarity(query, e, words) for e in earlier), returned, new))
    return out


def session_counts(session, last_step=None):
    """Counts that metrics 1 to 3 are ratios of, so that whole sessions can be resampled.

    last_step=2 keeps only the second search, which compares agents at the same point in a session.
    """
    later = [s for s in later_searches(session) if last_step is None or s.step <= last_step]
    fresh = [s for s in later if not s.repeat and s.returned is not None]
    returned = sum(s.returned for s in fresh)
    return (len(later), len(later) - sum(not s.repeat for s in later),
            returned, returned - sum(s.new for s in fresh),
            len(fresh), sum(s.new == 0 for s in fresh))


def rates_with_intervals(counts, seed):
    """Metrics 1 to 3 as (rate, low, high), with 95% intervals from resampling whole sessions."""
    counts = np.array(counts, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(counts)
    totals = np.array([rng.multinomial(n, np.full(n, 1 / n)) @ counts for _ in range(RESAMPLES)])
    out = {}
    for i, name in enumerate(["repeated_query_rate", "seen_document_rate", "zero_new_document_rate"]):
        base, part = 2 * i, 2 * i + 1
        drawn = totals[totals[:, base] > 0]
        whole = counts[:, base].sum()
        rate = counts[:, part].sum() / whole if whole else float("nan")
        low, high = np.quantile(drawn[:, part] / drawn[:, base], [0.025, 0.975]) if len(drawn) else (float("nan"),) * 2
        out[name] = (float(rate), float(low), float(high))
    return out


def new_documents_by_step(sessions, min_sessions=500):
    """Average new documents at each step, repeats included, where enough sessions get that far."""
    steps = defaultdict(list)
    for session in sessions:
        if session.docs:
            for s in later_searches(session):
                steps[s.step].append((s.new, s.returned))
    return [
        {"step": step, "sessions": len(rows), "new_documents": sum(n for n, _ in rows) / len(rows),
         "documents_returned": sum(r for _, r in rows) / len(rows)}
        for step, rows in sorted(steps.items()) if len(rows) >= min_sessions
    ]


def rates_by_similarity(searches):
    """Metrics 2 and 3 for non-repeat queries, split by similarity to the closest earlier query."""
    rows = []
    searches = [s for s in searches if not s.repeat and s.returned is not None]
    for name, low, high in SIMILARITY_GROUPS:
        group = [s for s in searches if low <= s.similarity < high]
        returned = sum(s.returned for s in group)
        seen = returned - sum(s.new for s in group)
        rows.append({
            "similarity": name, "searches": len(group), "share_of_searches": len(group) / len(searches),
            "documents_already_seen": seen,
            "seen_document_rate": seen / returned if returned else float("nan"),
            "zero_new_document_rate": sum(s.new == 0 for s in group) / len(group) if group else float("nan"),
        })
    return rows
