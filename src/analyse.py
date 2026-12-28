"""Compute every metric for every collection and write the tables in results/."""

import csv
from itertools import groupby
from pathlib import Path

from cache import interleave, per_session_hit_rate, shared_hit_rate
from load import load_collection
from metrics import (later_searches, new_documents_by_step, plain_words, rates_by_similarity, rates_with_intervals, session_counts,
                     spaced_words)

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "asq" / "traces"
RESULTS = ROOT / "results"

BOOTSTRAP_SEED = 2026
CACHE_SEEDS = range(10)
CACHE_ENTRIES = 1_000
ACTIVE_SESSIONS = 100
MIN_SEARCHES_IN_GROUP = 100  # smaller similarity groups are left out of the family ranges
WORD_RULES = {"ignore punctuation": plain_words, "split on spaces": spaced_words}
LABEL = ("query_set", "retriever", "family", "model")
RATES = ["repeated_query_rate", "seen_document_rate", "zero_new_document_rate"]


def write(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"results/{name}: {len(rows)} rows")


def describe(folder):
    """The four parts of a collection's name, plus what the retriever setting means."""
    query_set, retriever, family, model = folder.relative_to(TRACES).parts
    return {"query_set": query_set, "retriever": retriever, "family": family, "model": model,
            "reranked": "yes" if "electra" in retriever else "no", "documents_requested": int(retriever.rsplit("_k", 1)[1])}


def cache_rates(sessions):
    queries = [s.queries for s in sessions]
    shared = [shared_hit_rate(interleave(queries, ACTIVE_SESSIONS, seed), CACHE_ENTRIES) for seed in CACHE_SEEDS]
    return {"queries": sum(map(len, queries)), "shared_cache_hit_rate": sum(shared) / len(shared),
            "shared_lowest_seed": min(shared), "shared_highest_seed": max(shared),
            "per_session_cache_hit_rate": per_session_hit_rate(queries)}


def documents_per_search(sessions):
    sizes = [len(d) for s in sessions if s.docs for d in s.docs]
    return {"documents_per_search_mean": sum(sizes) / len(sizes), "documents_per_search_min": min(sizes),
            "documents_per_search_max": max(sizes)}


def family_ranges(rows, metrics, extra=()):
    """Lowest and highest value over a family's collections. Families are never pooled."""
    out = []
    key = lambda r: (r["family"], *(r[e] for e in extra))
    order = list(dict.fromkeys(map(key, rows)))
    for group, members in groupby(sorted(rows, key=lambda r: order.index(key(r))), key):
        members = list(members)
        for m in metrics:
            values = [r[m] for r in members]
            out.append({"family": group[0], **dict(zip(extra, group[1:])), "metric": m, "collections": len(values),
                        "lowest": min(values), "highest": max(values)})
    return out


def compare_retrievers(rows):
    """Pairs that differ only in re-ranking, or only in documents requested (3 against 5 or 10)."""
    out = []
    for a in rows:
        for b in rows:
            if any(a[k] != b[k] for k in ("query_set", "family", "model")):
                continue
            same_depth = a["documents_requested"] == b["documents_requested"]
            if same_depth and (a["reranked"], b["reranked"]) == ("no", "yes"):
                change = "re-ranking added"
            elif a["reranked"] == b["reranked"] and a["documents_requested"] == 3 and not same_depth:
                change = f"3 to {b['documents_requested']} documents"
            else:
                continue
            row = {"change": change, **{k: a[k] for k in ("query_set", "family", "model")},
                   "from": a["retriever"], "to": b["retriever"], "sessions_from": a["sessions"], "sessions_to": b["sessions"]}
            for m in RATES:
                row |= {f"{m}_from": a[m], f"{m}_to": b[m], f"{m}_change": b[m] - a[m]}
            out.append(row)
    return sorted(out, key=lambda r: r["change"], reverse=True)


def overlap_shares(rows):
    """Of all already-seen documents in a collection, the share returned in each similarity group."""
    out = []
    for group, members in groupby(rows, lambda r: [r[k] for k in (*LABEL, "word_rule")]):
        seen = {r["similarity"]: r["documents_already_seen"] for r in members}
        total = sum(seen.values())
        shares = {name: n / total for name, n in seen.items()}
        out.append({**dict(zip((*LABEL, "word_rule"), group)), "documents_already_seen": total, **shares,
                    "share_at_0.5_or_above": shares["0.5 to 0.75"] + shares["0.75 or above"]})
    return out


def compare_shared_questions(before, after):
    """Compare two collections on the questions where both have a session with at least one search.

    before, after: [(question id, session_counts), ...]
    """
    shared = {q for q, _ in before} & {q for q, _ in after}
    row = {"shared_questions": len(shared)}
    for side, sessions in (("from", before), ("to", after)):
        kept = [counts for q, counts in sessions if q in shared]
        later, _, documents, seen, queries, nothing_new = map(sum, zip(*kept))
        row |= {f"follow_up_searches_{side}": later, f"follow_ups_per_session_{side}": later / len(kept),
                f"seen_document_rate_{side}": seen / documents, f"zero_new_document_rate_{side}": nothing_new / queries}
    for m in RATES[1:]:
        row[f"{m}_change"] = row[f"{m}_to"] - row[f"{m}_from"]
    return row


def main():
    checks, main_rows, second, steps, similarity, caches = [], [], [], [], [], []
    by_question = {}
    for number, folder in enumerate(sorted(p.parent for p in TRACES.glob("*/*/*/*/iter_queries.tsv"))):
        name = describe(folder)
        label = {k: name[k] for k in LABEL}
        sessions, found = load_collection(folder)
        checks.append({**label, **found})

        counts = [session_counts(s) for s in sessions]
        row = {**name, "sessions": len(sessions), "later_searches": sum(c[0] for c in counts), **documents_per_search(sessions)}
        for metric, (rate, low, high) in rates_with_intervals(counts, [BOOTSTRAP_SEED, number]).items():
            row |= {metric: rate, f"{metric}_low": low, f"{metric}_high": high}
        by_question[tuple(label.values())] = [(s.qid, c) for s, c in zip(sessions, counts)]
        main_rows.append({**row, "documents_counted": sum(c[2] for c in counts), "documents_already_seen": sum(c[3] for c in counts)})

        counts = [session_counts(s, last_step=2) for s in sessions]
        rates = rates_with_intervals(counts, [BOOTSTRAP_SEED, number])
        row = {**label, "second_searches": sum(c[0] for c in counts), "new_queries_counted": sum(c[4] for c in counts)}
        for metric in RATES[1:]:
            row |= dict(zip((metric, f"{metric}_low", f"{metric}_high"), rates[metric]))
        second.append(row)

        steps += [{**label, "documents_requested": name["documents_requested"], **r} for r in new_documents_by_step(sessions)]
        for rule, words in WORD_RULES.items():
            searches = [x for s in sessions for x in later_searches(s, words)]
            similarity += [{**label, "word_rule": rule, **r} for r in rates_by_similarity(searches)]
        caches.append({**label, **cache_rates(sessions)})

    write("data_checks.csv", checks)
    write("dataset_totals.csv", [{"measure": "collections", "value": len(checks)}] + [
        {"measure": k, "value": sum(c[k] for c in checks)} for k, v in checks[0].items() if isinstance(v, int)
    ] + [{"measure": "collections_numbered_differently", "value": sum(c["documents_matched_by"] == "order" for c in checks)}])
    write("by_collection.csv", main_rows)
    write("second_search.csv", second)
    write("second_search_by_family.csv", family_ranges(second, RATES[1:]))
    write("new_documents_by_step.csv", steps)
    write("by_similarity.csv", similarity)
    write("overlap_by_similarity.csv", overlap_shares(similarity))
    write("cache_comparison.csv", caches)
    comparisons = compare_retrievers(main_rows)
    write("retriever_comparison.csv", comparisons)
    write("shared_questions.csv", [
        {**{k: r[k] for k in ("query_set", "family", "model", "from", "to")},
         **compare_shared_questions(*(by_question[r["query_set"], r[side], r["family"], r["model"]] for side in ("from", "to")))}
        for r in comparisons if r["change"] == "re-ranking added"])
    write("by_family.csv", family_ranges(main_rows, RATES) + family_ranges(caches, ["shared_cache_hit_rate", "per_session_cache_hit_rate"]))
    write("by_family_and_similarity.csv", family_ranges(
        [r for r in similarity if r["searches"] >= MIN_SEARCHES_IN_GROUP], RATES[1:],
        extra=("word_rule", "similarity")))


if __name__ == "__main__":
    main()
