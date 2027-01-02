# When AI agents search again, how much is new?

AI agents often search several times per question. This covers 547,265 sessions from the ASQ dataset.

By [Ritaban Bhattacharya](https://ritabanb.github.io/). Read the [article on Medium](https://medium.com/@ritabanb/when-ai-agents-search-again-how-much-is-new-1b71706e9ae7) or the [project page](https://ritabanb.github.io/projects/agent-search-redundancy/).

## Findings

Only searches after a session's first count. Ranges span collections (query set, retriever, agent, model).

- New queries often bring back old documents. With exact repeats removed, 45.1 to 59.8% of documents returned to gpt-oss had already appeared in the session. At the second search on HotpotQA, the only query set all three families cover, the already seen share was 12.9 to 24.6% (gpt-oss), 19.0 to 27.5% (Search-R1) and 20.0 to 20.4% (AutoRefine). On MS MARCO and Researchy it was 27.4 to 65.6% for the other two families.
- Much of the overlap goes with rewording. It rose with similarity to an earlier query in all 26 collections with enough data. Below 0.25 word similarity it was 6.0 to 10.1% (gpt-oss), 4.5 to 29.0% (Search-R1) and 9.1 to 24.1% (AutoRefine).
- [Later searches find less](figures/new_documents_by_step.png). When 3 documents were returned, the second search brought 0.9 to 2.5 new ones on average. Later steps contain only longer sessions.
- Re-ranking went with less overlap in 11 of 12 matched comparisons.
- Separate caches per session matched one shared 1,000-entry cache to within 1.7 points.

![Scatter chart of 28 collections comparing exactly repeated queries with documents already seen, exact repeats removed. gpt-oss repeated only 3.2 to 4.4% of its later queries, yet 45.1 to 59.8% of the documents returned had already been seen. Search-R1 repeated 6.4 to 41.9%, with 20.9 to 64.1% already seen. AutoRefine repeated 11.5 to 21.2%, with 22.8 to 50.7% already seen.](figures/repeats_and_seen_documents.png)

| Agent | Collections | Repeated queries | Documents already seen | Searches with no new document | Shared cache hits | Per-session cache hits |
|---|---|---|---|---|---|---|
| gpt-oss | 6 | 3.2 to 4.4% | 45.1 to 59.8% | 10.1 to 41.1% | 1.6 to 3.3% | 2.1 to 3.6% |
| Search-R1 | 17 | 6.4 to 41.9% | 20.9 to 64.1% | 1.1 to 47.8% | 3.0 to 25.9% | 3.0 to 25.8% |
| AutoRefine | 5 | 11.5 to 21.2% | 22.8 to 50.7% | 5.0 to 30.2% | 1.6 to 4.4% | 1.2 to 4.4% |

Document columns leave out exact repeats. Cache columns count all searches. [All collections](results/by_collection.csv), [chart](figures/repeats_and_seen_documents.png).

## Reproduce

With Python 3.12 or later, run `pip install -r requirements.txt`, then `./run.sh`.

## Limits

- Agent families differ in how many searches they run per session, so their overall rates are not a ranking.
- In the Search-R1 Qwen-14B re-ranking comparison on HotpotQA, the two sides cover different numbers of sessions (976 and 6,895). The direction holds on their 943 shared questions.
- ASQ has only three agent families, BM25 or re-ranked BM25, and 3 to 10 documents per search.
- Seeing a document again is not always wasteful.
- ASQ has no timestamps, so the interleaving of sessions in the cache test is simulated.
- The lowest Search-R1 share of documents already seen rests on 63 searches.
- Document figures leave out 586 gpt-oss sessions whose files could not be matched.
- Word similarity ignores punctuation. Splitting on spaces instead gives gpt-oss 14.4 to 27.8%.

## Related work and credits

The data belongs to its authors: F. Pezzuti, O. Frieder, F. Silvestri, S. MacAvaney and N. Tonellotto, [How AI agents search](https://doi.org/10.1371/journal.pone.0360157), PLOS ONE 2026 (preprint: [A Picture of Agentic Search](https://arxiv.org/abs/2602.17518), [dataset](https://huggingface.co/datasets/AgenticSearchQueryset/ASQ), [code](https://github.com/fpezzuti/ASQ)). Their paper already describes how agents repeat queries. ASQ is MIT licensed; source datasets may have their own licences. Hua and Xiao ([2609.22486](https://arxiv.org/abs/2609.22486)) measured how often Search-R1 gets the same passages back. Zhang et al. ([2603.12396](https://arxiv.org/abs/2603.12396)) tested replacing them with next-ranked ones, slightly raising accuracy and search counts.
