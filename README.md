# When AI agents search again, how much is new?

AI agents often search several times to answer one question. How much of what they get back is new? This covers 547,265 sessions from ASQ, a public dataset by Pezzuti et al.

## Findings

Only searches after a session's first count. Ranges run across collections (one query set, retriever, agent and model).

- New queries often bring back old documents. With exact repeats removed, 45.1 to 59.8% of documents returned to gpt-oss had already appeared in the session, although it repeats queries least.
- Much of the overlap comes from rewording. It rose with similarity to an earlier query in all 26 collections with enough data. For queries with word similarity below 0.25, it was 6.0 to 10.1% (gpt-oss), 4.5 to 29.0% (Search-R1) and 9.1 to 24.1% (AutoRefine).
- [Later searches find less](figures/new_documents_by_step.png). When 3 documents were returned, the second search brought 0.9 to 2.5 new ones on average. Later steps contain only longer sessions.
- Re-ranking went with less overlap in 11 of 12 matched comparisons.
- Separate caches for each session did about as well as one shared 1,000-entry cache, within 1.7 points in every collection.

| Agent family | Collections | Repeated queries | Documents already seen | Searches with no new document | Shared cache hits | Per-session cache hits |
|---|---|---|---|---|---|---|
| gpt-oss | 6 | 3.2 to 4.4% | 45.1 to 59.8% | 10.1 to 41.1% | 1.6 to 3.3% | 2.1 to 3.6% |
| Search-R1 | 17 | 6.4 to 41.9% | 20.9 to 64.1% | 1.1 to 47.8% | 3.0 to 25.9% | 3.0 to 25.8% |
| AutoRefine | 5 | 11.5 to 21.2% | 22.8 to 50.7% | 5.0 to 30.2% | 1.6 to 4.4% | 1.2 to 4.4% |

Document columns leave out exact repeats. Cache columns count all searches. More: [all collections](results/by_collection.csv), [chart](figures/repeats_and_seen_documents.png).

## Reproduce

With Python 3.14, run `pip install -r requirements.txt`, then `./run.sh`. No ASQ data is stored here.

## Limits

- Only three agent families are covered, and retrieval was BM25 or BM25 with re-ranking.
- Few documents were returned per search: 3 in 20 collections, 5 or 10 in the other 8.
- Seeing a document again is not always wasteful.
- ASQ has no timestamps, so the interleaving of sessions in the cache test is simulated.
- The lowest Search-R1 share of documents already seen rests on 63 searches.
- Document figures leave out 586 gpt-oss sessions whose files could not be matched.
- Word similarity ignores punctuation. Splitting on spaces raises the 6.0 to 10.1% for gpt-oss to 14.4 to 27.8%.

## Related work and credits

The data belongs to the ASQ authors: F. Pezzuti, O. Frieder, F. Silvestri, S. MacAvaney and N. Tonellotto, [How AI agents search](https://doi.org/10.1371/journal.pone.0360157), PLOS ONE 2026 ([preprint](https://arxiv.org/abs/2602.17518), [dataset](https://huggingface.co/datasets/AgenticSearchQueryset/ASQ), [code](https://github.com/fpezzuti/ASQ)). Their paper already describes how agents repeat queries. ASQ is MIT licensed, and its source datasets may have their own licences.

Hua and Xiao ([2609.22486](https://arxiv.org/abs/2609.22486)) measured how often Search-R1 gets passages back again within a task. Zhang et al. ([2603.12396](https://arxiv.org/abs/2603.12396)) tested replacing them with the next-ranked ones, which slightly raised both accuracy and search counts.
