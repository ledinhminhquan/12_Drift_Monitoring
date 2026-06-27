# data/

This directory is a placeholder — **no large data is committed**. Datasets are fetched
on demand from the Hugging Face Hub and cached under the artifacts dir
(`DRIFTWATCH_DATA_DIR`, default `artifacts/data/`).

Verify reachability with streaming probes (no full download):
```bash
driftwatch data
```

Datasets used (see `docs/data_card.md` for the full card):

| id | role | license / flag |
|---|---|---|
| `fancyzhx/ag_news` | reference topic-classification task | unknown -> research-only |
| `stanfordnlp/imdb` | alternate sentiment task | "other" |
| `cardiffnlp/tweet_eval` | domain-shift corpus (semantic drift) | research |

The offline seed corpus in `src/driftwatch/data/samples.py` lets the whole pipeline run
with **no network and no GPU**.
