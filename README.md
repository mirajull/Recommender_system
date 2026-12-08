# Goodbooks retrieval benchmark

Does grouping books by title and author improve held-out retrieval when a count model generates hierarchical item IDs? The benchmark compares semantic IDs with a shuffled-ID control and three conventional rankers on the same users and candidate catalog. It runs on CPU using the two CSVs already in this repository.

## Run the benchmark

Use Python 3.12 from the repository root.

```bash
python -m pip install -r requirements-benchmark.txt
python -B -m benchmarks.goodbooks
python -B -m unittest discover -s tests -v
```

The CLI writes JSON to standard output. Use `--seed 7` for another split, `--k 5 10 20` to choose cutoffs, or `--data-dir PATH` to point to a directory containing compatible CSVs.

## Data and evaluation

- The bundled older [Goodbooks-10k snapshot](https://www.kaggle.com/datasets/zygmunt/goodbooks-10k) has 981,756 ratings and 10,000 catalog items. Join ratings `book_id` to `books.csv` `id`. Repeated user–book pairs collapse to their maximum rating before splitting.
- A rating of 4 or 5 is a positive. For every user with at least two distinct positives, hold out one positive uniformly at random. All remaining positives feed the models, including positives from users ineligible for evaluation. Mask all remaining observed books for each evaluated user, including books they rated below 4.
- Rank against the entire remaining catalog with ascending catalog ID as the tiebreaker. Report Recall@K and NDCG@K averaged over users. Each user has one held-out target, so Recall@K equals the hit rate.
- The tail slice contains targets with positive training support at or below the lower quartile of supported items by training count, including ties. Counts above that threshold form the other seen slice. Targets with zero training positives have their own slice. Empty slices return JSON `null`.

The supplied ratings have no timestamps and are grouped by book ID. This benchmark measures static held-out retrieval. Temporal next-item prediction and new-item launch evaluation require timestamped interactions and catalog availability.

## Models

| Model | Candidate score |
| --- | --- |
| Popularity | Positive training interactions per book |
| Item cosine | Sum of item-to-item cosine similarities to the user's positive history, computed from training interactions |
| Metadata cosine | Cosine similarity to the mean of the user's normalized title/author embeddings |
| Semantic ID | Product of coarse-token, fine-token, and catalog-item suffix probabilities |
| Shuffled ID | Same probability model with complete prefix assignments permuted across books, preserving the hierarchy and cluster sizes |

Catalog embeddings use character TF-IDF and truncated SVD on title and author text. The benchmark uses the available static catalog and excludes ratings aggregates and user-generated tags from item features. Semantic IDs use two levels of k-means clustering over the embeddings, with a catalog item ID as the unique suffix. The model estimates the first two conditional probabilities from a user's training history and smooths them toward training-popularity priors. The item suffix distribution within each fine prefix also uses training popularity, with an add-one prior over catalog items. Evaluation scores every valid item path exactly.

## Bundled-data results

Seed 42 evaluated 46,278 users over a 10,000-book catalog. The tail slice contained 15,241 targets with at most 52 training positives. The zero-support slice was empty.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | Tail Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.00039 | 0.00017 | 0.00110 | 0.00035 | 0.00000 |
| Item cosine | 0.25368 | 0.17417 | 0.30900 | 0.18815 | 0.20701 |
| Metadata cosine | 0.06158 | 0.03878 | 0.07712 | 0.04271 | 0.04987 |
| Semantic ID | 0.03021 | 0.01570 | 0.04562 | 0.01959 | 0.00761 |
| Shuffled ID | 0.00093 | 0.00038 | 0.00188 | 0.00063 | 0.00000 |

Seed 7 gave the same overall ordering by Recall@10 and NDCG@10. Semantic grouping improved the count model on both splits. The direct metadata scorer and collaborative item cosine set higher reference points for future ID construction and decoding methods.

## Related work

The prefix model adapts the idea of composing item identifiers from [TIGER (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/20dcab0f14046a5c6b02b61da9f13229-Abstract.html) into a count-based model with unordered user histories. Recent work studies alternative ID generation and construction in [RPG (KDD 2025)](https://arxiv.org/abs/2506.05781), [Semantic IDs for Joint Generative Search and Recommendation (RecSys 2025)](https://doi.org/10.1145/3705328.3759300), and [GeoSID (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.960/). The distinction between static holdout and future-event evaluation follows the motivation in [Time to Split (RecSys 2025)](https://doi.org/10.1145/3705328.3748164).

The original matrix-factorization example is in [the notebook](kernel114c8f9d43.ipynb). [`reco.py`](reco.py) is the older retail example and expects external transaction files.
