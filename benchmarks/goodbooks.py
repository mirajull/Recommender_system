"""Offline held-out retrieval on the bundled Goodbooks ratings snapshot."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def load_data(data_dir):
    books = pd.read_csv(data_dir / "books.csv", usecols=["id", "title", "authors"])
    books = books.sort_values("id").reset_index(drop=True)
    if books.empty or not books["id"].is_unique:
        raise ValueError("books.csv must contain one row per catalog ID")
    ratings = pd.read_csv(data_dir / "ratings.csv", usecols=["user_id", "book_id", "rating"])
    # Rows are grouped by book ID. Resolve duplicate pairs without treating row order as time.
    ratings = ratings.groupby(["user_id", "book_id"], as_index=False)["rating"].max()
    ratings["item"] = books["id"].searchsorted(ratings["book_id"])
    if not ratings["book_id"].isin(books["id"]).all():
        raise ValueError("Every ratings.csv book_id must match an entry in books.csv id")
    _, ratings["user"] = np.unique(ratings["user_id"], return_inverse=True)
    return books, ratings


def split_ratings(ratings, item_count, seed):
    positive = ratings["rating"].ge(4)
    eligible = ratings.loc[positive, ["user", "item"]]
    eligible = eligible[eligible["user"].duplicated(keep=False)]
    targets = eligible.sample(frac=1, random_state=seed).drop_duplicates("user").sort_values("user")
    if targets.empty:
        raise ValueError("At least one user needs two distinct positive ratings")

    observed = ratings.drop(index=targets.index)
    shape = (int(ratings["user"].max()) + 1, item_count)

    def interaction_matrix(rows):
        return csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows["user"], rows["item"])),
            shape=shape,
        )

    return interaction_matrix(observed[observed["rating"].ge(4)]), interaction_matrix(observed), targets


def encode_catalog(books, seed):
    """Cluster static title/author metadata into coarse and fine prefix tokens."""
    text = books["title"].fillna("") + " " + books["authors"].fillna("") + " catalog"
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1).fit_transform(text)
    dimensions = min(48, vectors.shape[0] - 1, vectors.shape[1] - 1)
    embedded = TruncatedSVD(n_components=dimensions, random_state=seed).fit_transform(vectors)
    coarse = KMeans(n_clusters=min(32, len(books)), n_init=5, random_state=seed).fit_predict(embedded)
    fine = np.empty_like(coarse)
    offset = 0
    for group in np.unique(coarse):
        members = coarse == group
        children = KMeans(n_clusters=min(8, int(members.sum())), n_init=5, random_state=seed)
        labels = children.fit_predict(embedded[members])
        _, labels = np.unique(labels, return_inverse=True)
        fine[members] = labels + offset
        offset += int(labels.max()) + 1
    _, coarse = np.unique(coarse, return_inverse=True)
    return (coarse, fine), normalize(embedded.astype(np.float32))


def prefix_counts(train, labels, item_mass):
    membership = csr_matrix(
        (np.ones(len(labels), dtype=np.float32), (np.arange(len(labels)), labels)),
        shape=(len(labels), int(labels.max()) + 1),
    )
    return train @ membership, np.bincount(labels, weights=item_mass)


class PrefixModel:
    """Autoregressive count model over (coarse token, fine token, item suffix)."""

    def __init__(self, train, prefixes, item_mass):
        self.coarse, self.fine = prefixes
        self.coarse_counts, coarse_mass = prefix_counts(train, self.coarse, item_mass)
        self.fine_counts, fine_mass = prefix_counts(train, self.fine, item_mass)
        self.history_sizes = np.asarray(train.sum(axis=1)).ravel()
        self.parent = np.empty(len(fine_mass), dtype=int)
        self.parent[self.fine] = self.coarse
        self.coarse_prior = coarse_mass / coarse_mass.sum()
        self.fine_prior = fine_mass / coarse_mass[self.parent]
        # The catalog item ID serves as a unique suffix within each fine cluster.
        self.suffix_prior = item_mass / fine_mass[self.fine]

    def probabilities(self, users):
        coarse_counts = self.coarse_counts[users].toarray()
        fine_counts = self.fine_counts[users].toarray()
        strength = 10.0
        coarse_prob = (coarse_counts + strength * self.coarse_prior) / (
            self.history_sizes[users, None] + strength
        )
        fine_prob = (fine_counts + strength * self.fine_prior) / (
            coarse_counts[:, self.parent] + strength
        )
        # Exact catalog scoring sums log probabilities equivalently by multiplying factors.
        return coarse_prob[:, self.coarse] * fine_prob[:, self.fine] * self.suffix_prior


def target_ranks(scores, targets):
    """Rank by descending score, then ascending catalog ID."""
    target_scores = scores[np.arange(len(targets)), targets, None]
    lower_id = np.arange(scores.shape[1]) < targets[:, None]
    return 1 + (scores > target_scores).sum(axis=1) + ((scores == target_scores) & lower_id).sum(axis=1)


def evaluate(train, observed, targets, prefixes, embeddings, seed, top_k):
    item_count = train.shape[1]
    counts = np.asarray(train.sum(axis=0)).ravel()
    item_mass = counts + 1
    normalized = train.multiply(1 / np.sqrt(np.maximum(counts, 1))).tocsr()
    similarity = (normalized.T @ normalized).tocsr()
    similarity.setdiag(0)
    similarity.eliminate_zeros()

    permutation = np.random.default_rng(seed).permutation(item_count)
    semantic = PrefixModel(train, prefixes, item_mass)
    shuffled = PrefixModel(train, tuple(labels[permutation] for labels in prefixes), item_mass)
    profiles = train @ embeddings
    models = ("popularity", "item_cosine", "metadata_cosine", "semantic_id", "shuffled_id")
    ranks = {name: [] for name in models}
    users = targets["user"].to_numpy()
    items = targets["item"].to_numpy()
    for start in range(0, len(users), 128):
        batch_users = users[start:start + 128]
        batch_targets = items[start:start + 128]
        mask = observed[batch_users].nonzero()
        batches = (
            ("popularity", np.broadcast_to(counts, (len(batch_users), item_count)).copy()),
            ("item_cosine", (train[batch_users] @ similarity).toarray()),
            ("metadata_cosine", profiles[batch_users] @ embeddings.T),
            ("semantic_id", semantic.probabilities(batch_users)),
            ("shuffled_id", shuffled.probabilities(batch_users)),
        )
        for name, scores in batches:
            scores[mask] = -np.inf
            ranks[name].append(target_ranks(scores, batch_targets))

    tail_max = float(np.quantile(counts[counts > 0], 0.25, method="lower"))
    target_counts = counts[items]
    slices = {
        "all": np.ones(len(items), dtype=bool),
        "tail": (target_counts > 0) & (target_counts <= tail_max),
        "other_seen": target_counts > tail_max,
        "zero_train_positives": target_counts == 0,
    }
    results = {}
    for name, batches in ranks.items():
        rank = np.concatenate(batches)
        results[name] = {}
        for cohort, mask in slices.items():
            subset = rank[mask]
            metrics = {}
            for k in top_k:
                hit = subset <= k
                metrics[f"recall@{k}"] = float(hit.mean()) if len(subset) else None
                metrics[f"ndcg@{k}"] = (
                    float(np.mean(hit / np.log2(subset + 1))) if len(subset) else None
                )
            results[name][cohort] = metrics
    return tail_max, {name: int(mask.sum()) for name, mask in slices.items()}, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20])
    args = parser.parse_args()
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if min(args.k) <= 0:
        parser.error("--k values must be positive")

    books, ratings = load_data(args.data_dir)
    train, observed, targets = split_ratings(ratings, len(books), args.seed)
    with threadpool_limits(limits=1):
        prefixes, embeddings = encode_catalog(books, args.seed)
        tail_max, cohort_counts, results = evaluate(
            train, observed, targets, prefixes, embeddings, args.seed, args.k
        )
    report = {
        "seed": args.seed,
        "catalog_items": len(books),
        "unique_ratings": len(ratings),
        "train_positives": train.nnz,
        "coarse_tokens": int(np.unique(prefixes[0]).size),
        "fine_prefixes": int(np.unique(prefixes[1]).size),
        "tail_max_train_positives": int(tail_max),
        "evaluated_users": cohort_counts,
        "models": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
