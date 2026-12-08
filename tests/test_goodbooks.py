import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from benchmarks.goodbooks import PrefixModel, evaluate, load_data, split_ratings, target_ranks


class GoodbooksTest(unittest.TestCase):
    def test_load_and_holdout_use_catalog_ids_and_remove_duplicate_pairs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "books.csv").write_text("id,book_id,title,authors\n8,900,B,X\n3,901,A,X\n5,902,C,Y\n")
            (root / "ratings.csv").write_text(
                "book_id,user_id,rating\n3,100,1\n3,100,5\n5,100,4\n8,100,2\n8,200,4\n"
            )
            books, ratings = load_data(root)

        self.assertEqual(books["id"].tolist(), [3, 5, 8])
        self.assertEqual(len(ratings), 4)
        self.assertEqual(ratings.loc[ratings["book_id"].eq(3), "rating"].item(), 5)
        train, observed, targets = split_ratings(ratings, len(books), 42)
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets["user"].item(), 0)
        held_out = targets["item"].item()
        self.assertEqual(observed[0, held_out], 0)
        self.assertEqual(train[0, held_out], 0)
        self.assertEqual(train[0, 2], 0)
        self.assertEqual(observed[0, 2], 1)
        self.assertEqual(train[1, 2], 1)
        pd.testing.assert_frame_equal(targets, split_ratings(ratings, len(books), 42)[2])

    def test_factorized_probabilities_sum_to_one_and_share_prefix_signal(self):
        train = csr_matrix([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
        prefixes = (np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2]))
        item_mass = np.array([2, 1, 1, 1])
        seen, empty = PrefixModel(train, prefixes, item_mass).probabilities(np.array([0, 1]))
        np.testing.assert_allclose([seen.sum(), empty.sum()], [1, 1])
        np.testing.assert_allclose(empty, item_mass / item_mass.sum())
        self.assertGreater(seen[1], seen[2])

    def test_full_catalog_evaluation_masks_observed_books_and_keeps_zero_support(self):
        train = csr_matrix([[1, 0, 0], [1, 0, 0]], dtype=np.float32)
        observed = csr_matrix([[1, 1, 0], [1, 0, 0]], dtype=np.float32)
        targets = pd.DataFrame({"user": [0], "item": [2]})
        prefixes = (np.array([0, 0, 1]), np.array([0, 0, 1]))
        _, sizes, results = evaluate(train, observed, targets, prefixes, np.eye(3), seed=42, top_k=[1])
        self.assertEqual(sizes["zero_train_positives"], 1)
        for model in results.values():
            self.assertEqual(model["all"], {"recall@1": 1.0, "ndcg@1": 1.0})
            self.assertIsNone(model["tail"]["recall@1"])

    def test_target_ranks_break_ties_by_catalog_id(self):
        scores = np.array([[2, 2, 2], [-np.inf, 0, 1], [0, 1, 2]])
        np.testing.assert_array_equal(target_ranks(scores, np.array([1, 2, 1])), [2, 1, 2])


if __name__ == "__main__":
    unittest.main()
