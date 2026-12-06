import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from latentra import config as cfg
from latentra.baseline import select_for_review
from latentra.review import load_batch, review_queue


class ReviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "batch.csv"
        self.batch = pd.DataFrame(1, index=range(3), columns=reversed(cfg.PREDICTORS))
        self.batch[cfg.ROW_ID] = [20, 2, 100]

    def load(self):
        self.batch.to_csv(self.path, index=False)
        return load_batch(self.path)

    def test_batch_uses_only_predictors_and_preserves_id_order_for_ties(self):
        self.batch[cfg.TARGET] = ["not read", "", 72]
        inputs = self.load()
        self.assertEqual(inputs.columns.tolist(), list(cfg.PREDICTORS))

        class TiedModel:
            def predict_proba(self, x):
                return np.tile([0.75, 0.25], (len(x), 1))

        queue = review_queue(TiedModel(), inputs, 0.67)
        expected = select_for_review(pd.Series(-0.25, index=pd.Index([20, 2, 100])), 0.67)
        self.assertEqual(queue.columns.tolist(), ["id", "rank", "risk_score"])
        self.assertEqual(queue["id"].tolist(), expected.tolist())
        self.assertEqual(queue["rank"].tolist(), [1, 2])

    def test_text_identifiers_are_kept_verbatim(self):
        self.batch[cfg.ROW_ID] = ["010", "2", "NA"]
        self.assertEqual(self.load().index.tolist(), ["010", "2", "NA"])

    def test_non_numeric_measurement_is_rejected(self):
        self.batch["f_08"] = ["5", "inf", "8"]
        with self.assertRaisesRegex(ValueError, "finite numeric measurements in: f_08"):
            self.load()

    def test_duplicate_ids_are_rejected(self):
        self.batch[cfg.ROW_ID] = [20, 2, 20]
        with self.assertRaisesRegex(ValueError, "IDs must be non-blank and unique"):
            self.load()

    def test_budget_does_not_lose_a_whole_slot_to_floating_point(self):
        scores = pd.Series(range(50))
        self.assertEqual(len(select_for_review(scores, 0.58)), 29)
