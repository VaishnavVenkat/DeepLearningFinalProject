import unittest

import numpy as np
import torch

from mvtec_vae.metrics import aggregate_runs, binary_metrics, stratified_bootstrap_auc
from mvtec_vae.scoring import error_map, image_scores, is_defective, quantile_threshold


class ScoringTests(unittest.TestCase):
    def test_top1_and_mean_scores(self):
        errors = torch.arange(100, dtype=torch.float32).reshape(1, 10, 10)
        scores = image_scores(errors)
        self.assertEqual(scores["top1"].item(), 99.0)  # top 1 of 100 pixels
        self.assertEqual(scores["mean"].item(), 49.5)

    def test_top_fraction_count_rounds_up(self):
        errors = torch.arange(101, dtype=torch.float32).reshape(1, 1, 101)
        self.assertEqual(image_scores(errors)["top1"].item(), 99.5)  # ceil(1.01) = 2 pixels

    def test_error_map_averages_channels(self):
        image = torch.zeros(1, 3, 4, 4)
        reconstruction = torch.stack([torch.ones(4, 4), 2 * torch.ones(4, 4),
                                      torch.zeros(4, 4)]).unsqueeze(0)
        self.assertTrue(torch.allclose(error_map(image, reconstruction),
                                       torch.full((1, 4, 4), 5 / 3)))
        with self.assertRaises(ValueError):
            image_scores(torch.zeros(4, 4))

    def test_threshold_is_linear_interpolated_95th_percentile(self):
        self.assertAlmostEqual(quantile_threshold([0, 1, 2, 3]), 2.85)

    def test_decision_is_strictly_greater(self):
        self.assertFalse(is_defective(1.0, 1.0))
        self.assertTrue(is_defective(1.0000001, 1.0))


class MetricTests(unittest.TestCase):
    def test_known_auroc_and_ap(self):
        auc, ap = binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        self.assertAlmostEqual(auc, 0.75)
        self.assertAlmostEqual(ap, (1 + 2 / 3) / 2)

    def test_perfect_inverted_and_tied(self):
        labels = np.array([0, 0, 1, 1])
        self.assertEqual(binary_metrics(labels, np.array([0, 0, 1, 1.0])), (1.0, 1.0))
        self.assertEqual(binary_metrics(labels, np.array([1, 1, 0, 0.0]))[0], 0.0)
        self.assertEqual(binary_metrics(np.array([0, 1]), np.array([1, 1])), (0.5, 0.5))

    def test_matches_pairwise_definition_of_auroc(self):
        rng = np.random.default_rng(0)
        labels = rng.random(200) < 0.3
        scores = rng.normal(size=200) + labels
        pos, neg = scores[labels], scores[~labels]
        pairwise = ((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean()
        self.assertAlmostEqual(binary_metrics(labels, scores)[0], pairwise)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            binary_metrics(np.array([1, 1]), np.array([0.1, 0.2]))
        with self.assertRaises(ValueError):
            binary_metrics(np.array([0, 1]), np.array([np.nan, 0.2]))
        with self.assertRaises(ValueError):
            binary_metrics(np.array([0, 1]), np.array([0.1]))

    def test_bootstrap_is_seeded_and_brackets_estimate(self):
        rng = np.random.default_rng(1)
        labels = np.r_[np.zeros(40), np.ones(40)].astype(bool)
        scores = rng.normal(size=80) + labels
        a = stratified_bootstrap_auc(labels, scores, replicates=200)
        self.assertEqual(a, stratified_bootstrap_auc(labels, scores, replicates=200))
        self.assertLess(a[0], binary_metrics(labels, scores)[0])
        self.assertGreater(a[1], binary_metrics(labels, scores)[0])

    def test_aggregate_runs(self):
        def run(model, seed, value):
            rule = {"auroc": value, "average_precision": value, "defect_recall": value,
                    "normal_false_positive_rate": 0.0, "recall_by_defect_type": {"crack": value}}
            return {"category": "x", "model": model, "seed": seed,
                    "image": {"top1": rule, "mean": rule},
                    "pixel": {"auroc": value, "average_precision": value}}
        runs = [run("ae", s, v) for s, v in ((0, 0.6), (1, 0.8))]
        out = aggregate_runs(runs, ["ae"], [0, 1])
        self.assertAlmostEqual(out["models"]["ae"]["top1"]["auroc"]["mean"], 0.7)
        self.assertAlmostEqual(out["models"]["ae"]["top1"]["auroc"]["std"],
                               np.std([0.6, 0.8], ddof=1))
        with self.assertRaises(ValueError):
            aggregate_runs(runs[:1], ["ae"], [0, 1])


if __name__ == "__main__":
    unittest.main()
