"""Unit tests for DBSCAN clustering."""

import unittest

from dbscan import DBSCAN, NOISE


class TestDBSCAN(unittest.TestCase):
    def test_clusters_and_noise_detection(self) -> None:
        points = [
            [0.0, 0.0],
            [0.2, 0.1],
            [0.1, 0.3],
            [5.0, 5.0],
            [5.2, 5.1],
            [5.1, 5.3],
            [20.0, 20.0],
        ]
        model = DBSCAN(eps=0.6, min_samples=3)
        labels = model.fit_predict(points)
        self.assertEqual(labels[:3], [0, 0, 0])
        self.assertEqual(labels[3:6], [1, 1, 1])
        self.assertEqual(labels[6], NOISE)
        self.assertEqual(model.n_features_in_, 2)
        self.assertEqual(model.core_sample_indices_, [0, 1, 2, 3, 4, 5])

    def test_all_noise_when_eps_too_small(self) -> None:
        points = [[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]]
        model = DBSCAN(eps=0.5, min_samples=2)
        self.assertEqual(model.fit_predict(points), [NOISE, NOISE, NOISE])
        self.assertEqual(model.core_sample_indices_, [])

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            DBSCAN(eps=0.0)
        with self.assertRaises(ValueError):
            DBSCAN(eps=float("inf"))
        with self.assertRaises(ValueError):
            DBSCAN(min_samples=0)
        with self.assertRaises(ValueError):
            DBSCAN().fit([])
        with self.assertRaises(ValueError):
            DBSCAN().fit([[0.0, 1.0], [2.0]])
        with self.assertRaises(ValueError):
            DBSCAN().fit([[float("nan"), 1.0]])


if __name__ == "__main__":
    unittest.main()
