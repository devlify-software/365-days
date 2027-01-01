"""Dependency-free DBSCAN clustering for finite numeric feature vectors."""

from __future__ import annotations

import math
from typing import Sequence

NOISE = -1
UNVISITED = -2


def _validate_matrix(X: Sequence[Sequence[float]]) -> list[list[float]]:
    if not isinstance(X, Sequence) or isinstance(X, (str, bytes)) or len(X) == 0:
        raise ValueError("X must be a non-empty sequence of numeric feature rows.")

    rows: list[list[float]] = []
    width: int | None = None
    for row_index, raw_row in enumerate(X):
        if (
            not isinstance(raw_row, Sequence)
            or isinstance(raw_row, (str, bytes))
            or len(raw_row) == 0
        ):
            raise ValueError(f"Row {row_index} must be a non-empty sequence of numbers.")
        if width is None:
            width = len(raw_row)
        elif len(raw_row) != width:
            raise ValueError("All rows in X must have the same number of features.")

        row: list[float] = []
        for col_index, value in enumerate(raw_row):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Value at row {row_index}, column {col_index} must be a real number."
                )
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(
                    f"Value at row {row_index}, column {col_index} must be finite."
                )
            row.append(number)
        rows.append(row)

    return rows


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class DBSCAN:
    """Density-Based Spatial Clustering of Applications with Noise.

    Points with at least ``min_samples`` neighbors within radius ``eps``
    (including the point itself) are core points. Density-reachable points
    form clusters labeled ``0, 1, ...``; unreachable points are labeled ``-1``
    (noise).
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("eps must be a positive finite number.")
        if (
            isinstance(min_samples, bool)
            or not isinstance(min_samples, int)
            or min_samples < 1
        ):
            raise ValueError("min_samples must be a positive integer.")

        self.eps = float(eps)
        self.min_samples = min_samples
        self.labels_: list[int] | None = None
        self.core_sample_indices_: list[int] | None = None
        self.n_features_in_: int | None = None

    def _region_query(self, rows: Sequence[Sequence[float]], index: int) -> list[int]:
        origin = rows[index]
        return [
            j
            for j, candidate in enumerate(rows)
            if _euclidean_distance(origin, candidate) <= self.eps
        ]

    def fit(self, X: Sequence[Sequence[float]]) -> DBSCAN:
        """Fit DBSCAN clustering on ``X``."""
        rows = _validate_matrix(X)
        n_samples = len(rows)
        labels = [UNVISITED] * n_samples
        core_indices: list[int] = []
        cluster_id = 0

        for idx in range(n_samples):
            if labels[idx] != UNVISITED:
                continue

            neighbors = self._region_query(rows, idx)
            if len(neighbors) < self.min_samples:
                labels[idx] = NOISE
                continue

            core_indices.append(idx)
            labels[idx] = cluster_id
            queue = [n for n in neighbors if n != idx]
            queued = set(queue)

            while queue:
                current = queue.pop(0)
                if labels[current] == NOISE:
                    labels[current] = cluster_id
                if labels[current] != UNVISITED:
                    continue

                labels[current] = cluster_id
                current_neighbors = self._region_query(rows, current)
                if len(current_neighbors) >= self.min_samples:
                    core_indices.append(current)
                    for nb in current_neighbors:
                        if labels[nb] in (UNVISITED, NOISE) and nb not in queued:
                            queue.append(nb)
                            queued.add(nb)

            cluster_id += 1

        self.labels_ = labels
        self.core_sample_indices_ = sorted(set(core_indices))
        self.n_features_in_ = len(rows[0])
        return self

    def fit_predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        """Fit DBSCAN on ``X`` and return cluster labels (``-1`` for noise)."""
        self.fit(X)
        assert self.labels_ is not None
        return list(self.labels_)
