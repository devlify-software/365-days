"""Example run of DBSCAN clustering on two dense groups plus outliers."""

from dbscan import DBSCAN


def main() -> None:
    points = [
        [0.0, 0.0],
        [0.2, 0.1],
        [0.1, 0.3],
        [0.3, 0.2],
        [5.0, 5.0],
        [5.2, 5.1],
        [5.1, 5.3],
        [5.3, 5.2],
        [20.0, 20.0],  # outlier
        [-10.0, 8.0],  # outlier
    ]

    model = DBSCAN(eps=0.6, min_samples=3)
    labels = model.fit_predict(points)
    print(f"labels={labels}")
    print(f"core_sample_indices={model.core_sample_indices_}")


if __name__ == "__main__":
    main()
