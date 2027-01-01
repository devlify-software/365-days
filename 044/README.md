# DBSCAN clustering from scratch

- **Day:** 044
- **Month:** 2 — Classical ML Projects
- **Category:** Clustering
- **Primary GitHub:** `ml-from-scratch`
- **Alternative:** scikit-learn
- **Slug:** `dbscan-clustering-from-scratch`

A dependency-free DBSCAN (Density-Based Spatial Clustering of Applications with Noise) implementation for finite numeric feature vectors using Euclidean distance.

## Run the example and tests

From this folder, run:

```bash
PYTHONPATH=src python3 examples/cluster.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

No third-party packages or downloaded datasets are needed.

## Model in brief

For each point, DBSCAN finds all neighbors within Euclidean radius `eps` (including the point itself). If a point has at least `min_samples` neighbors, it is a core point and starts or expands a cluster by breadth-first search through density-reachable neighbors. Points that are not reachable from any core point are labeled `-1` (noise).

Unlike k-means, DBSCAN does not require choosing the number of clusters in advance and naturally isolates outliers. Its main limitation is sensitivity to `eps` and varying cluster densities. For a production implementation, see [scikit-learn's `DBSCAN`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html).
