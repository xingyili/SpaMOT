"""Spatial-only cluster diagnostics. No expression features are accepted."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import davies_bouldin_score


def spatial_cluster_metrics(coordinates, labels, *, k=10):
    """Return PAS, CHAOS and DB, spot diagnostics and computation metadata.

    PAS: strict majority of k raw-coordinate neighbours have different labels.
    CHAOS: nearest *other* same-cluster distance, using sample-SD z coordinates.
    DB: Euclidean raw coordinates. PAS boundary ties follow input order;
    callers should supply canonical spot-ID order. Singletons are rejected
    rather than contributing an artificial zero to CHAOS.
    """
    xy = np.asarray(coordinates, dtype=float)
    labels = np.asarray(labels).astype(str)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) != len(labels):
        raise ValueError('Expected aligned n×2 coordinates and n cluster labels')
    if not np.isfinite(xy).all() or len(xy) <= k or k < 1:
        raise ValueError('Coordinates must be finite and n > k >= 1')
    if np.isin(labels, ['', 'nan', 'None', '<MISSING>']).any():
        raise ValueError('Missing cluster labels')
    unique, counts = np.unique(labels, return_counts=True)
    if not 2 <= len(unique) < len(xy) or counts.min() < 2:
        raise ValueError('Need >=2 clusters and >=2 spots per cluster for these diagnostics')
    # Exact tree queries avoid allocating/sorting an n×n matrix on large sections.
    tree = cKDTree(xy)
    distance_probe, _ = tree.query(xy, k=min(k+2, len(xy)))
    neighbours = np.empty((len(xy), k), dtype=int)
    boundary_ties = np.zeros(len(xy), dtype=bool)
    for i in range(len(xy)):
        radius = np.nextafter(distance_probe[i, k], np.inf)
        candidates = np.asarray(tree.query_ball_point(xy[i], radius), dtype=int)
        candidates = candidates[candidates != i]
        candidate_distances = np.linalg.norm(xy[candidates]-xy[i], axis=1)
        # All boundary-distance candidates are included before canonical tie-breaking.
        ordered = np.lexsort((candidates, candidate_distances))
        neighbours[i] = candidates[ordered[:k]]
        if len(xy) > k+1:
            boundary_ties[i] = np.isclose(distance_probe[i, k], distance_probe[i, k+1], rtol=0, atol=1e-12)
    different_fraction = (labels[neighbours] != labels[:, None]).mean(axis=1)
    abnormal = different_fraction > .5
    sd = xy.std(axis=0, ddof=1)
    if np.any(sd == 0):
        raise ValueError('CHAOS coordinate standardization requires nonzero axis variance')
    standardized = (xy-xy.mean(axis=0))/sd
    same_cluster_distance = np.empty(len(xy))
    for label in unique:
        mask = labels == label
        distances, _ = cKDTree(standardized[mask]).query(standardized[mask], k=2)
        same_cluster_distance[mask] = distances[:, 1]
    scores = {
        'PAS': float(abnormal.mean()),
        'CHAOS': float(same_cluster_distance.mean()),
        'DB': float(davies_bouldin_score(xy, labels)),
    }
    diagnostics = {
        'pas_neighbour_disagreement_fraction': different_fraction,
        'pas_abnormal': abnormal.astype(int),
        'pas_boundary_tie': boundary_ties.astype(int),
        'chaos_same_cluster_nn_distance': same_cluster_distance,
    }
    metadata = {
        'n_spots': len(xy), 'n_prediction_clusters': len(unique),
        'min_cluster_size': int(counts.min()), 'max_cluster_size': int(counts.max()),
        'pas_k': k, 'pas_boundary_tie_spots': int(boundary_ties.sum()),
        'coordinate_space': '2D spatial; no expression or latent features',
        'pas_db_scaling': 'raw coordinates',
        'chaos_scaling': 'per-axis z score with sample standard deviation (ddof=1)',
        'pas_tie_rule': 'stable ordering by lexicographically sorted spot ID',
    }
    return scores, diagnostics, metadata
