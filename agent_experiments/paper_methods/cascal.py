"""CASCAL-GT Top-1 (Niu et al., ACL 2026, §3.2), using training groups as tasks."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


def _centers(x, seed):
    best = 0.05
    centers, sizes = x.mean(axis=0, keepdims=True), np.array([len(x)])
    for k in range(2, min(5, len(x) - 1, len(np.unique(x, axis=0))) + 1):
        km = KMeans(k, n_init=3, random_state=seed).fit(x)
        score = silhouette_score(x, km.labels_)
        if score > best:
            best, centers, sizes = score, km.cluster_centers_, np.bincount(km.labels_)
    return centers, sizes


def _merge(centers, sizes, threshold):
    while len(centers) > 1:
        distance = 1 - cosine_similarity(centers)
        np.fill_diagonal(distance, np.inf)
        a, b = np.unravel_index(distance.argmin(), distance.shape)
        if distance[a, b] >= threshold:
            break
        centers[a] = np.average(centers[[a, b]], axis=0, weights=sizes[[a, b]])
        sizes[a] += sizes[b]
        centers = np.delete(centers, b, axis=0)
        sizes = np.delete(sizes, b)
    return centers


def _fit_group(x, y, seed, threshold, pooled):
    subsets = [x] if pooled else [x[correct > 0] for correct in y.T if correct.any()]
    pieces = [_centers(rows, seed) for rows in (subsets or [x])]
    centers = _merge(np.vstack([c for c, _ in pieces]), np.concatenate([s for _, s in pieces]),
                     threshold)
    labels = cosine_similarity(x, centers).argmax(axis=1)
    # Jaccard >= 0.95 for two top-three sets requires identical membership.
    keep = {}
    for i in np.argsort(-np.bincount(labels, minlength=len(centers)), kind="stable"):
        mask = labels == i
        if mask.any():
            top = np.argsort(-y[mask].mean(axis=0), kind="stable")[:3]
            keep.setdefault(frozenset(top), i)
    labels = cosine_similarity(x, centers[list(keep.values())]).argmax(axis=1)
    clusters = [labels == i for i in np.unique(labels)]
    return (np.stack([x[mask].mean(axis=0) for mask in clusters]),
            np.array([y[mask].mean(axis=0).argmax() for mask in clusters]))


def predict(x_train, y_train, train_groups, x_eval, seed, threshold=0.15, pooled=False):
    # Unit-normalized MiniLM vectors. Infer the group from the closest training query.
    inferred = train_groups[(x_eval @ x_train.T).argmax(axis=1)]
    result = np.empty(len(x_eval), dtype=int)
    for group in np.unique(train_groups):
        tr, ev = train_groups == group, inferred == group
        centers, winners = _fit_group(x_train[tr], y_train[tr], seed, threshold, pooled)
        if ev.any():
            result[ev] = winners[cosine_similarity(x_eval[ev], centers).argmax(axis=1)]
    return result
