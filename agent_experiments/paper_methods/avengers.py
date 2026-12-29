"""Avengers-style routing using the same fitted clusters as the K-Means baseline."""


def predict(centers, winners, x_eval):
    # AvengersPro/simple_cluster_router.py, top_k=max_router=1. Keep centers unnormalized.
    return winners[(x_eval @ centers.T).argmax(axis=1)]
