"""Choose a uniformly random model independently for each question."""

import numpy as np


def predict(n_queries, n_models, seed):
    return np.random.default_rng(seed).integers(n_models, size=n_queries)
