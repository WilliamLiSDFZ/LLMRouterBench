"""UniRoute LearnedMap (Jitkrittum et al., ICLR 2026, §5.2) with a fixed model pool."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.cluster import KMeans


def _loss(weights, x, y, rates):
    # Fit the cluster probabilities through the mixture's binary log loss.
    membership = softmax(x @ weights.reshape(x.shape[1], -1), axis=1)
    p = membership @ rates
    loss = -(y * np.log(p) + (1 - y) * np.log1p(-p)).sum() / len(x)
    grad = ((p - y) / (p * (1 - p))) @ rates.T
    dz = membership * (grad - (membership * grad).sum(axis=1, keepdims=True))
    penalty = 1e-4
    return (loss + penalty * (weights @ weights) / 2,
            (x.T @ dz).ravel() / len(x) + penalty * weights)


def predict(x_train, y_train, train_groups, x_eval, seed, k=32, hard=False):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x_train)
    rates = np.zeros((k, y_train.shape[1]))
    np.add.at(rates, km.labels_, y_train)
    sizes = np.bincount(km.labels_, minlength=k)
    rates /= np.maximum(sizes[:, None], 1)
    rates[sizes == 0] = y_train.mean(axis=0)
    if hard:
        return rates[km.predict(x_eval)].argmax(axis=1)

    x = x_train.astype(np.float64)
    fit = minimize(_loss, np.zeros(x.shape[1] * k), args=(x, y_train, rates.clip(1e-6, 1 - 1e-6)),
                   method="L-BFGS-B", jac=True, options={"maxiter": 80})
    if not fit.success and fit.status != 1:  # Hitting the fixed iteration budget is allowed.
        raise ValueError(f"LearnedMap optimization failed: {fit.message}")
    membership = softmax(x_eval @ fit.x.reshape(x.shape[1], k), axis=1)
    return (membership @ rates).argmax(axis=1)
