"""EmbedLLM (Zhuang et al., ICLR 2025, §4.3). Train on all model labels per question."""

import numpy as np
from scipy.special import expit


def predict(x_train, y_train, train_groups, x_eval, seed, dim=16):
    rng = np.random.default_rng(seed)
    d, m = x_train.shape[1], y_train.shape[1]
    # A single binary logit equals the difference of the two classifier logits.
    proj = rng.normal(0, 1 / np.sqrt(d), (d + 1, dim))
    models = rng.normal(0, 1 / np.sqrt(dim), (m, dim))
    weight, bias = np.ones(dim), np.zeros(1)
    params = [proj, models, weight, bias]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(30):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), 128):
            idx = order[start:start + 128]
            noisy = x_train[idx] + rng.normal(0, 0.01, (len(idx), d))
            x = np.column_stack((noisy, np.ones(len(idx))))
            q = x @ proj
            logits = (q * weight) @ models.T + bias
            error = (expit(logits) - y_train[idx]) / logits.size
            upstream = error @ models
            grads = [x.T @ (upstream * weight), error.T @ (q * weight),
                     (upstream * q).sum(axis=0), error.sum()]
            # Adam, with one update per batch of questions.
            step += 1
            for p, g, a, v in zip(params, grads, first, second):
                a[:] = 0.9 * a + 0.1 * g
                v[:] = 0.999 * v + 0.001 * g * g
                p -= 0.003 * (a / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)

    q = x_eval @ proj[:-1] + proj[-1]
    return ((q * weight) @ models.T + bias).argmax(axis=1)
