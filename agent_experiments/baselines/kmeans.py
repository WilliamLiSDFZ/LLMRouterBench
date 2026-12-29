"""Learn one winning model per cluster and route by Euclidean distance."""

import numpy as np
from sklearn.cluster import KMeans


def fit(x_train, y_train, seed):
    km = KMeans(n_clusters=64, n_init=10, random_state=seed).fit(x_train)
    winners = np.array([y_train[km.labels_ == k].mean(axis=0).argmax()
                        for k in range(km.n_clusters)])
    return km, winners


def predict(km, winners, x_eval):
    return winners[km.predict(x_eval)]
