"""Select one model by training accuracy with equal weight per dataset."""

import numpy as np


def predict(y_train, train_datasets, n_queries):
    means = [y_train[train_datasets == d].mean(axis=0) for d in np.unique(train_datasets)]
    return np.full(n_queries, np.mean(means, axis=0).argmax())
