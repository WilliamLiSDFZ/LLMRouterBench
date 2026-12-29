"""Train a 64-unit multilabel classifier for 30 epochs."""

import numpy as np
from sklearn.neural_network import MLPClassifier


def predict(x_train, y_train, x_eval, seed):
    mlp = MLPClassifier(hidden_layer_sizes=(64,), random_state=seed)
    for _ in range(30):
        mlp.partial_fit(x_train, y_train, classes=np.arange(y_train.shape[1]))
    return mlp.predict_proba(x_eval).argmax(axis=1)
