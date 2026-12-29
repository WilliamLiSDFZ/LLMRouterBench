"""Fit a logistic success predictor per model."""

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


def predict(x_train, y_train, x_eval):
    lr = OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(x_train, y_train)
    return lr.predict_proba(x_eval).argmax(axis=1)
