"""Single-choice Performance evaluation with equal dataset weights."""

import numpy as np


def evaluate(predictions, scores, datasets):
    predictions = np.asarray(predictions)
    datasets = np.asarray(datasets)
    n, n_models = scores.shape
    if predictions.shape != (n,) or predictions.dtype.kind not in "iu":
        raise ValueError("Expected exactly one integer model ID per query")
    if np.any(predictions < 0) or np.any(predictions >= n_models):
        raise ValueError("Model ID outside the configured model pool")
    if datasets.shape != (n,) or n == 0:
        raise ValueError("Dataset IDs and score rows must match and be nonempty")
    selected = scores[np.arange(n), predictions]
    per_dataset = {str(d): float(selected[datasets == d].mean(dtype=np.float64))
                   for d in np.unique(datasets)}
    return {"avg_acc": float(np.mean(list(per_dataset.values()))), **per_dataset}
