"""Choose the best model on the 32 nearest training questions."""

from sklearn.neighbors import NearestNeighbors


def predict(x_train, y_train, x_eval):
    knn = NearestNeighbors(n_neighbors=32, metric="cosine").fit(x_train)
    neighbors = knn.kneighbors(x_eval, return_distance=False)
    return y_train[neighbors].mean(axis=1).argmax(axis=1)
