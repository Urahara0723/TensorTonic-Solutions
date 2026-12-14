import numpy as np

def knn_distance(X_train: list, X_test: list, k: int) -> np.ndarray:
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    # Handle 1D inputs
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)

    if X_test.ndim == 1:
        X_test = X_test.reshape(-1, 1)

    # Calculate pairwise Euclidean distances
    diff = X_test[:, np.newaxis, :] - X_train[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))

    # Get indices of k nearest neighbours
    indices = np.argsort(dist, axis=-1, kind="stable")[:, :k]

    # Pad with -1 if k exceeds available training samples
    if k > X_train.shape[0]:
        missing = k - X_train.shape[0]
        indices = np.pad(
            indices,
            ((0, 0), (0, missing)),
            mode="constant",
            constant_values=-1
        )

    return indices