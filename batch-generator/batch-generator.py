
import numpy as np

def batch_generator(X: list, y: list, batch_size: int, seed: int = 42, drop_last: bool = False):
    """
    Returns a generator of (X_batch, y_batch) tuples.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    N = len(X)

    if len(y) != N:
        raise ValueError("X and y must have the same number of samples")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(N)

    for i in range(0, N, batch_size):

        batch_indices = indices[i:i + batch_size]

        if drop_last and len(batch_indices) < batch_size:
            break

        X_batch = X[batch_indices]
        y_batch = y[batch_indices]

        yield X_batch, y_batch
