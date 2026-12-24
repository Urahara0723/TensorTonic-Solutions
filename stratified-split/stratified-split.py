import numpy as np

def stratified_split(X: list, y: list, test_size: float = 0.2, seed: int = 42) -> dict:
    """
    Returns a dictionary with X_train, X_test, y_train, and y_test.
    """
    X = np.asarray(X, dtype = float)
    y = np.asarray(y, dtype = float)
    rng = np.random.default_rng(seed)

    classes, counts = np.unique(y, return_counts = True)

    train_indices = []
    test_indices = []

    for c in classes:
        indices = np.where(y == c)[0]
        shuffle = rng.permutation(indices)
        n_test = round(len(indices) * test_size)

        test_indices.extend(shuffle[:n_test])
        train_indices.extend(shuffle[n_test:])

    train_indices = np.sort(np.asarray(train_indices, dtype=int))
    test_indices = np.sort(np.asarray(test_indices, dtype=int))
    
    return {"X_train": X[train_indices], "X_test": X[test_indices], "y_train": y[train_indices], "y_test": y[test_indices]}