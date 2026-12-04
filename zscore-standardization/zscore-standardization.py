import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    X = np.asarray(X)
    mean = np.mean(X, axis = axis, keepdims = True)
    std = np.std(X, axis = axis, keepdims = True)
    
    if std.all() == 0:
       z = (X - mean)/(std + eps)
    else:
        z = (X - mean)/(std)
    return z