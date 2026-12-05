import numpy as np

def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    N = len(y)
    y = np.asarray(y)
    if num_classes is None:
        K = np.max(y) + 1
    else:
        K = num_classes
    matrix = np.zeros((N,K))

    rows = np.arange(N)
    matrix[rows, y] = 1
    
    return matrix