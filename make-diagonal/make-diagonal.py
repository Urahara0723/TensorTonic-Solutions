import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, N).
    """
    v = np.asarray(v)
    N = len(v)
    D = np.zeros((N, N), dtype=v.dtype)

    for i in range(N):
        D[i, i] = v[i]

    return D