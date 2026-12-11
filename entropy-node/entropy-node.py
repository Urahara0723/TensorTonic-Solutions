import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    N = len(y)
    y = np.asarray(y, dtype = float)
    classes, counts = np.unique(y, return_counts = True)
    p = counts/N
    H = -np.sum(p*np.log2(p))
    return H.item()