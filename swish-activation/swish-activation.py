import numpy as np

def swish(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x = np.asarray(x, dtype = float)
    sigmoid = 1/(1 + np.exp(-x))
    
    return x*sigmoid