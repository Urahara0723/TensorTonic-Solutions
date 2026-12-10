import numpy as np

def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    """
    Returns the divergence as a float.
    """
    p = np.asarray(p, dtype = float)
    q = np.asarray(q, dtype = float)

    q = np.clip(q, eps, 1)
    p = np.clip(p, eps, 1)

    div = np.sum(p*np.log(p/(q+eps)))
        
    return div.item()