import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    g = np.asarray(g, dtype = float)
    g_2 = np.linalg.norm(g)
    if g_2 <= max_norm:
        g_clipped = g
    else:
        g_clipped = (g*max_norm)/g_2
    return g_clipped