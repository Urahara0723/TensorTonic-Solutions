import numpy as np

def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    w = np.asarray(w, dtype = float)
    g = np.asarray(g, dtype = float)
    G = np.asarray(G, dtype = float)

    G_new = G + g*g

    w_new = w - (lr*g)/(np.sqrt(G_new + eps))
    return {"new_w": w_new,
           "new_G":G_new}