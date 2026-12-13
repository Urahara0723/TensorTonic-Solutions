import numpy as np

def triplet_loss(anchor: list, positive: list, negative: list, margin: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    anchor = np.asarray(anchor, dtype = float)
    positive = np.asarray(positive, dtype = float)
    negative = np.asarray(negative, dtype = float)
    d_ap = np.sum((anchor - positive)**2, axis = -1)
    d_an = np.sum((anchor - negative)**2, axis = -1)
    Loss = np.maximum(0, d_ap - d_an + margin)
    return np.mean(Loss).item()