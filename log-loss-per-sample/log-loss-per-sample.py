import math
import numpy as np

def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    """
    Returns a list of loss values.
    """
    y_true = np.asarray(y_true, dtype = float)
    y_pred = np.asarray(y_pred, dtype = float)

    p = np.clip(y_pred, eps, 1-eps)
    Loss = -(y_true*np.log(p)+(1-y_true)*np.log(1-p))
    return Loss.tolist()