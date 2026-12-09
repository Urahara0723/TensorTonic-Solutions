import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    N = len(y_true)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=float)

    loss = []

    for i in range(N):
        L = -np.log(y_pred[i][y_true[i]])
        loss.append(L)

    avg_loss = np.mean(loss)

    return avg_loss.item()