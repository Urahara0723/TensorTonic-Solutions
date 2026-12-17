import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """
    Returns the area as a float.
    """
    N = len(fpr)
    fpr = np.asarray(fpr, dtype = float)
    tpr = np.asarray(tpr, dtype = float)

    auc = 0

    for i in range(N-1):
        auc += np.sum((fpr[i+1] - fpr[i])*(0.5*(tpr[i]+tpr[i+1])))

    return auc