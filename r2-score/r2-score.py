import numpy as np

def r2_score(y_true: list, y_pred: list) -> float:
    """
    Returns the coefficient of determination as a Python float.
    """
    y_true = np.asarray(y_true, dtype =float)
    y_pred = np.asarray(y_pred, dtype = float)

    mean = np.mean(y_true)
    SS_res = np.sum((y_true - y_pred)**2)
    SS_tot = np.sum((y_true - mean)**2)
    if SS_tot != 0:
       R_2 = 1 - SS_res/SS_tot
    elif SS_res == 0:
        R_2 = 1
    else:
        R_2 = 0
    return R_2