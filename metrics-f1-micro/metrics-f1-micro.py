import numpy as np
def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    y_true = np.asarray(y_true, dtype = float)
    y_pred = np.asarray(y_pred, dtype = float)
    TP = np.sum(y_true == y_pred)
    FP = np.sum(y_pred != y_true)
    FN = np.sum(y_true != y_pred)
    return (2*TP)/(2*TP + FP + FN)