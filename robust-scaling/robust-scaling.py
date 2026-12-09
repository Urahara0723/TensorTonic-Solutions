import numpy as np

def robust_scaling(values: list) -> list:
    """
    Returns values centered by the median and scaled
    by the interquartile range.
    """
    x = np.asarray(values, dtype=float)

    if len(x) <= 1:
        return np.zeros_like(x).tolist()

    sorted_x = np.sort(x)
    N = len(x)
    mid = N // 2

    Q2 = np.median(sorted_x)

    if N % 2 == 0:
        lower = sorted_x[:mid]
        upper = sorted_x[mid:]
    else:
        lower = sorted_x[:mid]
        upper = sorted_x[mid+1:]

    Q1 = np.median(lower)
    Q3 = np.median(upper)

    IQR = Q3 - Q1

    if IQR != 0:
        x_scaled = (x - Q2) / IQR
    else:
        x_scaled = x - Q2

    return x_scaled.tolist()