import numpy as np
import math

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    N = len(x)
    x_bar = np.mean(x)
    s = math.sqrt(np.sum((x-x_bar)**2)/(N-1))
    t = (x_bar - mu0)/(s/math.sqrt(N))
    return t