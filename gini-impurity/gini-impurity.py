import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    N_L = len(y_left)
    N_R = len(y_right)

    N = N_L + N_R

    y_left = np.asarray(y_left, dtype = float)
    y_right = np.asarray(y_right, dtype = float)

    a, n_l = np.unique(y_left, return_counts = True)
    p_l = n_l/N_L
    b, n_r = np.unique(y_right, return_counts = True)
    p_r = n_r/N_R

    if N_L == 0 and N_R == 0:
        G_split = 0

    else:
        G_SL = 1 - np.sum(p_l**2)
        G_SR = 1 - np.sum(p_r**2)
        G_split = (N_L*G_SL)/N + (N_R*G_SR)/N
    
    return G_split