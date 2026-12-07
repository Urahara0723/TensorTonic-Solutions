import numpy as np

def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    X = np.asarray(X, dtype = float)
    
    miss_mean = np.nanmean(X, axis = 0)
    
    miss_median = np.nanmedian(X, axis = 0)

    mask = np.isnan(X)

    if strategy == "mean":
       impute = np.where(mask, np.nan_to_num(miss_mean), X)   
    elif strategy == "median":
        impute = np.where(mask, np.nan_to_num(miss_median), X)
    else:
        impute is None
    return impute