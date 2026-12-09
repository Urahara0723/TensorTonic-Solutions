import numpy as np

def winsorize(values: list, lower_pct: float, upper_pct: float) -> list:
    """
    Returns values clipped to the interpolated percentile bounds.
    """
    n = len(values)
    values = np.asarray(values, dtype = float)
    percentile_lower = np.percentile(values,lower_pct)
    percentile_upper = np.percentile(values,upper_pct)
   
    return np.clip(values, percentile_lower, percentile_upper)