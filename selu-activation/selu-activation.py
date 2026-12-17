import math
import numpy as np

def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    x = np.asarray(x, dtype = float)
    selu = np.where(x > 0, 1.0507 * x, 1.0507*1.6733*(np.exp(x) - 1) ) 
        
    return selu.tolist()