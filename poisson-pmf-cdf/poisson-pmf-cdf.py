import math
import numpy as np

def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    pmf = (math.exp(-lam)*lam**k)/math.factorial(k)
    
    cdf = np.sum([
          (math.exp(-lam) * lam**i) / math.factorial(i) for i in range(k + 1)
    ])

    return {"pmf":pmf,
           "cdf":cdf}
    
    