import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    x = np.asarray(x, dtype=float)

    erf = np.vectorize(math.erf, otypes=[float])

    Gelu = (x * (1 + erf(x / math.sqrt(2)))) / 2

    return Gelu