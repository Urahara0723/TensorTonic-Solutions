import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x = np.asarray(x, dtype = float)
    if rng is None:
        random = np.random.random(x.shape)
    else:
        random = rng.random(x.shape)

    retain = random < 1-p
    dropout_pattern = retain/(1-p)
    output = x*dropout_pattern
    return (output, dropout_pattern)