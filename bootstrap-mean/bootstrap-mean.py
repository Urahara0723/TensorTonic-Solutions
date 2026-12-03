import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """

    rng = np.random.default_rng(seed)
    mean = []
    for i in range(n_bootstrap):
        sample = rng.choice(x, size=len(x), replace=True)
        mean.append(np.mean(sample))
    
    bootstrap_mean = np.mean(mean)
    alpha = (1 - ci)/2
    lower = np.percentile(mean,alpha*100)
    upper = np.percentile(mean,(1-alpha)*100)
    
    return {"bootstrap_mean":bootstrap_mean,
           "lower":lower,
           "upper":upper}