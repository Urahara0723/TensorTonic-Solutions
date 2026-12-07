import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    rng = np.random.default_rng(seed)

    if shuffle:
        indices = rng.permutation(N)
    else:
        indices = np.arange(N)

    split = np.array_split(indices, k)

    result = []

    for i in range(k):
        val_idx = split[i]
        train_idx = np.concatenate(split[:i] + split[i+1:])

        result.append({
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist()
        })

    return result