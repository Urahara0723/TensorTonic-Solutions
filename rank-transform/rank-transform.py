import numpy as np

def rank_transform(values: list) -> list:
    """
    Returns the one-based average rank of every value.
    """
    x = np.asarray(values, dtype=float)
    ranks = []

    for value in x:
        smaller = np.sum(x < value)
        equal = np.sum(x == value)

        # Calculate average rank
        average = float(smaller + (1 + equal)/2)

        # Append rank to ranks
        ranks.append(average)

    return ranks