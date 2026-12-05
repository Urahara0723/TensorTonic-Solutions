import numpy as np

def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    stats = {}

    # Calculate sum and count for each category
    for category, target in zip(categories, targets):

        if category not in stats:
            stats[category] = [0, 0]

        stats[category][0] += target
        stats[category][1] += 1

    # Calculate mean for each category
    means = {}

    for category in stats:
        means[category] = stats[category][0] / stats[category][1]

    # Replace categories with their mean target
    result = [means[category] for category in categories]

    return result