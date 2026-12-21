import math

def cosine_embedding_loss(x1: list, x2: list, label: int, margin: float) -> float:

    dot_product = sum(a * b for a, b in zip(x1, x2))

    norm_x1 = math.sqrt(sum(a**2 for a in x1))
    norm_x2 = math.sqrt(sum(b**2 for b in x2))

    cosine = dot_product / (norm_x1 * norm_x2)

    if label == 1:
        L = 1 - cosine
    elif label == -1:
        L = max(0, cosine - margin)

    return float(L)