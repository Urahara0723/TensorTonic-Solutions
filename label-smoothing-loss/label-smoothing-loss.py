import numpy as np

def label_smoothing_loss(predictions: list, target: int, epsilon: float) -> float:
    
    
    N = len(predictions)
    predictions = np.asarray(predictions, dtype=float)

    # Create smoothed target distribution
    sf = np.full(N, epsilon / N)
    sf[target] += 1 - epsilon

    # Prevent log(0)
    predictions = np.clip(predictions, 1e-12, 1.0)

    # Calculate cross-entropy loss
    Loss = -np.sum(sf * np.log(predictions))

    return Loss.item()