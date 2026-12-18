import numpy as np

def silhouette_score(X: list, labels: list[int]) -> float:
    """
    Returns the mean Silhouette Score as a Python float.
    """
    N = len(X)
    X = np.asarray(X, dtype = float)
    labels = np.asarray(labels)

    dist = np.sqrt(np.sum((X[:,None,:] - X[None,:,:])**2, axis = -1))

    a = np.zeros(N)

    for i in range(N):
        mask = labels == labels[i]
        mask[i] = False

        if np.any(mask):
            a[i] = np.mean(dist[i][mask])

    b = np.full(N, np.inf)
    unique_labels = np.unique(labels)

    for i in range(N):
        for cluster in unique_labels:

            if cluster == labels[i]:
                continue

            mask = labels == cluster
            avg_dist = np.mean(dist[i][mask])

            b[i] = min(b[i], avg_dist)
        
    denom = np.maximum(a, b)
    s = np.divide(b - a, denom, out=np.zeros(N), where=denom != 0)

    for i in range(N):
        if np.sum(labels == labels[i]) == 1:
            s[i] = 0.0

    return float(np.mean(s))