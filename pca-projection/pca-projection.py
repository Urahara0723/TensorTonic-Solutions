import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    X = np.asarray(X)
    mean = np.mean(X, axis = 0)
    n = X.shape[0]
    Centered = X - mean
    cov = (Centered.T@Centered)/(n-1)
    eigen_values, eigen_vectors = np.linalg.eigh(cov)
    eigen_values, eigen_vectors = np.linalg.eigh(cov)

    # Sort eigenvalues in descending order
    indices = np.argsort(eigen_values)[::-1]

    eigen_values = eigen_values[indices]
    eigen_vectors = eigen_vectors[:, indices]

    # Select top k eigenvectors
    top_components = eigen_vectors[:, :k]

    # Project centered data
    projected = Centered @ top_components

    return projected.tolist()
    
    