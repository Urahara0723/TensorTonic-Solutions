import numpy as np
def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    X = np.asarray(X, dtype =float)
    H, W = X.shape
    H_out = (H - pool_size)//stride + 1
    W_out = (W - pool_size)//stride + 1

    output = np.empty((H_out,W_out))

    for i in range(H_out):
        for j in range(W_out):
            output[i,j] = np.max(X[i*stride:i*stride+pool_size,j*stride:j*stride+pool_size])
    return output