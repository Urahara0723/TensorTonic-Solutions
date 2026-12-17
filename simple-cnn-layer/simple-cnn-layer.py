import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    x = np.asarray(x, dtype = float)
    W = np.asarray(W, dtype = float)
    b = np.asarray(b, dtype = float)

    N, C_in, H, width = x.shape
    C_out, _, K_H, K_W = W.shape

    out_H = H - K_H + 1
    out_w = width - K_W + 1

    output = np.zeros((N, C_out, out_H, out_w))

    for n in range(N):
        for c in range(C_out):
            for i in range(out_H):
                for j in range(out_w):
                    output[n,c,i,j] = np.sum(x[n,:,i: i+K_H, j: j+ K_W]*W[c]) + b[c]
                    
    
    return output