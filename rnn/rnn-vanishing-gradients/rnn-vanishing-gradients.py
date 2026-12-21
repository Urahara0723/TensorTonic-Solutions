import torch

def compute_gradient_norm_decay(T: int, W_hh: torch.Tensor) -> torch.Tensor:
    """
    Returns a tensor with shape (T,) and the dtype of W_hh holding the spectral norm of W_hh raised to the powers 0 through T - 1.
    """
    rho = torch.max(torch.linalg.svdvals(W_hh))
    g = []

    for k in range(T):
        g_k = rho**k
        g.append(g_k)
    return torch.stack(g)
