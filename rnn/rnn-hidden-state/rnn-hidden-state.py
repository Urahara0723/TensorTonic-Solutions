import torch

def init_hidden(batch_size: int, hidden_dim: int) -> torch.Tensor:
    """
    Returns a zero hidden-state tensor with shape (batch_size, hidden_dim) and dtype float32 or float64.
    """
    hidden = torch.zeros(batch_size, hidden_dim, dtype = float)
    return hidden