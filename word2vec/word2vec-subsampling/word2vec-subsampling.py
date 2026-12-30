import torch

def subsample_keep_probs(counts: torch.Tensor,
                         t: float = 1e-5) -> torch.Tensor:
    """
    Returns the float64 keep probability for every vocabulary word.
    """
    freq = counts/torch.sum(counts)
    p_d = torch.sqrt(t/freq)
    p_k = torch.clamp(p_d, max=1.0)
    
    return p_k