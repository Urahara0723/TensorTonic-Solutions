import torch

def skipgram_pairs(token_ids: torch.Tensor, window: int) -> torch.Tensor:
    """
    Returns the ordered center-context pairs as an int64 tensor.
    """
    N = len(token_ids)
    pairs = []

    for i in range(N):
        start = max(0, i-window)
        end = min(N -1, i+ window)
        for j in range(start, end+1):
            if i != j:
                pairs.append([token_ids[i],
                        token_ids[j]])
    
    return torch.tensor(
        pairs, dtype=torch.int64
    ).reshape(-1, 2)