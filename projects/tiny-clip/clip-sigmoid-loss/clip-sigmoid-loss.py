import torch
import torch.nn.functional as F
import numpy as np


def sigmoid_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, scale: float, bias: float) -> torch.Tensor:
    """
    Returns the pairwise sigmoid loss as a 0-dimensional tensor.
    """
    normalize_image = F.normalize(image_emb, dim = 1)
    normalize_text = F.normalize(text_emb, dim = 1)
    logits = scale*(normalize_image@normalize_text.T) + bias

    N = image_emb.shape[0]
    labels = 2 * torch.eye(N, device=image_emb.device) - 1
    loss = -F.logsigmoid(labels * logits).sum() / N
    
    return loss
