import torch
import torch.nn.functional as F


def clip_loss_with_hard_negatives(image_emb: torch.Tensor, text_emb: torch.Tensor, hard_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Returns the contrastive loss with extra wrong captions, as a 0-dimensional tensor.
    """
    normalized_image = F.normalize(image_emb, dim=1)
    normalized_text = F.normalize(text_emb, dim=1)
    normalized_hard = F.normalize(hard_emb, dim=1)
    all_text = torch.cat((normalized_text, normalized_hard),dim=0)
    similarity_i_t = (normalized_image@all_text.T)/temperature
    similarity_t_i = (normalized_text@normalized_image.T)/temperature
    N = image_emb.shape[0]
    labels = torch.arange(N)
    Loss_it = F.cross_entropy(similarity_i_t,labels)
    Loss_ti = F.cross_entropy(similarity_t_i,labels)
    avg_loss = (Loss_it + Loss_ti) / 2
    
    return avg_loss
