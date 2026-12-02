import torch
import torch.nn.functional as F


def zero_shot_predict(image_emb: torch.Tensor, prompt_emb: torch.Tensor) -> list[int]:
    """
    Returns the predicted class index for every picture.
    """
    normalized_image = F.normalize(image_emb, dim=1)
    normalized_prompt = F.normalize(prompt_emb, dim=2)
    avg_prompts = torch.mean(normalized_prompt, dim=1)
    avg_normalized_prompts = F.normalize(avg_prompts, dim=1)
    similarity = normalized_image@avg_normalized_prompts.T
    pred = torch.argmax(similarity, dim=1)
    return pred.tolist()
