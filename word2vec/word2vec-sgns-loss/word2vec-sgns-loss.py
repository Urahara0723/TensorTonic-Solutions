import torch
import torch.nn.functional as F

def sgns_loss(center_vec: torch.Tensor, pos_vec: torch.Tensor,
              neg_vecs: torch.Tensor) -> torch.Tensor:

    first = -torch.log(torch.sigmoid(pos_vec @ center_vec))

    rows, columns = neg_vecs.shape

    second = torch.tensor(0.0, dtype=torch.float64)

    for i in range(rows):
        second += -torch.log(
            torch.sigmoid(-(neg_vecs[i, :] @ center_vec))
        )

    loss = first + second

    return loss.to(torch.float64)