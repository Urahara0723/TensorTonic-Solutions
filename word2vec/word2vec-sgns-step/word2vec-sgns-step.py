import torch

def sgns_sgd_step(W_in: torch.Tensor, W_out: torch.Tensor,
                  center_id: int, pos_id: int,
                  neg_ids: torch.Tensor, lr: float) -> dict:

    W_in = W_in.to(torch.float64).clone()
    W_out = W_out.to(torch.float64).clone()

    # 1. Extract embeddings
    v_c = W_in[center_id]
    u_o = W_out[pos_id]
    u_i = W_out[neg_ids]

    # 2. Calculate scores
    s_o = v_c @ u_o
    s_i = u_i @ v_c

    # 3. Calculate gradients
    d_uo = (torch.sigmoid(s_o) - 1) * v_c

    d_ui = torch.sigmoid(s_i).unsqueeze(1) * v_c

    d_vc = (torch.sigmoid(s_o) - 1) * u_o + \
           torch.sum(torch.sigmoid(s_i).unsqueeze(1) * u_i, dim=0)

    # 4. Update centre embedding
    W_in[center_id] -= lr * d_vc

    # 5. Update positive embedding
    W_out[pos_id] -= lr * d_uo

    # 6. Update negative embeddings
    for i in range(len(neg_ids)):
        W_out[neg_ids[i]] -= lr * d_ui[i]

    return {
        "W_in": W_in,
        "W_out": W_out
    }