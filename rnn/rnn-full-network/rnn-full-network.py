import torch

def vanilla_rnn(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, W_hy: torch.Tensor, b_h: torch.Tensor,
                b_y: torch.Tensor) -> dict:
    """
    Returns a dictionary with outputs of shape (N, T, O) and final_hidden_state of shape (N, H), both with the dtype of X.
    """
    N, T, D = X.shape
    h_prev = h_0
    Output = []
    
    for t in range(T):
        x_t = X[:,t,:]
        h_t = torch.tanh(x_t@W_xh.T + h_prev@W_hh.T + b_h)

        output = h_t@W_hy.T + b_y
        Output.append(output)
        h_prev = h_t

    Output = torch.stack(Output, dim = 1)
    
    return {"outputs":Output,
           "final_hidden_state":h_prev}
