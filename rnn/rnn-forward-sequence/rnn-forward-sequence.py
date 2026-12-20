import torch

def rnn_forward(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, b_h: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_states of shape (N, T, H) and final_hidden_state of shape (N, H), both with the dtype of X.
    """

    N, T, D = X.shape

    Hidden = []
    h_prev = h_0

    for t in range(T):

        # Extract current time step
        x_t = X[:,t,:]

        # Calculate new hidden state with tanh
        h_t = torch.tanh(x_t@W_xh.T + h_prev@W_hh.T + b_h)

        # Store hidden state
        Hidden.append(h_t)

        # Update previous hidden state
        h_prev = h_t

    # Combine hidden states along time dimension
    hidden_states = torch.stack(Hidden, dim=1)

    return {
        "hidden_states": hidden_states,
        "final_hidden_state": h_prev
    }
