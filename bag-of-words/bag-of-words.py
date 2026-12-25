import numpy as np

def bag_of_words_vector(tokens: list, vocab: list) -> np.ndarray:
    """
    Returns a NumPy array with length len(vocab).
    """
    N = len(vocab)
    tokens = np.asarray(tokens)
    vocab = np.asarray(vocab)

    out = []

    for i in range(N):
        count = np.sum(tokens == vocab[i])
        out.append(count)
            
    return out