import math

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity.
    """
    H = 0
    for i in range(len(actual_tokens)):
        p = prob_distributions[i][actual_tokens[i]]
        H += (math.log(p))
    H1 = -H/len(actual_tokens)
    pp = math.exp(H1)
    
    return pp