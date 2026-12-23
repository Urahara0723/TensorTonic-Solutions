import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    nk = math.factorial(n)/(math.factorial(k)*math.factorial(n-k))
    Prob_k = nk*(p**k)*((1-p)**(n-k))
    Prob_ik = []
    for i in range(k+1):
        ni = math.factorial(n)/(math.factorial(i)*math.factorial(n-i))
        prob_ik = ni*(p**i)*((1-p)**(n-i))
        Prob_ik.append(prob_ik) 
    Prob_i = sum(Prob_ik)
    return {"pmf":Prob_k,
           "cdf":Prob_i}