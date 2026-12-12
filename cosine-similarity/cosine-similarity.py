import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """

    a = np.asarray(a, dtype = float)
    b = np.asarray(b, dtype = float)

    a_2 = np.dot(a,a)
    b_2 = np.dot(b,b)

    if a_2 == 0 or b_2 ==0:
        cosine = 0.0
    else:
        cosine = np.dot(a,b)/np.sqrt(a_2*b_2)
    return cosine