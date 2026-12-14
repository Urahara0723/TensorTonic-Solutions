import numpy as np

def random_forest_vote(predictions: list) -> list:
    """
    Returns the majority-vote label for every sample.
    """
    predictions = np.asarray(predictions)
    N = predictions.shape[1]
    votes = []
    for i in range(N):
         labels , counts = np.unique(predictions[:, i], return_counts = True)
         votes.append(labels[np.argmax(counts)])
        
    
    return votes