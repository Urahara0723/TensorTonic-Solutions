import numpy as np

def roc_curve(y_true: list, y_score: list) -> dict:
    """
    Returns a dictionary with fpr, tpr, and thresholds.
    """
    y_true = np.asarray(y_true, dtype = float)
    y_score = np.asarray(y_score, dtype = float)
    
    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    sort = np.argsort(y_score)[::-1]

    y_true = y_true[sort]
    y_score = y_score[sort]

    TP = 0
    FP = 0
    tpr = [0.0]
    fpr = [0.0]
    threshold = [np.inf]

    unique_scores = np.unique(y_score)[::-1]

    for score in unique_scores:
        mask = y_score == score

        TP += np.sum(y_true[mask] == 1)
        FP += np.sum(y_true[mask] == 0)

        tpr.append(TP / P)
        fpr.append(FP / N)
        threshold.append(score)

    return {
        "fpr": np.asarray(fpr),
        "tpr": np.asarray(tpr),
        "thresholds": np.asarray(threshold)
    }
    
    