import numpy as np

def classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    average: str = "micro",
    pos_label: int = 1
) -> dict:

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = float(np.mean(y_true == y_pred))
    classes = np.unique(np.concatenate((y_true, y_pred)))

    # Micro averaging
    if average == "micro":
        precision = recall = f1 = accuracy

    # Macro and weighted averaging
    elif average in ("macro", "weighted"):
        precisions = []
        recalls = []
        f1_scores = []
        supports = []

        for c in classes:
            TP = np.sum((y_true == c) & (y_pred == c))
            FP = np.sum((y_true != c) & (y_pred == c))
            FN = np.sum((y_true == c) & (y_pred != c))

            precision = TP / (TP + FP) if TP + FP != 0 else 0.0
            recall = TP / (TP + FN) if TP + FN != 0 else 0.0
            f1 = 2 * TP / (2 * TP + FP + FN) if 2 * TP + FP + FN != 0 else 0.0

            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            supports.append(TP + FN)

        if average == "macro":
            precision = np.mean(precisions)
            recall = np.mean(recalls)
            f1 = np.mean(f1_scores)

        else:
            precision = np.average(precisions, weights=supports)
            recall = np.average(recalls, weights=supports)
            f1 = np.average(f1_scores, weights=supports)

    # Binary averaging
    elif average == "binary":
        TP = np.sum((y_true == pos_label) & (y_pred == pos_label))
        FP = np.sum((y_true != pos_label) & (y_pred == pos_label))
        FN = np.sum((y_true == pos_label) & (y_pred != pos_label))

        precision = TP / (TP + FP) if TP + FP != 0 else 0.0
        recall = TP / (TP + FN) if TP + FN != 0 else 0.0
        f1 = 2 * TP / (2 * TP + FP + FN) if 2 * TP + FP + FN != 0 else 0.0

    else:
        raise ValueError("Invalid averaging method")

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }