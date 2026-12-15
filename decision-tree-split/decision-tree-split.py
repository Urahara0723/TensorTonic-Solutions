import numpy as np

def decision_tree_split(X: list, y: list) -> list:

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    D_x = X.shape[1]

    best_score = float("inf")
    best_feature = None
    best_threshold = None

    for i in range(D_x):

        values = np.unique(X[:, i])
        threshold = (values[:-1] + values[1:]) / 2

        for t in threshold:

            left_mask = X[:, i] <= t
            right_mask = X[:, i] > t

            y_left = y[left_mask]
            y_right = y[right_mask]

            N_L = y_left.shape[0]
            N_R = y_right.shape[0]

            if N_L == 0 or N_R == 0:
                continue

            _, counts_L = np.unique(y_left, return_counts=True)
            p_l = counts_L / N_L

            _, counts_R = np.unique(y_right, return_counts=True)
            p_r = counts_R / N_R

            S_L = 1 - np.sum(p_l**2)
            S_R = 1 - np.sum(p_r**2)

            S_split = (N_L*S_L + N_R*S_R) / (N_L + N_R)

            if S_split < best_score:
                best_score = S_split
                best_feature = i
                best_threshold = float(t)

    return [best_feature, best_threshold]