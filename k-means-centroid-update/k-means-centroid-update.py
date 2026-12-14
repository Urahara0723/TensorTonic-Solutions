def k_means_centroid_update(points: list, assignments: list, k: int) -> list:
    """
    Returns one updated centroid for each cluster.
    """
    N = len(points)
    D = len(points[0])

    centroids = []

    for j in range(k):
        feature_sum = [0.0] * D
        count = 0

        for i in range(N):
            if assignments[i] == j:
                for d in range(D):
                    feature_sum[d] += points[i][d]
                count += 1

        if count > 0:
            centroid = [value / count for value in feature_sum]
        else:
            centroid = [0.0] * D

        centroids.append(centroid)

    return centroids