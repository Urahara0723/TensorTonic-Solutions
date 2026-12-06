
import numpy as np

def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """

    d = len(points)
    J = len(centroids)

    assignment = []

    for i in range(d):
        distance = []

        for j in range(J):
            dist = np.sum((np.array(points[i]) - np.array(centroids[j]))**2)
            distance.append(dist)

        assignment.append(np.argmin(distance))

    return assignment
