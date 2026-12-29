def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    centroids = initial_centroids.copy()

    for _ in range(max_iterations):
        clusters = [[] for i in range(k)]

        # assign point to nearest clusters
        for point in points:
            distance = [
                sum((point[j] - centroids[i][j]) ** 2
                for j in range(len(point)))
                for i in range(k)
            ]
            clusters_idx = distance.index(min(distance))
            clusters[clusters_idx].append(point)

        # update clusters
        new_centroid = []

        for i in range(k):
            if clusters[i]:
                centroid = tuple(
                    sum(x[j] for x in clusters[i]) / len(clusters[i])
                    for j in range(len(points[0]))
                )
            else:
                centroid = centroids[i]

            new_centroid.append(centroid)

        # check convergence
        if new_centroid == centroids:
            break
        
        centroids = new_centroid

    return centroids