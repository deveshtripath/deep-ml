import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    
    data = (data - data.mean(axis=0)) / data.std(axis=0)

    covarience = np.cov(data, rowvar = False)

    eigenvalues, eigenvectors = np.linalg.eigh(covarience)
    
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices]
    # print(eigenvalues, eigenvectors)

    components = eigenvectors[:, :k]
    # print(components)

    for i in range(k):
        first_nonzero = np.flatnonzero(
            np.abs(components[:, i]) > 1e-12
        )

        if len(first_nonzero) > 0:
            idx = first_nonzero[0]

            if components[idx, i] < 0:
                components[:, i] *= -1
    
    return components
