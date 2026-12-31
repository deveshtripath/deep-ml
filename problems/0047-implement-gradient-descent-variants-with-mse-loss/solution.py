import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    
    m, n = X.shape

    weight_new = weights.copy()

    for epoch in range(n_epochs):
        if method == "batch":

            grad = (2 / m) * X.T @ (X @ weight_new - y)
            weight_new = weight_new - learning_rate * grad
            
        
        elif method == "stochastic":
            for i in range(m):
                Xi = X[i:i+1]
                yi = y[i:i+1]

                grad = 2 * Xi.T @ (Xi @ weight_new - yi)
                weight_new = weight_new - learning_rate * grad


        elif method == "mini_batch":
            for start in range(0, m, batch_size):
                end = start + batch_size

                Xb = X[start:end]
                yb = y[start:end]

                k = len(Xb)

                grad = (2 / k) * Xb.T @ (Xb @ weight_new - yb)
                weight_new = weight_new - learning_rate * grad
    return weight_new
