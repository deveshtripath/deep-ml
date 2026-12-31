import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    # Your code here
    n, d = X.shape

    loss = 0
    for i in range(n):
        loss += (y_true[i] - X[i] @ w) ** 2

    ridge_l = 0
    for i in range(d):
        ridge_l += w[i] ** 2
    
    ridge_l *= alpha


    return (loss / n) + ridge_l

