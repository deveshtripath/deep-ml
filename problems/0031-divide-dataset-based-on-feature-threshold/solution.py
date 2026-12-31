import numpy as np

def divide_on_feature(X, feature_i, threshold):
    # Your code here
    n, m = X.shape

    take, not_take = [], []

    for i in range(n):
        if X[i][feature_i] < threshold:
            not_take.append(X[i])
        else:
            take.append(X[i])
    
    return [np.array(take), np.array(not_take)]