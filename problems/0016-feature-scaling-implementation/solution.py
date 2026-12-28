import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here
    std_d, nor_data = [], []

    for x in range(len(data)):
        l = []
        for y in range(len(data[x])):
            std = float(np.std(data[:,y]))
            mean = np.mean(data[:,y])
            l.append(round((data[x][y]-mean)/std, 4))
        std_d.append(l)

    for x in range(len(data)):
        l = []
        for y in range(len(data[x])):
            min = np.min(data[:, y])
            max = np.max(data[:, y])
            l.append(round((data[x][y]-min)/(max - min), 4))
        nor_data.append(l)
    
    return std_d, nor_data