import pandas as pd
import numpy as np

features_file = "dataset/features_100_25.csv"
adjacency_file = "dataset/adjacency_100_25.csv"

features = pd.read_csv(features_file).values
adjacency = pd.read_csv(adjacency_file, header=None).values

print("Graph Input Created")
print("Node features shape:", features.shape)
print("Adjacency matrix shape:", adjacency.shape)
print("Number of nodes:", features.shape[0])
print("Features per node:", features.shape[1])
print("Total connections:", np.sum(adjacency))

assert features.shape == (100, 4)
assert adjacency.shape == (100, 100)

print("Graph structure is valid!")