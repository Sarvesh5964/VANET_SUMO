import pandas as pd
import numpy as np

input_file = "dataset/100_25.csv"

df = pd.read_csv(input_file)

# Find the timestep containing the maximum number of vehicles
vehicle_counts = df.groupby("time")["vehicle_id"].nunique()
time = vehicle_counts.idxmax()

# Select vehicles at that timestep
vehicles = df[df["time"] == time].copy()

positions = vehicles[["x", "y"]].values

# Calculate pairwise distances
dx = positions[:, 0][:, np.newaxis] - positions[:, 0][np.newaxis, :]
dy = positions[:, 1][:, np.newaxis] - positions[:, 1][np.newaxis, :]

distance_matrix = np.sqrt(dx**2 + dy**2)

print("Selected timestep:", time)
print("Number of vehicles:", len(vehicles))
print("\nDistance Matrix:")
print(distance_matrix)