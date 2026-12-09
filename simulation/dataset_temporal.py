import os
import argparse
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

def load_temporal_graph_data(scenario, window_size=5, communication_range=100.0):
    """
    Extracts consecutive temporal snapshots using the largest stable set of
    vehicles present in every timestep of the selected window,
    returning:
    - x_seq: [num_nodes, window_size, in_channels] tensor
    - edge_index: [2, num_edges] PyG tensor for the final snapshot in window
    - adjacency: [num_nodes, num_nodes] binary numpy array
    - raw_features: [num_nodes, in_channels] features of current snapshot
    """
    csv_path = f"dataset/{scenario}.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")

    df = pd.read_csv(csv_path)

    # Find consecutive window_size timesteps maximizing common active vehicles
    times = sorted(df["time"].unique())
    max_common = 0
    best_window = None
    best_vehicles = None

    for i in range(len(times) - window_size + 1):
        w_times = times[i:i + window_size]
        veh_sets = [set(df[df["time"] == t]["vehicle_id"]) for t in w_times]
        common = sorted(list(set.intersection(*veh_sets)))
        if len(common) > max_common:
            max_common = len(common)
            best_window = w_times
            best_vehicles = common

    if max_common == 0 or best_window is None:
        raise ValueError(f"Could not find valid temporal window for scenario {scenario}")

    selected_times = best_window
    final_time = selected_times[-1]

    # Gather feature sequences for the common vehicles: [num_nodes, window_size, 6]
    # Features: x, y, speed, angle, acceleration, neighbor_changes
    node_features_seq = []
    prev_snap = None
    prev_adj = None

    for t_idx, t in enumerate(selected_times):
        snap = df[(df["time"] == t) & (df["vehicle_id"].isin(best_vehicles))].sort_values("vehicle_id").reset_index(drop=True)
        pos = snap[["x", "y"]].values
        speeds = snap["speed"].values
        angles = snap["angle"].values

        # Compute acceleration (delta speed / delta t assuming dt=1s)
        if prev_snap is not None:
            dt = max(1.0, float(t - selected_times[t_idx - 1]))
            accel = (speeds - prev_snap["speed"].values) / dt
        else:
            accel = np.zeros_like(speeds)

        # Compute neighbor change rate
        dx = pos[:, 0][:, np.newaxis] - pos[:, 0][np.newaxis, :]
        dy = pos[:, 1][:, np.newaxis] - pos[:, 1][np.newaxis, :]
        dist = np.sqrt(dx**2 + dy**2)
        adj = (dist <= communication_range).astype(int)
        np.fill_diagonal(adj, 0)

        if prev_adj is not None:
            # Neighbor changes: symmetric difference of adjacency rows
            n_changes = np.sum(np.abs(adj - prev_adj), axis=1)
        else:
            n_changes = np.zeros(len(best_vehicles))

        feat = np.column_stack([pos[:, 0], pos[:, 1], speeds, angles, accel, n_changes])
        node_features_seq.append(feat)
        prev_snap = snap
        prev_adj = adj

    # Shape: [T, N, F] -> transpose to [N, T, F]
    node_features_seq = np.array(node_features_seq) # [T, N, F]
    node_features_seq = np.transpose(node_features_seq, (1, 0, 2)) # [N, T, F]

    # Normalize features across dataset
    mean = np.mean(node_features_seq, axis=(0, 1), keepdims=True)
    std = np.std(node_features_seq, axis=(0, 1), keepdims=True) + 1e-6
    norm_seq = (node_features_seq - mean) / std

    # Adjacency for the primary snapshot
    final_snap = df[(df["time"] == final_time) & (df["vehicle_id"].isin(best_vehicles))].sort_values("vehicle_id").reset_index(drop=True)
    pos = final_snap[["x", "y"]].values
    dx = pos[:, 0][:, np.newaxis] - pos[:, 0][np.newaxis, :]
    dy = pos[:, 1][:, np.newaxis] - pos[:, 1][np.newaxis, :]
    dist = np.sqrt(dx**2 + dy**2)

    adjacency = (dist <= communication_range).astype(int)
    np.fill_diagonal(adjacency, 0)

    source, target = adjacency.nonzero()
    edge_index = torch.tensor(np.array([source, target]), dtype=torch.long)
    x_seq = torch.tensor(norm_seq, dtype=torch.float)
    x_current = torch.tensor(norm_seq[:, -1, :], dtype=torch.float)

    return {
        "x_seq": x_seq,
        "x_current": x_current,
        "edge_index": edge_index,
        "adjacency": adjacency,
        "raw_features": final_snap[["x", "y", "speed", "angle"]].values,
        "best_vehicles": best_vehicles,
        "timesteps": selected_times,
        "mean": mean,
        "std": std
    }

if __name__ == "__main__":
    for s in ["100_10", "100_25"]:
        data = load_temporal_graph_data(s, window_size=5)
        print(f"[{s}] Temporal Graph Data Loaded:")
        print(f"  Sequence shape [Nodes, Window, Feat]: {data['x_seq'].shape}")
        print(f"  Current snapshot feature shape      : {data['x_current'].shape}")
        print(f"  Edge count at t={data['timesteps'][-1]}s        : {data['edge_index'].shape[1]}")
        print(f"  Timesteps in temporal window        : {data['timesteps']}\n")
