import os
import argparse
import pandas as pd
import torch
from torch_geometric.data import Data

def build_pyg_graph(scenario):
    features_file = f"dataset/features_{scenario}.csv"
    adjacency_file = f"dataset/adjacency_{scenario}.csv"

    if not os.path.exists(features_file) or not os.path.exists(adjacency_file):
        raise FileNotFoundError(f"Missing data files for scenario {scenario}: {features_file} or {adjacency_file}")

    features = pd.read_csv(features_file).values
    adjacency = pd.read_csv(adjacency_file, header=None).values

    x = torch.tensor(features, dtype=torch.float)
    source, target = adjacency.nonzero()
    edge_index = torch.tensor([source, target], dtype=torch.long)

    data = Data(x=x, edge_index=edge_index)
    return data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create PyTorch Geometric Graph for VANET")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        data = build_pyg_graph(s)
        print(f"[{s}] PyTorch Geometric graph created:")
        print(f"  Nodes: {data.num_nodes}")
        print(f"  Edges: {data.num_edges}")
        print(f"  Feature shape: {data.x.shape}")
        print(f"  Edge index shape: {data.edge_index.shape}\n")