import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

class GCN(torch.nn.Module):
    def __init__(self, in_channels=4, hidden_channels=16, out_channels=8):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.decoder = torch.nn.Linear(out_channels, in_channels)

    def encode(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        z = self.conv2(h, edge_index)
        return z

    def forward(self, x, edge_index):
        z = self.encode(x, edge_index)
        recon = self.decoder(z)
        return z, recon

def generate_embeddings_for_scenario(scenario):
    features_file = f"dataset/features_{scenario}.csv"
    adjacency_file = f"dataset/adjacency_{scenario}.csv"
    model_file = f"models/gcn_{scenario}.pth"
    norm_file = f"models/norm_stats_{scenario}.npz"
    output_file = f"dataset/gcn_embeddings_{scenario}.csv"

    if not os.path.exists(features_file) or not os.path.exists(adjacency_file) or not os.path.exists(model_file):
        print(f"Error: Missing prerequisites for {scenario}. Model or data not found.")
        return

    features = pd.read_csv(features_file).values
    adjacency = pd.read_csv(adjacency_file, header=None).values

    # Load normalization stats if available
    if os.path.exists(norm_file):
        stats = np.load(norm_file)
        norm_features = (features - stats["mean"]) / stats["std"]
    else:
        norm_features = features

    x = torch.tensor(norm_features, dtype=torch.float)
    source, target = adjacency.nonzero()
    edge_index = torch.tensor([source, target], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)

    model = GCN(in_channels=4, hidden_channels=16, out_channels=8)
    model.load_state_dict(torch.load(model_file, weights_only=True))
    model.eval()

    with torch.no_grad():
        embeddings = model.encode(data.x, data.edge_index)

    emb_np = embeddings.cpu().numpy()
    pd.DataFrame(emb_np).to_csv(output_file, index=False, header=False)

    print(f"[{scenario}] GCN embeddings generated successfully!")
    print(f"  Embedding shape: {emb_np.shape}")
    print(f"  Saved: {output_file}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate GCN embeddings")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        generate_embeddings_for_scenario(s)