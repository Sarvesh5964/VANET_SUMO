import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

# Define standard GCN model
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

def train_for_scenario(scenario, epochs=300, lr=0.01, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    features_file = f"dataset/features_{scenario}.csv"
    adjacency_file = f"dataset/adjacency_{scenario}.csv"
    os.makedirs("models", exist_ok=True)
    model_save_path = f"models/gcn_{scenario}.pth"

    if not os.path.exists(features_file) or not os.path.exists(adjacency_file):
        print(f"Error: Missing data files for {scenario}. Run create_features.py and create_adjacency.py first.")
        return

    # Load matching features and adjacency
    features_df = pd.read_csv(features_file)
    adjacency = pd.read_csv(adjacency_file, header=None).values

    # Feature normalization (z-score) for numerical stability
    feat_values = features_df.values
    mean = np.mean(feat_values, axis=0, keepdims=True)
    std = np.std(feat_values, axis=0, keepdims=True) + 1e-6
    norm_features = (feat_values - mean) / std

    x = torch.tensor(norm_features, dtype=torch.float)
    source, target = adjacency.nonzero()
    edge_index = torch.tensor([source, target], dtype=torch.long)

    data = Data(x=x, edge_index=edge_index)

    model = GCN(in_channels=4, hidden_channels=16, out_channels=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\n==========================================")
    print(f"Training Standard GCN for Scenario: {scenario}")
    print(f"==========================================")
    print(f"Nodes: {data.num_nodes} | Edges: {data.num_edges}")
    print(f"Feature dimensions: {data.x.shape[1]}")
    print(f"Training for {epochs} epochs...")

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        z, recon = model(data.x, data.edge_index)

        # Graph Autoencoder loss: feature reconstruction + topological link proximity
        feat_loss = F.mse_loss(recon, data.x)

        # Link prediction / adjacency reconstruction loss
        adj_recon = torch.sigmoid(torch.matmul(z, z.t()))
        adj_target = torch.tensor(adjacency, dtype=torch.float)
        adj_loss = F.binary_cross_entropy(adj_recon, adj_target)

        loss = feat_loss + 0.1 * adj_loss
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d} | Total Loss: {loss.item():.6f} (Feat: {feat_loss.item():.6f}, Adj: {adj_loss.item():.6f})")

    torch.save(model.state_dict(), model_save_path)
    # Also save metadata for normalization
    np.savez(f"models/norm_stats_{scenario}.npz", mean=mean, std=std)

    print(f"[OK] Model saved successfully: {model_save_path}")
    print(f"[OK] Normalization stats saved: models/norm_stats_{scenario}.npz")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GCN for VANET scenario")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--epochs", type=int, default=300, help="Training epochs (default: 300 from paper)")
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        train_for_scenario(s, epochs=args.epochs, lr=args.lr)