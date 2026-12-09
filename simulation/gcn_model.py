import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

class GCN(torch.nn.Module):
    def __init__(self, in_channels=4, hidden_channels=16, out_channels=8, **kwargs):
        super().__init__()
        in_c = kwargs.get("input_features", in_channels)
        hid_c = kwargs.get("hidden_features", hidden_channels)
        out_c = kwargs.get("output_features", out_channels)

        self.conv1 = GCNConv(in_c, hid_c)
        self.conv2 = GCNConv(hid_c, out_c)
        self.feat_decoder = nn.Linear(out_c, in_c)

    def encode(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x

    def forward(self, x, edge_index):
        z = self.encode(x, edge_index)
        recon = self.feat_decoder(z)
        return z, recon

if __name__ == "__main__":
    features_file = "dataset/features_100_25.csv"
    adjacency_file = "dataset/adjacency_100_25.csv"

    if os.path.exists(features_file) and os.path.exists(adjacency_file):
        features = pd.read_csv(features_file).values
        adjacency = pd.read_csv(adjacency_file, header=None).values

        x = torch.tensor(features, dtype=torch.float)
        source, target = adjacency.nonzero()
        edge_index = torch.tensor([source, target], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index)

        model = GCN()
        output, recon = model(data.x, data.edge_index)

        print("GCN model created successfully!")
        print("Input shape:", data.x.shape)
        print("Embedding shape:", output.shape)
        print("Number of nodes:", data.num_nodes)
        print("Number of edges:", data.num_edges)