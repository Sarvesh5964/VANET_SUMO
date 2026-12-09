import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MixHopConv

class MixHopGCN(nn.Module):
    """
    MixHop Graph Convolutional Network baseline (Abu-El-Haija et al., ICML 2019)
    Evaluates multi-hop neighborhood aggregation (0-hop, 1-hop, 2-hop) simultaneously
    without attention or temporal modeling, as described in the reference paper.
    """
    def __init__(self, in_channels=4, hidden_per_power=8, out_embed_dim=8, powers=[0, 1, 2]):
        super().__init__()
        self.powers = powers
        # Layer 1: outputs hidden_per_power * len(powers) features
        self.mixhop1 = MixHopConv(in_channels, hidden_per_power, powers=powers)
        layer1_out_dim = hidden_per_power * len(powers)
        
        # Layer 2: standard linear combination or 1-hop mixhop down to out_embed_dim
        self.linear_combine = nn.Linear(layer1_out_dim, 16)
        self.mixhop2 = MixHopConv(16, 4, powers=[0, 1]) # 4 * 2 = 8 features
        
        self.feat_decoder = nn.Linear(out_embed_dim, in_channels)

    def encode(self, x, edge_index):
        h = self.mixhop1(x, edge_index)
        h = F.relu(self.linear_combine(h))
        z = self.mixhop2(h, edge_index) # [N, 8]
        return z

    def forward(self, x, edge_index):
        z = self.encode(x, edge_index)
        recon_feat = self.feat_decoder(z)
        return z, recon_feat

if __name__ == "__main__":
    model = MixHopGCN(in_channels=4)
    dummy_x = torch.randn(100, 4)
    dummy_edge_index = torch.randint(0, 100, (2, 350))
    z, recon = model(dummy_x, dummy_edge_index)
    print("MixHopGCN Architecture Verified!")
    print(f"  Input feature shape   : {dummy_x.shape}")
    print(f"  Output embedding shape: {z.shape}")
    print(f"  Reconstructed features: {recon.shape}")
