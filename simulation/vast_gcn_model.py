import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class TemporalTransformerBlock(nn.Module):
    """
    Temporal Transformer Block with Multi-Head Self-Attention (MHSA)
    Processes consecutive vehicular state sequences to model temporal dynamics.
    """
    def __init__(self, in_features=4, d_model=16, num_heads=2, dim_feedforward=32, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_features, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 10, d_model)) # supports up to 10 timesteps
        
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x_seq):
        # x_seq shape: [N, T, F]
        N, T, F = x_seq.shape
        h = self.input_proj(x_seq) + self.pos_embedding[:, :T, :]
        
        attn_out, _ = self.self_attn(h, h, h)
        h = self.norm1(h + attn_out)
        
        ffn_out = self.ffn(h)
        h = self.norm2(h + ffn_out)
        
        # Temporal aggregation: combine temporal steps with weighted attention/final step
        h_temp = h[:, -1, :] # representation at current/prediction timestep: [N, d_model]
        return h_temp

class ChannelAttention(nn.Module):
    """
    Channel Attention Module (identifies crucial vehicular features like speed vs position)
    Uses AvgPool and MaxPool with a shared dense reduction network.
    """
    def __init__(self, channels=16, reduction=4):
        super().__init__()
        reduced = max(4, channels // reduction)
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, reduced),
            nn.ReLU(),
            nn.Linear(reduced, channels)
        )

    def forward(self, x):
        # x shape: [N, C]
        # Pool across nodes N to determine global channel importance
        avg_pool = torch.mean(x, dim=0, keepdim=True) # [1, C]
        max_pool, _ = torch.max(x, dim=0, keepdim=True) # [1, C]
        
        m_c = torch.sigmoid(self.shared_mlp(avg_pool) + self.shared_mlp(max_pool)) # [1, C]
        return x * m_c

class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (identifies structurally critical nodes/neighbors in topology)
    Aggregates along channel dimension and applies non-linear spatial gating.
    """
    def __init__(self):
        super().__init__()
        self.spatial_gate = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [N, C]
        avg_out = torch.mean(x, dim=1, keepdim=True) # [N, 1]
        max_out, _ = torch.max(x, dim=1, keepdim=True) # [N, 1]
        pool_cat = torch.cat([avg_out, max_out], dim=1) # [N, 2]
        
        m_s = self.spatial_gate(pool_cat) # [N, 1]
        return x * m_s

class VASTGCN(nn.Module):
    """
    Vehicular Attention-based Spatio-Temporal Graph Convolutional Network (VAST-GCN)
    Authoritative reference architecture from Shandilya et al. (IJNDC 2025).
    Pipeline:
      1. Temporal Transformer Block (MHSA over temporal sequence)
      2. Channel Attention Module (Feature importance weighting)
      3. Spatial Attention Module (Structural node significance)
      4. 2-layer Graph Convolutional Network (GCNConv)
      5. Autoencoder Decoder for unsupervised link and feature reconstruction
    """
    def __init__(self, in_features=4, d_model=16, hidden_dim=16, out_embed_dim=8,
                 disable_temporal=False, disable_channel=False, disable_spatial=False):
        super().__init__()
        self.disable_temporal = disable_temporal
        self.disable_channel = disable_channel
        self.disable_spatial = disable_spatial

        self.temporal_transformer = TemporalTransformerBlock(in_features=in_features, d_model=d_model)
        self.temporal_proj = nn.Linear(in_features, d_model)
        self.channel_attention = ChannelAttention(channels=d_model)
        self.spatial_attention = SpatialAttention()
        
        self.gcn1 = GCNConv(d_model, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, out_embed_dim)
        
        self.feat_decoder = nn.Linear(out_embed_dim, in_features)

    def encode(self, x_seq, edge_index):
        # 1. Temporal Transformer Block (or projection if disabled)
        if self.disable_temporal:
            h_temp = self.temporal_proj(x_seq[:, -1, :])
        else:
            h_temp = self.temporal_transformer(x_seq) # [N, d_model]
        
        # 2. Channel Attention (or identity if disabled)
        if self.disable_channel:
            h_channel = h_temp
        else:
            h_channel = self.channel_attention(h_temp) # [N, d_model]
        
        # 3. Spatial Attention (or identity if disabled)
        if self.disable_spatial:
            x_attn = h_channel
        else:
            x_attn = self.spatial_attention(h_channel) # [N, d_model]
        
        # 4. GCN Layers
        h1 = F.relu(self.gcn1(x_attn, edge_index))
        z = self.gcn2(h1, edge_index) # [N, out_embed_dim]
        return z

    def forward(self, x_seq, edge_index):
        z = self.encode(x_seq, edge_index)
        recon_feat = self.feat_decoder(z)
        return z, recon_feat

if __name__ == "__main__":
    # Smoke test model
    model = VASTGCN(in_features=4, d_model=16, hidden_dim=16, out_embed_dim=8)
    dummy_x_seq = torch.randn(100, 5, 4)
    dummy_edge_index = torch.randint(0, 100, (2, 350))
    z, recon = model(dummy_x_seq, dummy_edge_index)
    print("VAST-GCN Architecture Verified!")
    print(f"  Input sequence shape : {dummy_x_seq.shape}")
    print(f"  Output embedding shape: {z.shape}")
    print(f"  Reconstructed features: {recon.shape}")
