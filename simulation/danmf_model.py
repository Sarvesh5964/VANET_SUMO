import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class VehicularKinematicAttention(nn.Module):
    """
    Vehicular Kinematic Attention Module
    Modulates spatial graph adjacency with kinematic compatibility:
    - Relative velocity penalty: vehicles with high relative speed difference have lower affinity
    - Directional alignment: cosine similarity of travel angles
    - Feature attention: self-attention over vehicular attributes [x, y, speed, angle]
    """
    def __init__(self, in_features=4, embed_dim=8, disable_speed_penalty=False, 
                 disable_angular_alignment=False, disable_learned_attention=False, disable_all_kinematic=False):
        super().__init__()
        self.disable_speed_penalty = disable_speed_penalty
        self.disable_angular_alignment = disable_angular_alignment
        self.disable_learned_attention = disable_learned_attention
        self.disable_all_kinematic = disable_all_kinematic
        
        self.q_proj = nn.Linear(in_features, embed_dim)
        self.k_proj = nn.Linear(in_features, embed_dim)
        self.scale = np.sqrt(embed_dim)

    def forward(self, x, adjacency, raw_features=None):
        # x: normalized features [N, 4]
        # adjacency: binary [N, N]
        N = x.size(0)
        
        if self.disable_learned_attention:
            attn_scores = torch.ones((N, N), device=x.device)
            attn_weight = torch.ones((N, N), device=x.device)
        else:
            Q = self.q_proj(x) # [N, embed_dim]
            K = self.k_proj(x) # [N, embed_dim]
            attn_scores = torch.matmul(Q, K.t()) / self.scale # [N, N]
            attn_weight = torch.sigmoid(attn_scores)
        
        # Kinematic affinity if raw features provided and not disabled
        if raw_features is not None and not self.disable_all_kinematic:
            speeds = raw_features[:, 2] # [N]
            angles = raw_features[:, 3] * (np.pi / 180.0) # convert to radians
            
            if self.disable_speed_penalty:
                speed_factor = torch.ones((N, N), device=x.device)
            else:
                delta_v = torch.abs(speeds.unsqueeze(1) - speeds.unsqueeze(0)) # [N, N]
                speed_factor = torch.exp(-delta_v / 5.0)

            if self.disable_angular_alignment:
                angle_factor = torch.ones((N, N), device=x.device)
            else:
                cos_diff = torch.cos(angles.unsqueeze(1) - angles.unsqueeze(0)) # [N, N]
                angle_factor = 0.5 * (1.0 + cos_diff)
            
            kinematic_weight = speed_factor * angle_factor
            affinity = attn_weight * kinematic_weight
        else:
            affinity = attn_weight

        # Mask with graph adjacency (only 1-hop connected neighbors retain edge affinity)
        adj_tensor = torch.tensor(adjacency, dtype=torch.float, device=x.device)
        # Retain self-loops for NMF diagonal stability
        adj_with_self = adj_tensor + torch.eye(N, device=x.device)
        
        S = affinity * adj_with_self
        # Symmetrize
        S = 0.5 * (S + S.t())
        # Normalize by maximum
        S = S / (torch.max(S) + 1e-8)
        return S

class DANMFLayer(nn.Module):
    """
    Non-Negative Linear Layer with projected non-negative weights for NMF.
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # Initialize positive weights
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim).uniform_(0.01, 0.1))

    def forward(self, h):
        # Projected non-negative multiplication
        w_pos = F.relu(self.weight)
        return torch.matmul(h, w_pos)

class DANMFWithAttention(nn.Module):
    """
    Deep Autoencoder-like Non-negative Matrix Factorization with Vehicular Attention (DANMF+Attn)
    Enhanced with Temporal GRU Sequence Processing:
      1. Temporal GRU aggregates sequence of time-window features [position, speed, heading, acceleration, neighbor_changes]
      2. Vehicular Kinematic Attention computes kinematically-guided affinity matrix S
      3. Non-negative Encoder: S -> H1 -> H2 -> ... -> Hp (Community Embeddings)
      4. Non-negative Decoder: Hp -> ... -> H1_tilde -> S_tilde (Reconstruction)
      5. Objective: ||S - S_tilde||_F^2 + non-negativity constraint
    """
    def __init__(self, num_nodes=100, in_features=6, hidden_dims=[64, 32], out_embed_dim=8,
                 disable_speed_penalty=False, disable_angular_alignment=False,
                 disable_learned_attention=False, disable_all_kinematic=False):
        super().__init__()
        self.in_features = in_features
        # Temporal GRU module for sequence window embeddings
        self.temporal_gru = nn.GRU(input_size=in_features, hidden_size=in_features, batch_first=True)
        self.attention = VehicularKinematicAttention(
            in_features=in_features, embed_dim=8,
            disable_speed_penalty=disable_speed_penalty,
            disable_angular_alignment=disable_angular_alignment,
            disable_learned_attention=disable_learned_attention,
            disable_all_kinematic=disable_all_kinematic
        )
        
        dims = [num_nodes] + hidden_dims + [out_embed_dim]
        self.num_layers = len(dims) - 1
        
        # Encoder layers
        self.encoder_layers = nn.ModuleList([
            DANMFLayer(dims[i], dims[i+1]) for i in range(self.num_layers)
        ])
        
        # Decoder layers
        rev_dims = dims[::-1]
        self.decoder_layers = nn.ModuleList([
            DANMFLayer(rev_dims[i], rev_dims[i+1]) for i in range(self.num_layers)
        ])

    def encode(self, x, adjacency, raw_features=None):
        if x.dim() == 3: # [N, T, F] temporal sequence input
            if x.size(-1) != self.in_features:
                # Padding or slice to match in_features
                if x.size(-1) < self.in_features:
                    pad = torch.zeros(x.size(0), x.size(1), self.in_features - x.size(-1), device=x.device)
                    x = torch.cat([x, pad], dim=-1)
                else:
                    x = x[:, :, :self.in_features]
            gru_out, _ = self.temporal_gru(x)
            x_feat = gru_out[:, -1, :] # Final hidden state of sequence
        else:
            if x.size(-1) < self.in_features:
                pad = torch.zeros(x.size(0), self.in_features - x.size(-1), device=x.device)
                x_feat = torch.cat([x, pad], dim=-1)
            else:
                x_feat = x[:, :self.in_features]

        S = self.attention(x_feat, adjacency, raw_features)
        h = S
        for layer in self.encoder_layers:
            h = F.relu(layer(h))
        return h, S

    def decode(self, h):
        curr = h
        for layer in self.decoder_layers:
            curr = F.relu(layer(curr))
        return curr

    def forward(self, x, adjacency, raw_features=None):
        h_community, S = self.encode(x, adjacency, raw_features)
        S_recon = self.decode(h_community)
        return h_community, S, S_recon

if __name__ == "__main__":
    model = DANMFWithAttention(num_nodes=100, in_features=4, hidden_dims=[64, 32], out_embed_dim=8)
    dummy_x = torch.randn(100, 4)
    dummy_adj = np.random.randint(0, 2, (100, 100))
    np.fill_diagonal(dummy_adj, 0)
    
    h, S, S_recon = model(dummy_x, dummy_adj)
    print("DANMF + Attention Model Verified!")
    print(f"  Affinity matrix S shape     : {S.shape}")
    print(f"  Community embedding h shape : {h.shape}")
    print(f"  Reconstructed S shape       : {S_recon.shape}")
    print(f"  Min embedding value (>=0)   : {h.min().item():.4f}")
