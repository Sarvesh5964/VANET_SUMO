import os
import argparse
import pandas as pd
import numpy as np
import torch

from dataset_temporal import load_temporal_graph_data
from gcn_model import GCN as StandardGCN
from mixhop_model import MixHopGCN
from vast_gcn_model import VASTGCN
from danmf_model import DANMFWithAttention

def generate_embeddings(scenario):
    data = load_temporal_graph_data(scenario, window_size=5)
    num_nodes = data["x_current"].size(0)
    in_c = data["x_current"].size(1)

    models = {
        "gcn": (StandardGCN(in_channels=in_c, hidden_channels=16, out_channels=8), "static"),
        "mixhopgcn": (MixHopGCN(in_channels=in_c, hidden_per_power=8, out_embed_dim=8), "static"),
        "vast_gcn": (VASTGCN(in_features=in_c, d_model=16, hidden_dim=16, out_embed_dim=8), "temporal"),
        "danmf": (DANMFWithAttention(num_nodes=num_nodes, in_features=in_c, hidden_dims=[64, 32], out_embed_dim=8), "danmf")
    }

    print(f"\n========================================================")
    print(f" GENERATING EMBEDDINGS ACROSS MODELS: SCENARIO {scenario}")
    print(f"========================================================")

    for name, (model, model_type) in models.items():
        weights_path = f"models/{name}_{scenario}.pth"
        if not os.path.exists(weights_path):
            alt_path = f"models/{name.replace('gcn', '')}_{scenario}.pth"
            if os.path.exists(alt_path):
                weights_path = alt_path
            else:
                print(f"Error: Weights not found at {weights_path}")
                continue

        model.load_state_dict(torch.load(weights_path, weights_only=True))
        model.eval()

        with torch.no_grad():
            if model_type == "temporal":
                emb = model.encode(data["x_seq"], data["edge_index"])
            elif model_type == "danmf":
                raw_f = torch.tensor(data["raw_features"], dtype=torch.float)
                emb, _ = model.encode(data["x_seq"], data["adjacency"], raw_f)
            else:
                emb = model.encode(data["x_current"], data["edge_index"])

        out_csv = f"dataset/embeddings_{name}_{scenario}.csv"
        emb_np = emb.cpu().numpy()
        pd.DataFrame(emb_np).to_csv(out_csv, index=False, header=False)
        print(f"  [OK] {name:10s} embeddings: shape {emb_np.shape} -> saved to {out_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate embeddings for all baseline models")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        generate_embeddings(s)
