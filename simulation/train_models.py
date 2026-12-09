import os
import time
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from dataset_temporal import load_temporal_graph_data
from gcn_model import GCN as StandardGCN
from mixhop_model import MixHopGCN
from vast_gcn_model import VASTGCN

def train_single_model(model_name, model, data, epochs=300, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_current = data["x_current"]
    x_seq = data["x_seq"]
    edge_index = data["edge_index"]
    adjacency = data["adjacency"]
    adj_target = torch.tensor(adjacency, dtype=torch.float)

    start_time = time.time()
    model.train()
    final_loss = 0.0

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        if model_name == "VAST-GCN":
            z, recon = model(x_seq, edge_index)
        else:
            z, recon = model(x_current, edge_index)

        feat_loss = F.mse_loss(recon, x_current)
        adj_recon = torch.sigmoid(torch.matmul(z, z.t()))
        adj_loss = F.binary_cross_entropy(adj_recon, adj_target)

        loss = feat_loss + 0.1 * adj_loss
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    elapsed = time.time() - start_time
    return final_loss, elapsed

def train_all_models(scenario, epochs=300, lr=0.01, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs("models", exist_ok=True)

    print(f"\n========================================================")
    print(f" FAIR TRAINING PROTOCOL: SCENARIO {scenario} ({epochs} EPOCHS)")
    print(f"========================================================")

    data = load_temporal_graph_data(scenario, window_size=5)
    in_c = data["x_current"].size(1)

    models_dict = {
        "GCN": StandardGCN(in_channels=in_c, hidden_channels=16, out_channels=8),
        "MixHopGCN": MixHopGCN(in_channels=in_c, hidden_per_power=8, out_embed_dim=8),
        "VAST-GCN": VASTGCN(in_features=in_c, d_model=16, hidden_dim=16, out_embed_dim=8)
    }

    results = []

    for name, model in models_dict.items():
        print(f"\nTraining [{name}] for {epochs} epochs...")
        loss, duration = train_single_model(name, model, data, epochs=epochs, lr=lr)
        
        save_path = f"models/{name.lower().replace('-', '_')}_{scenario}.pth"
        torch.save(model.state_dict(), save_path)
        
        minutes = int(duration // 60)
        seconds = duration % 60
        time_str = f"{minutes}m {seconds:.2f}s"
        
        print(f"  [DONE] {name:10s} | Final Loss: {loss:.6f} | Time: {time_str}")
        print(f"  Saved weights to: {save_path}")

        results.append({
            "Scenario": scenario,
            "Model": name,
            "Loss_after_300_Epochs": round(loss, 6),
            "Training_Time_seconds": round(duration, 2),
            "Formatted_Time": time_str
        })

    res_df = pd.DataFrame(results)
    out_file = f"dataset/training_efficiency_{scenario}.csv"
    res_df.to_csv(out_file, index=False)
    
    print(f"\nTraining Efficiency Summary Table (Table 3 Reproduction):")
    print(res_df.to_string(index=False))
    print(f"Saved: {out_file}\n")
    return res_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train all VANET benchmark models")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        train_all_models(s, epochs=args.epochs, lr=args.lr)
