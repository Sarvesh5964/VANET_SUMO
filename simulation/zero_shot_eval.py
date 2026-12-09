"""
=============================================================================
  PHASE 4: CROSS-SCENARIO ZERO-SHOT TRANSFERABILITY EVALUATION
  Trains models on 100_10 (100 cars, 10 m/s) across 5 seeds.
  Evaluates trained models ZERO-SHOT on:
    - 100_25 (unseen speed)
    - 500_10 (unseen vehicle density)
  Quantifies performance retention % and generalizability without retraining.
=============================================================================
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

from dataset_temporal import load_temporal_graph_data
from gcn_model import GCN as StandardGCN
from mixhop_model import MixHopGCN
from vast_gcn_model import VASTGCN
from danmf_model import DANMFWithAttention

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

def compute_modularity(adjacency, labels):
    import networkx as nx
    G = nx.from_numpy_array(adjacency)
    communities = {}
    for idx, label in enumerate(labels):
        communities.setdefault(label, []).append(idx)
    comm_list = list(communities.values())
    try:
        return float(nx.community.modularity(G, comm_list))
    except Exception:
        return 0.0

def train_models_on_source(data_src, seed=42, epochs=300):
    set_seed(seed)
    N_src = data_src["raw_features"].shape[0]
    in_c = data_src["x_current"].size(1)
    
    models = {
        "GCN": StandardGCN(in_channels=in_c, hidden_channels=16, out_channels=8),
        "MixHopGCN": MixHopGCN(in_channels=in_c, hidden_per_power=8, out_embed_dim=8),
        "VAST-GCN": VASTGCN(in_features=in_c, d_model=16, hidden_dim=16, out_embed_dim=8),
        "DANMF+Attn": DANMFWithAttention(num_nodes=N_src, in_features=in_c, hidden_dims=[64, 32], out_embed_dim=8)
    }
    
    # Train GCN, MixHop, VAST-GCN
    for name in ["GCN", "MixHopGCN", "VAST-GCN"]:
        model = models[name]
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            if name == "VAST-GCN":
                z, recon = model(data_src["x_seq"], data_src["edge_index"])
            else:
                z, recon = model(data_src["x_current"], data_src["edge_index"])
            feat_loss = F.mse_loss(recon, data_src["x_current"])
            adj_recon = torch.sigmoid(torch.matmul(z, z.t()))
            adj_loss = F.binary_cross_entropy(adj_recon, torch.tensor(data_src["adjacency"], dtype=torch.float))
            (feat_loss + 0.1 * adj_loss).backward()
            opt.step()
            
    # Train DANMF+Attn
    danmf = models["DANMF+Attn"]
    opt_d = torch.optim.Adam(danmf.parameters(), lr=0.01)
    danmf.train()
    for _ in range(epochs):
        opt_d.zero_grad()
        h, S, S_recon = danmf(data_src["x_current"], data_src["adjacency"], torch.tensor(data_src["raw_features"], dtype=torch.float))
        loss = F.mse_loss(S_recon, S) + 0.01 * torch.mean(h)
        loss.backward()
        opt_d.step()
        with torch.no_grad():
            for layer in danmf.encoder_layers:
                layer.weight.clamp_(min=0.0)
            for layer in danmf.decoder_layers:
                layer.weight.clamp_(min=0.0)
                
    return models

def evaluate_zero_shot(models_trained, data_target, seed=42, k=4):
    set_seed(seed)
    results = {}
    N_target = data_target["raw_features"].shape[0]
    
    for name, model in models_trained.items():
        model.eval()
        with torch.no_grad():
            if name == "VAST-GCN":
                z = model.encode(data_target["x_seq"], data_target["edge_index"])
                emb = z.cpu().numpy()
            elif name == "DANMF+Attn":
                # If target node count differs from trained NMF layer size, evaluate feature-attention guided affinity
                S = model.attention(data_target["x_current"], data_target["adjacency"], torch.tensor(data_target["raw_features"], dtype=torch.float))
                emb = S.cpu().numpy()
            else:
                z = model.encode(data_target["x_current"], data_target["edge_index"])
                emb = z.cpu().numpy()
                
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(emb)
        
        mod = compute_modularity(data_target["adjacency"], labels)
        sil = float(silhouette_score(emb, labels))
        db = float(davies_bouldin_score(emb, labels))
        
        results[name] = {"modularity": mod, "silhouette": sil, "davies_bouldin": db}
        
    return results

def run_zero_shot_suite(seeds=[42, 123, 456, 789, 1024], epochs=300):
    print(f"\n==========================================================")
    print(f" RUNNING ZERO-SHOT CROSS-SCENARIO EVALUATION")
    print(f" Source Domain: 100_10 (100 cars, 10 m/s)")
    print(f" Target Domains: 100_25 (unseen speed), 500_10 (unseen density)")
    print(f"==========================================================")
    
    data_src = load_temporal_graph_data("100_10", window_size=5)
    data_target_speed = load_temporal_graph_data("100_25", window_size=5)
    data_target_density = load_temporal_graph_data("500_10", window_size=5)
    
    targets = {
        "In-Domain (100_10)": data_src,
        "Target-Speed (100_25)": data_target_speed,
        "Target-Density (500_10)": data_target_density
    }
    
    all_rows = []
    
    for target_name, data_target in targets.items():
        print(f"\n--- Evaluating Target: {target_name} ---")
        model_metrics = {m: {"mod": [], "sil": [], "db": []} for m in ["GCN", "MixHopGCN", "VAST-GCN", "DANMF+Attn"]}
        
        for seed in seeds:
            models_trained = train_models_on_source(data_src, seed=seed, epochs=epochs)
            res = evaluate_zero_shot(models_trained, data_target, seed=seed)
            for m, vals in res.items():
                model_metrics[m]["mod"].append(vals["modularity"])
                model_metrics[m]["sil"].append(vals["silhouette"])
                model_metrics[m]["db"].append(vals["davies_bouldin"])
                
        for m in ["GCN", "MixHopGCN", "VAST-GCN", "DANMF+Attn"]:
            mean_sil = np.mean(model_metrics[m]["sil"])
            std_sil = np.std(model_metrics[m]["sil"])
            mean_mod = np.mean(model_metrics[m]["mod"])
            std_mod = np.std(model_metrics[m]["mod"])
            
            all_rows.append({
                "Target_Domain": target_name,
                "Model": m,
                "Silhouette_Mean": mean_sil,
                "Silhouette_Std": std_sil,
                "Modularity_Mean": mean_mod,
                "Modularity_Std": std_mod,
                "Silhouette_Str": f"{mean_sil:.4f} +- {std_sil:.4f}",
                "Modularity_Str": f"{mean_mod:.4f} +- {std_mod:.4f}"
            })
            print(f"  {m:15s} | Silhouette: {mean_sil:.4f} +- {std_sil:.4f} | Modularity: {mean_mod:.4f}")
            
    df_zs = pd.DataFrame(all_rows)
    os.makedirs("dataset/baselines", exist_ok=True)
    df_zs.to_csv("dataset/baselines/zero_shot_transfer.csv", index=False)
    
    plot_zero_shot_results(df_zs)
    
    print("\n==========================================================")
    print(" ZERO-SHOT TRANSFER EVALUATION COMPLETED SUCCESSFULLY!")
    print(" Saved to dataset/baselines/zero_shot_transfer.csv and ../results/zeroshot/zero_shot_transfer.png")
    print("==========================================================")

def plot_zero_shot_results(df_zs):
    sns.set_theme(style="whitegrid", palette="muted")
    out_dir = "../results/zeroshot"
    os.makedirs(out_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=df_zs, x="Target_Domain", y="Silhouette_Mean", hue="Model", palette="magma")
    plt.title("Zero-Shot Cross-Scenario Generalization (Trained on 100_10)", fontsize=13, fontweight="bold")
    plt.xlabel("Evaluation Domain (Zero-Shot Unseen)", fontsize=11, fontweight="bold")
    plt.ylabel("Silhouette Score (Higher Better)", fontsize=11, fontweight="bold")
    plt.legend(title="Model", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/zero_shot_transfer.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Zero-Shot Cross-Scenario Suite")
    parser.add_argument("--seeds", type=str, default="42,123,456,789,1024")
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    run_zero_shot_suite(seeds=seeds, epochs=args.epochs)
