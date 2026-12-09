"""
=============================================================================
  PHASE 3: SCALABILITY & CROSS-SCENARIO PUBLICATION PLOTS
  Generates publication figures comparing performance across 100, 500, 1000 vehicles.
=============================================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_scalability_analysis():
    sns.set_theme(style="whitegrid", palette="muted")
    out_dir = "../results/scalability"
    os.makedirs(out_dir, exist_ok=True)
    
    scenarios = ["100_10", "100_25", "500_10", "1000_10"]
    labels = ["100 Veh (10m/s)", "100 Veh (25m/s)", "500 Veh (10m/s)", "1000 Veh (10m/s)"]
    
    data_sil = []
    data_mod = []
    data_db = []
    
    for s in scenarios:
        df = pd.read_csv(f"dataset/multiseed/agg_clustering_{s}.csv")
        best_df = df.loc[df.groupby("Model")["Silhouette_mean"].idxmax()]
        for _, row in best_df.iterrows():
            data_sil.append({"Scenario": s, "Model": row["Model"], "Silhouette": row["Silhouette_mean"], "Std": row["Silhouette_std"]})
            data_mod.append({"Scenario": s, "Model": row["Model"], "Modularity": row["Modularity_mean"], "Std": row["Modularity_std"]})
            data_db.append({"Scenario": s, "Model": row["Model"], "Davies_Bouldin": row["Davies_Bouldin_mean"], "Std": row["Davies_Bouldin_std"]})
            
    df_sil = pd.DataFrame(data_sil)
    df_mod = pd.DataFrame(data_mod)
    
    # 1. Silhouette Score Scalability Bar Plot
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=df_sil, x="Scenario", y="Silhouette", hue="Model", palette="viridis")
    plt.title("Cluster Separation (Silhouette Score) Across Vehicle Scale & Speed", fontsize=13, fontweight="bold")
    plt.xlabel("Traffic Scenario", fontsize=11, fontweight="bold")
    plt.ylabel("Silhouette Score (Higher Better)", fontsize=11, fontweight="bold")
    plt.xticks(np.arange(len(scenarios)), labels, fontweight="bold")
    plt.legend(title="Model", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/scalability_silhouette.png", dpi=300)
    plt.close()
    
    # 2. Modularity Scalability Line Plot
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=df_mod, x="Scenario", y="Modularity", hue="Model", marker="o", linewidth=2.5, markersize=8)
    plt.title("Physical Graph Modularity Across Vehicle Scales", fontsize=13, fontweight="bold")
    plt.xlabel("Traffic Scenario", fontsize=11, fontweight="bold")
    plt.ylabel("Modularity Score", fontsize=11, fontweight="bold")
    plt.xticks(np.arange(len(scenarios)), labels, fontweight="bold")
    plt.legend(title="Model", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/scalability_modularity.png", dpi=300)
    plt.close()
    
    print(f"Publication scalability figures generated in {out_dir}/")

if __name__ == "__main__":
    plot_scalability_analysis()
