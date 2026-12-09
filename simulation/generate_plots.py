import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def generate_all_plots(scenario):
    results_dir = f"../results/{scenario}"
    plots_dir = f"{results_dir}/plots"
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(f"{results_dir}/models", exist_ok=True)

    print(f"\n========================================================")
    print(f" GENERATING PUBLICATION PLOTS FOR SCENARIO {scenario}")
    print(f"========================================================")

    # 1. Modularity & Silhouette vs Clusters k (Paper Figures 4, 5, 6, 7)
    clust_csv = f"dataset/all_models_clustering_comparison_{scenario}.csv"
    if os.path.exists(clust_csv):
        df_clust = pd.read_csv(clust_csv)
        models = df_clust["Model"].unique()
        
        # Plot A: Modularity Q vs k
        plt.figure(figsize=(7, 5))
        for m in models:
            sub = df_clust[df_clust["Model"] == m]
            plt.plot(sub["Clusters_k"], sub["Modularity_Q"], marker='o', linewidth=2, label=m)
        plt.title(f"Modularity Score (Q) vs. Clusters ({scenario})", fontsize=13, fontweight='bold')
        plt.xlabel("Number of Clusters (k)", fontsize=11)
        plt.ylabel("Modularity Score (Q)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/modularity_vs_clusters.png", dpi=300)
        plt.close()
        print(f"  [SAVED] {plots_dir}/modularity_vs_clusters.png")

        # Plot B: Silhouette Score S vs k
        plt.figure(figsize=(7, 5))
        for m in models:
            sub = df_clust[df_clust["Model"] == m]
            plt.plot(sub["Clusters_k"], sub["Silhouette_S"], marker='s', linewidth=2, label=m)
        plt.title(f"Silhouette Score (S) vs. Clusters ({scenario})", fontsize=13, fontweight='bold')
        plt.xlabel("Number of Clusters (k)", fontsize=11)
        plt.ylabel("Silhouette Score (S)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/silhouette_vs_clusters.png", dpi=300)
        plt.close()
        print(f"  [SAVED] {plots_dir}/silhouette_vs_clusters.png")

    # 2. Temporal Stability & Network Evaluation (Paper Figures 8, 9, 10, 11, 12, 13, 14)
    temp_csv = f"dataset/temporal_ch_stability_{scenario}.csv"
    if os.path.exists(temp_csv):
        df_temp = pd.read_csv(temp_csv)
        
        # Plot C: CH Change Rate (CHCR) Bar Chart (Paper Figure 14)
        plt.figure(figsize=(8, 5))
        colors = ['#4A90E2', '#50E3C2', '#F5A623', '#9013FE', '#E74C3C']
        bars = plt.bar(df_temp["Model"], df_temp["CHCR (Change Rate)"], color=colors[:len(df_temp)], width=0.55)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.04, f"{yval:.2f}", ha='center', va='bottom', fontweight='bold')
        plt.title(f"Cluster Head Change Rate (CHCR) Comparison ({scenario})", fontsize=13, fontweight='bold')
        plt.ylabel("Average CH Changes / Timestep (Lower is Better)", fontsize=11)
        plt.xticks(rotation=15, ha='right', fontsize=10)
        plt.grid(axis='y', linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/ch_change_rate_comparison.png", dpi=300)
        plt.close()
        print(f"  [SAVED] {plots_dir}/ch_change_rate_comparison.png")

        # Plot D: Average CH Lifetime (seconds)
        plt.figure(figsize=(8, 5))
        bars = plt.bar(df_temp["Model"], df_temp["Avg_CH_Lifetime_s"], color=['#34495E', '#16A085', '#2980B9', '#8E44AD', '#27AE60'], width=0.55)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.2, f"{yval:.1f}s", ha='center', va='bottom', fontweight='bold')
        plt.title(f"Cluster Head Average Lifetime ({scenario})", fontsize=13, fontweight='bold')
        plt.ylabel("Average CH Lifetime in Seconds (Higher is Better)", fontsize=11)
        plt.xticks(rotation=15, ha='right', fontsize=10)
        plt.grid(axis='y', linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/ch_lifetime_comparison.png", dpi=300)
        plt.close()
        print(f"  [SAVED] {plots_dir}/ch_lifetime_comparison.png")

        # Plot E: Packet Delay & Throughput Dual-axis Chart (Paper Fig 10 & 12)
        fig, ax1 = plt.subplots(figsize=(8, 5))
        x_idx = np.arange(len(df_temp["Model"]))
        width = 0.35

        del_col = "Comm_Delay_us" if "Comm_Delay_us" in df_temp.columns else "Packet_Delay_us"
        rects1 = ax1.bar(x_idx - width/2, df_temp[del_col], width, label="Comm Delay (us)", color="#E74C3C")
        ax1.set_ylabel("Communication Delay (microseconds)", color="#E74C3C", fontsize=11)
        ax1.tick_params(axis='y', labelcolor="#E74C3C")
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels(df_temp["Model"], rotation=15, ha='right', fontsize=10)

        ax2 = ax1.twinx()
        rects2 = ax2.bar(x_idx + width/2, df_temp["Throughput_Kbps"], width, label="Throughput (Kbps)", color="#2ECC71")
        ax2.set_ylabel("Throughput (Kbps)", color="#2ECC71", fontsize=11)
        ax2.tick_params(axis='y', labelcolor="#2ECC71")

        plt.title(f"Network Performance: Packet Delay vs Throughput ({scenario})", fontsize=13, fontweight='bold')
        fig.tight_layout()
        plt.savefig(f"{plots_dir}/network_delay_throughput.png", dpi=300)
        plt.close()
        print(f"  [SAVED] {plots_dir}/network_delay_throughput.png")

    # 3. Spatial Topology & Cluster Head Map
    feat_csv = f"dataset/features_{scenario}.csv"
    clust_csv = f"dataset/clusters_{scenario}.csv"
    heads_csv = f"dataset/cluster_heads_{scenario}.csv"

    if os.path.exists(feat_csv) and os.path.exists(clust_csv) and os.path.exists(heads_csv):
        feat = pd.read_csv(feat_csv)
        clust = pd.read_csv(clust_csv)
        heads = pd.read_csv(heads_csv)

        merged = pd.concat([feat, clust["cluster"]], axis=1)

        plt.figure(figsize=(8, 8))
        scatter = plt.scatter(merged["x"], merged["y"], c=merged["cluster"], cmap="tab10", s=60, alpha=0.8, edgecolors='black', label="Cluster Members")
        
        # Overlay Cluster Heads
        ch_x = heads["x"]
        ch_y = heads["y"]
        plt.scatter(ch_x, ch_y, c='gold', marker='*', s=250, edgecolors='red', linewidth=1.5, label="Cluster Heads (CH)")

        # Label CHs
        for _, row in heads.iterrows():
            plt.annotate(f"CH_{int(row['cluster'])} (Veh {int(row['vehicle_index'])})", 
                         (row["x"], row["y"]),
                         xytext=(10, 10), textcoords="offset points",
                         bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.6, ec="black"),
                         fontweight='bold', fontsize=9)

        plt.title(f"Spatial Topology & Selected Cluster Heads ({scenario})", fontsize=13, fontweight='bold')
        plt.xlabel("X Coordinate (meters)", fontsize=11)
        plt.ylabel("Y Coordinate (meters)", fontsize=11)
        plt.legend(frameon=True, loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/spatial_cluster_and_ch_map.png", dpi=300)
        plt.close()
        print(f"  [SAVED] {plots_dir}/spatial_cluster_and_ch_map.png")

    # 4. Cluster Size Distribution
    if os.path.exists(clust_csv):
        clust = pd.read_csv(clust_csv)
        sizes = clust["cluster"].value_counts().sort_index()
        plt.figure(figsize=(6, 4))
        plt.bar([f"Cluster {i}" for i in sizes.index], sizes.values, color="#3498DB", edgecolor="black")
        for i, v in enumerate(sizes.values):
            plt.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
        plt.title(f"Vehicle Distribution Across Clusters ({scenario})", fontsize=12, fontweight='bold')
        plt.ylabel("Number of Vehicles", fontsize=10)
        plt.grid(axis='y', linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{plots_dir}/cluster_size_distribution.png", dpi=300)
        plt.close()
        print(f"  [SAVED] {plots_dir}/cluster_size_distribution.png")

    # Copy output metrics and tables into results directory
    for src, dst in [
        (f"dataset/all_models_clustering_comparison_{scenario}.csv", f"{results_dir}/clustering_metrics.csv"),
        (f"dataset/temporal_ch_stability_{scenario}.csv", f"{results_dir}/temporal_ch_metrics.csv"),
        (f"dataset/dynamic_temporal_stability_{scenario}.csv", f"{results_dir}/dynamic_clustering_metrics.csv"),
        (f"dataset/clusters_{scenario}.csv", f"{results_dir}/clusters.csv"),
        (f"dataset/cluster_heads_{scenario}.csv", f"{results_dir}/cluster_heads.csv"),
        (f"dataset/features_{scenario}.csv", f"{results_dir}/features.csv"),
        (f"dataset/adjacency_{scenario}.csv", f"{results_dir}/adjacency.csv")
    ]:
        if os.path.exists(src):
            pd.read_csv(src).to_csv(dst, index=False)
            print(f"  [COPIED] {src} -> {dst}")

    print(f"\nAll results and plots organized into: {results_dir}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication plots and organize results")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        generate_all_plots(s)
