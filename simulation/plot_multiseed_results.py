"""
=============================================================================
  CONVERGENCE CURVES & MULTI-SEED RESULT PLOTS
  Generates publication-ready figures from multi-seed experiment results.
=============================================================================
"""
import os
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


def plot_convergence_curves(scenario, out_dir):
    """Plot Loss vs Epoch for all models, with per-seed bands (mean +/- std)."""
    ms_dir = "dataset/multiseed_corrected_15step"
    models = {
        "GCN": "gcn",
        "MixHop-GCN": "mixhopgcn",
        "VAST-GCN": "vast_gcn",
        "DANMF+Attn": "danmf_attn",
    }
    colors = {"GCN": "#E74C3C", "MixHop-GCN": "#3498DB",
              "VAST-GCN": "#2ECC71", "DANMF+Attn": "#9B59B6"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: All models together (log scale may help since DANMF loss is much smaller)
    ax = axes[0]
    for display_name, file_key in models.items():
        pattern = f"{ms_dir}/loss_curve_{file_key}_seed*_{scenario}.csv"
        files = sorted(glob.glob(pattern))
        if not files:
            continue

        all_losses = []
        for f in files:
            df = pd.read_csv(f)
            all_losses.append(df["loss"].values)

        all_losses = np.array(all_losses)  # [n_seeds, n_epochs]
        mean_loss = np.mean(all_losses, axis=0)
        std_loss = np.std(all_losses, axis=0)
        epochs = np.arange(1, len(mean_loss) + 1)

        ax.plot(epochs, mean_loss, linewidth=2, label=display_name, color=colors[display_name])
        ax.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss,
                         alpha=0.15, color=colors[display_name])

    ax.set_title(f"Training Convergence ({scenario})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_yscale("log")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Zoomed-in for GCN family (excluding DANMF for scale)
    ax2 = axes[1]
    for display_name, file_key in models.items():
        if display_name == "DANMF+Attn":
            continue
        pattern = f"{ms_dir}/loss_curve_{file_key}_seed*_{scenario}.csv"
        files = sorted(glob.glob(pattern))
        if not files:
            continue

        all_losses = []
        for f in files:
            df = pd.read_csv(f)
            all_losses.append(df["loss"].values)

        all_losses = np.array(all_losses)
        mean_loss = np.mean(all_losses, axis=0)
        std_loss = np.std(all_losses, axis=0)
        epochs = np.arange(1, len(mean_loss) + 1)

        ax2.plot(epochs, mean_loss, linewidth=2, label=display_name, color=colors[display_name])
        ax2.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss,
                          alpha=0.15, color=colors[display_name])

    ax2.set_title(f"GCN Family Convergence ({scenario})", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Loss (GAE)", fontsize=11)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    out_path = f"{out_dir}/convergence_curves_{scenario}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {out_path}")


def plot_multiseed_clustering_comparison(scenario, out_dir):
    """Plot Modularity and Silhouette with error bars across seeds."""
    ms_dir = "dataset/multiseed_corrected_15step"
    agg_file = f"{ms_dir}/agg_clustering_{scenario}.csv"
    if not os.path.exists(agg_file):
        print(f"  [SKIP] {agg_file} not found")
        return

    df = pd.read_csv(agg_file)
    models = df["Model"].unique()
    colors = {"GCN": "#E74C3C", "MixHopGCN": "#3498DB",
              "VAST-GCN": "#2ECC71", "DANMF+Attn": "#9B59B6"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Modularity
    ax = axes[0]
    for m in models:
        sub = df[df["Model"] == m].sort_values("k")
        c = colors.get(m, "#333333")
        ax.errorbar(sub["k"], sub["Modularity_mean"], yerr=sub["Modularity_std"],
                    marker="o", linewidth=2, capsize=4, label=m, color=c)
    ax.set_title(f"Modularity (Q) vs Clusters ({scenario})\n5-Seed Mean +/- Std", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Modularity Q (higher = better)", fontsize=11)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Silhouette
    ax2 = axes[1]
    for m in models:
        sub = df[df["Model"] == m].sort_values("k")
        c = colors.get(m, "#333333")
        ax2.errorbar(sub["k"], sub["Silhouette_mean"], yerr=sub["Silhouette_std"],
                     marker="s", linewidth=2, capsize=4, label=m, color=c)
    ax2.set_title(f"Silhouette (S) vs Clusters ({scenario})\n5-Seed Mean +/- Std", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax2.set_ylabel("Silhouette Score (higher = better)", fontsize=11)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    out_path = f"{out_dir}/multiseed_clustering_{scenario}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {out_path}")


def plot_multiseed_temporal_bars(scenario, out_dir):
    """Bar chart of CHCR and CH Lifetime with error bars."""
    ms_dir = "dataset/multiseed_corrected_15step"
    agg_file = f"{ms_dir}/agg_temporal_{scenario}.csv"
    if not os.path.exists(agg_file):
        print(f"  [SKIP] {agg_file} not found")
        return

    df = pd.read_csv(agg_file)
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#9B59B6', '#F39C12']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # CHCR
    ax = axes[0]
    bars = ax.bar(df["Model"], df["CHCR_mean"], yerr=df["CHCR_std"],
                  color=colors[:len(df)], capsize=5, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, df["CHCR_mean"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_title(f"CH Change Rate ({scenario})\n5-Seed Mean +/- Std", fontsize=12, fontweight="bold")
    ax.set_ylabel("CHCR (lower = better)", fontsize=11)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    # CH Lifetime
    ax2 = axes[1]
    bars = ax2.bar(df["Model"], df["CH_Lifetime_s_mean"], yerr=df["CH_Lifetime_s_std"],
                   color=colors[:len(df)], capsize=5, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, df["CH_Lifetime_s_mean"]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{val:.1f}s", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax2.set_title(f"CH Lifetime ({scenario})\n5-Seed Mean +/- Std", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Avg CH Lifetime (s) (higher = better)", fontsize=11)
    ax2.tick_params(axis="x", rotation=20)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    # Throughput
    ax3 = axes[2]
    bars = ax3.bar(df["Model"], df["Throughput_Kbps_mean"], yerr=df["Throughput_Kbps_std"],
                   color=colors[:len(df)], capsize=5, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, df["Throughput_Kbps_mean"]):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax3.set_title(f"Effective Throughput ({scenario})\n5-Seed Mean +/- Std", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Throughput (Kbps) (higher = better)", fontsize=11)
    ax3.tick_params(axis="x", rotation=20)
    ax3.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    out_path = f"{out_dir}/multiseed_temporal_bars_{scenario}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {out_path}")


def plot_multiseed_dynamic_stability(scenario, out_dir):
    """Radar/grouped bar of dynamic sliding-window stability results."""
    ms_dir = "dataset/multiseed_corrected_15step"
    agg_file = f"{ms_dir}/agg_dynamic_{scenario}.csv"
    if not os.path.exists(agg_file):
        print(f"  [SKIP] {agg_file} not found")
        return

    df = pd.read_csv(agg_file)
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#9B59B6']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Cluster Stability %
    ax = axes[0]
    bars = ax.bar(df["Model"], df["Stability_%_mean"], yerr=df["Stability_%_std"],
                  color=colors[:len(df)], capsize=5, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, df["Stability_%_mean"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_title(f"Dynamic Cluster Stability ({scenario})\n5-Seed Mean +/- Std", fontsize=12, fontweight="bold")
    ax.set_ylabel("Cluster Stability % (higher = better)", fontsize=11)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    # CHCR
    ax2 = axes[1]
    bars = ax2.bar(df["Model"], df["CHCR_mean"], yerr=df["CHCR_std"],
                   color=colors[:len(df)], capsize=5, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, df["CHCR_mean"]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax2.set_title(f"Dynamic CHCR ({scenario})\n5-Seed Mean +/- Std", fontsize=12, fontweight="bold")
    ax2.set_ylabel("CHCR (lower = better)", fontsize=11)
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    out_path = f"{out_dir}/multiseed_dynamic_stability_{scenario}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate multi-seed publication plots")
    parser.add_argument("--scenario", type=str, default="all",
                        choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]

    for scenario in scenarios:
        out_dir = f"../results/{scenario}/plots_corrected_15step"
        os.makedirs(out_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"  GENERATING MULTI-SEED PLOTS: {scenario}")
        print(f"{'='*60}")

        plot_convergence_curves(scenario, out_dir)
        plot_multiseed_clustering_comparison(scenario, out_dir)
        plot_multiseed_temporal_bars(scenario, out_dir)
        plot_multiseed_dynamic_stability(scenario, out_dir)

    print("\nAll multi-seed plots generated!\n")


if __name__ == "__main__":
    main()
