"""Plot corrected evaluation-only temporal CSVs; never trains models."""

import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_scenario(scenario):
    in_dir = "dataset/evaluation_only_corrected_15step"
    csv_path = f"{in_dir}/temporal_15step_{scenario}.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)
    out_dir = f"../results/{scenario}/plots_evaluation_only_15step"
    os.makedirs(out_dir, exist_ok=True)

    metrics = [
        ("CHCR", "CHCR (lower is better)"),
        ("CH_Lifetime_s", "CH lifetime (higher is better)"),
        ("1Hop_Conn_%", "1-hop connectivity (%)"),
        ("Path_Reach_%", "Path reachability (%)"),
        ("Delay_us", "Analytical delay (microseconds)"),
        ("Throughput_Kbps", "Analytical throughput (Kbps)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, (column, label) in zip(axes.flat, metrics):
        ax.bar(df["Model"], df[column], color="#357ABD")
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"Corrected 15-Step Saved-Checkpoint Temporal Evaluation: {scenario}\n"
        f"{int(df['Eval_Vehicles'].iloc[0])} common vehicles",
        fontsize=14,
    )
    fig.tight_layout()
    output = f"{out_dir}/temporal_15step_metrics_{scenario}.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()
    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    frames = [plot_scenario(s) for s in scenarios]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv("dataset/evaluation_only_corrected_15step/temporal_15step_all_scenarios.csv", index=False)
    print("Saved: dataset/evaluation_only_corrected_15step/temporal_15step_all_scenarios.csv")


if __name__ == "__main__":
    main()
