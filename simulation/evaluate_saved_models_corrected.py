"""Evaluation-only corrected temporal protocol.

Loads the existing saved checkpoints and evaluates them over a corrected
15-timestep, vehicle-ID-consistent window. This script does not train, update,
or overwrite model weights and does not modify ablation code.
"""

import argparse
import os
import pandas as pd
import torch

from dataset_temporal import load_temporal_graph_data
from run_multiseed import run_temporal_ch_stability


def load_saved_embeddings(scenario):
    """Load existing embedding CSVs; no model construction or training."""
    paths = {
        "GCN": f"dataset/embeddings_gcn_{scenario}.csv",
        "MixHopGCN": f"dataset/embeddings_mixhopgcn_{scenario}.csv",
        "VAST-GCN": f"dataset/embeddings_vast_gcn_{scenario}.csv",
        "DANMF+Attn": f"dataset/embeddings_danmf_{scenario}.csv",
    }
    embeddings = {}
    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing saved embedding file: {path}")
        embeddings[name] = pd.read_csv(path, header=None).values
    return embeddings


def evaluate_scenario(scenario, steps=15, k=4, checkpoint_seed=42):
    torch.manual_seed(checkpoint_seed)
    data = load_temporal_graph_data(scenario, window_size=5)
    embeddings = load_saved_embeddings(scenario)

    temporal = run_temporal_ch_stability(
        scenario, embeddings, data, num_timesteps=steps, k=k, seed=checkpoint_seed
    )
    out_dir = "dataset/evaluation_only_corrected_15step"
    os.makedirs(out_dir, exist_ok=True)
    temporal.insert(0, "Evaluation", "saved_checkpoint_eval_only")
    temporal.insert(1, "Checkpoint_Seed", checkpoint_seed)
    temporal.to_csv(f"{out_dir}/temporal_15step_{scenario}.csv", index=False)

    print(f"[{scenario}] saved-checkpoint evaluation complete; no training performed")
    print(f"  Temporal: {out_dir}/temporal_15step_{scenario}.csv")


def main():
    parser = argparse.ArgumentParser(description="Evaluation-only corrected temporal protocol")
    parser.add_argument("--scenario", default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--checkpoint-seed", type=int, default=42)
    args = parser.parse_args()
    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for scenario in scenarios:
        evaluate_scenario(scenario, steps=args.steps, k=args.k, checkpoint_seed=args.checkpoint_seed)


if __name__ == "__main__":
    main()
