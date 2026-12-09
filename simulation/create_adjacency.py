import os
import argparse
import pandas as pd
import numpy as np
from dataset_temporal import load_temporal_graph_data

def create_adjacency_for_scenario(scenario, communication_range=100.0):
    input_file = f"dataset/{scenario}.csv"
    output_file = f"dataset/adjacency_{scenario}.csv"

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    # Match the exact stable vehicle set and final snapshot used by temporal
    # training, embedding extraction, and temporal evaluation.
    temporal_data = load_temporal_graph_data(
        scenario, window_size=5, communication_range=communication_range
    )
    adjacency_matrix = temporal_data["adjacency"]
    selected_times = temporal_data["timesteps"]

    # Save adjacency matrix without headers or index
    pd.DataFrame(adjacency_matrix).to_csv(output_file, index=False, header=False)

    print(f"[{scenario}] Adjacency matrix created successfully!")
    print(f"  Temporal window: {selected_times}")
    print(f"  Final timestep: {selected_times[-1]}s")
    print(f"  Vehicles: {adjacency_matrix.shape[0]}")
    print(f"  Communication range: {communication_range}m")
    print(f"  Matrix shape: {adjacency_matrix.shape}")
    print(f"  Total bidirectional connections: {np.sum(adjacency_matrix)}")
    print(f"  Saved: {output_file}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create VANET adjacency matrix")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"],
                        help="Scenario to process")
    parser.add_argument("--range", type=float, default=100.0, help="Communication range in meters")
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        create_adjacency_for_scenario(s, args.range)
