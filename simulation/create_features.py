import os
import argparse
import pandas as pd
from dataset_temporal import load_temporal_graph_data

def create_features_for_scenario(scenario):
    input_file = f"dataset/{scenario}.csv"
    output_file = f"dataset/features_{scenario}.csv"

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    # Use the same stable vehicle set and final snapshot as the temporal GNN
    # pipeline. This keeps baseline and advanced-model artifacts aligned.
    temporal_data = load_temporal_graph_data(scenario, window_size=5)
    features = pd.DataFrame(
        temporal_data["raw_features"], columns=["x", "y", "speed", "angle"]
    )
    selected_times = temporal_data["timesteps"]

    features.to_csv(output_file, index=False)

    print(f"[{scenario}] Node feature matrix created successfully!")
    print(f"  Temporal window: {selected_times}")
    print(f"  Final timestep: {selected_times[-1]}s")
    print(f"  Vehicles: {len(features)}")
    print(f"  Features per vehicle: {features.shape[1]}")
    print(f"  Shape: {features.shape}")
    print(f"  Saved: {output_file}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create VANET node feature matrix")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"],
                        help="Scenario to process")
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        create_features_for_scenario(s)
