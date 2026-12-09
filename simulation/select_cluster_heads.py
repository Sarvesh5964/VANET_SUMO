import os
import argparse
import pandas as pd
import numpy as np

def select_cluster_heads_for_scenario(scenario):
    clusters_file = f"dataset/clusters_{scenario}.csv"
    features_file = f"dataset/features_{scenario}.csv"
    adjacency_file = f"dataset/adjacency_{scenario}.csv"
    output_file = f"dataset/cluster_heads_{scenario}.csv"

    if not os.path.exists(clusters_file) or not os.path.exists(features_file) or not os.path.exists(adjacency_file):
        print(f"Error: Missing prerequisites for {scenario}.")
        return

    clusters = pd.read_csv(clusters_file)
    features = pd.read_csv(features_file)
    adjacency = pd.read_csv(adjacency_file, header=None).values

    cluster_heads = []

    for cluster_id in sorted(clusters["cluster"].unique()):
        member_indices = clusters[clusters["cluster"] == cluster_id]["vehicle_index"].values

        # Paper Method: Degree Centrality (most connected node within cluster / local neighborhood)
        # Calculate intra-cluster degree and total degree for each member
        sub_adj = adjacency[np.ix_(member_indices, member_indices)]
        intra_degrees = np.sum(sub_adj, axis=1)
        total_degrees = np.sum(adjacency[member_indices, :], axis=1)

        # Primary criterion: Degree Centrality (intra-cluster degree)
        # Secondary tie-breaker: Total neighborhood degree
        combined_score = intra_degrees * 1000.0 + total_degrees

        best_member_idx = np.argmax(combined_score)
        best_vehicle_idx = member_indices[best_member_idx]
        best_degree = intra_degrees[best_member_idx]

        cluster_heads.append({
            "cluster": cluster_id,
            "vehicle_index": best_vehicle_idx,
            "x": features.iloc[best_vehicle_idx]["x"],
            "y": features.iloc[best_vehicle_idx]["y"],
            "speed": features.iloc[best_vehicle_idx]["speed"],
            "angle": features.iloc[best_vehicle_idx]["angle"],
            "intra_degree": int(best_degree),
            "total_degree": int(total_degrees[best_member_idx]),
            "ch_selection_criterion": "degree_centrality"
        })

    result = pd.DataFrame(cluster_heads)
    result.to_csv(output_file, index=False)

    print(f"[{scenario}] Cluster Head Selection completed (Degree Centrality per Paper Algorithm 1)!")
    print(f"  Number of clusters: {len(result)}")
    print(f"  Selected Cluster Heads:\n{result[['cluster', 'vehicle_index', 'intra_degree', 'total_degree', 'speed']].to_string(index=False)}")
    print(f"  Saved: {output_file}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select Cluster Heads using Degree Centrality")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        select_cluster_heads_for_scenario(s)