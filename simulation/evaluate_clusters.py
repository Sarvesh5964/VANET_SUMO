import os
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import silhouette_score

def compute_modularity(adjacency, cluster_labels):
    """Computes Newman's modularity score Q for community structure."""
    m = np.sum(adjacency) / 2.0
    if m == 0:
        return 0.0

    degrees = np.sum(adjacency, axis=1)
    q = 0.0
    num_nodes = len(cluster_labels)

    for i in range(num_nodes):
        for j in range(num_nodes):
            if cluster_labels[i] == cluster_labels[j]:
                expected = (degrees[i] * degrees[j]) / (2.0 * m)
                q += adjacency[i, j] - expected

    return float(q / (2.0 * m))

def compute_cluster_density(adjacency, cluster_labels):
    """Computes the average intra-cluster link density D."""
    unique_clusters = np.unique(cluster_labels)
    densities = []

    for c in unique_clusters:
        members = np.where(cluster_labels == c)[0]
        n_c = len(members)
        if n_c <= 1:
            densities.append(0.0)
            continue
        sub_adj = adjacency[np.ix_(members, members)]
        edges_c = np.sum(sub_adj) / 2.0
        possible_edges = n_c * (n_c - 1) / 2.0
        densities.append(edges_c / possible_edges)

    return float(np.mean(densities))

def evaluate_scenario(scenario):
    clusters_file = f"dataset/clusters_{scenario}.csv"
    heads_file = f"dataset/cluster_heads_{scenario}.csv"
    features_file = f"dataset/features_{scenario}.csv"
    adjacency_file = f"dataset/adjacency_{scenario}.csv"
    embeddings_file = f"dataset/gcn_embeddings_{scenario}.csv"
    output_file = f"dataset/clustering_evaluation_{scenario}.csv"

    if not all(os.path.exists(f) for f in [clusters_file, heads_file, features_file, adjacency_file, embeddings_file]):
        print(f"Error: Missing prerequisites for evaluation of {scenario}.")
        return

    clusters = pd.read_csv(clusters_file)
    heads = pd.read_csv(heads_file)
    features = pd.read_csv(features_file)
    adjacency = pd.read_csv(adjacency_file, header=None).values
    embeddings = pd.read_csv(embeddings_file, header=None).values

    labels = clusters["cluster"].values

    # 1. Modularity Q
    modularity_q = compute_modularity(adjacency, labels)

    # 2. Silhouette Score S (on embeddings)
    if len(np.unique(labels)) > 1:
        sil_score = float(silhouette_score(embeddings, labels))
    else:
        sil_score = 0.0

    # 3. Cluster Density D
    density_d = compute_cluster_density(adjacency, labels)

    # Per-cluster stats
    cluster_stats = []
    for c_id in sorted(clusters["cluster"].unique()):
        members = clusters[clusters["cluster"] == c_id]["vehicle_index"].values
        ch_row = heads[heads["cluster"] == c_id].iloc[0]
        avg_speed = features.iloc[members]["speed"].mean()

        cluster_stats.append({
            "cluster": c_id,
            "vehicles": len(members),
            "average_speed": round(avg_speed, 3),
            "ch_vehicle_index": int(ch_row["vehicle_index"]),
            "ch_intra_degree": int(ch_row["intra_degree"]),
            "ch_total_degree": int(ch_row["total_degree"]),
            "modularity_Q": round(modularity_q, 4),
            "silhouette_S": round(sil_score, 4),
            "cluster_density_D": round(density_d, 4)
        })

    eval_df = pd.DataFrame(cluster_stats)
    eval_df.to_csv(output_file, index=False)

    print(f"==================================================")
    print(f"[{scenario}] Clustering Evaluation (Paper Step 4a Metrics)")
    print(f"==================================================")
    print(f"  Modularity Score (Q) : {modularity_q:.4f}")
    print(f"  Silhouette Score (S) : {sil_score:.4f}")
    print(f"  Cluster Density (D)  : {density_d:.4f}")
    print(f"  Number of Clusters   : {len(eval_df)}")
    print(f"  Cluster Heads Selected: {eval_df['ch_vehicle_index'].tolist()}")
    print(f"\nDetailed Cluster Breakdown:")
    print(eval_df[["cluster", "vehicles", "average_speed", "ch_vehicle_index", "ch_intra_degree"]].to_string(index=False))
    print(f"\nSaved evaluation summary: {output_file}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VANET Clustering Metrics")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        evaluate_scenario(s)