import os
import argparse
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from dataset_temporal import load_temporal_graph_data

def compute_modularity(adjacency, cluster_labels):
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

def evaluate_model_clustering(scenario, k_values=[2, 3, 4, 5, 6], seed=42):
    # Embeddings are produced from the five-step stable temporal window, so
    # evaluate them against the adjacency of that same vehicle set.
    temporal_data = load_temporal_graph_data(scenario, window_size=5)
    adjacency = temporal_data["adjacency"]

    models = ["gcn", "mixhopgcn", "vast_gcn"]
    records = []

    print(f"\n========================================================")
    print(f" CLUSTERING BENCHMARK & COMPARISON: SCENARIO {scenario}")
    print(f"========================================================")

    for m in models:
        emb_file = f"dataset/embeddings_{m}_{scenario}.csv"
        if not os.path.exists(emb_file):
            print(f"Missing embeddings: {emb_file}")
            continue

        embeddings = pd.read_csv(emb_file, header=None).values
        if embeddings.shape[0] != adjacency.shape[0]:
            raise ValueError(
                f"{m} embeddings contain {embeddings.shape[0]} nodes, but the "
                f"temporal adjacency contains {adjacency.shape[0]}. Regenerate "
                "artifacts for this scenario before benchmarking."
            )

        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = kmeans.fit_predict(embeddings)

            # Compute Paper Step 4a Metrics
            mod_q = compute_modularity(adjacency, labels)
            sil_s = silhouette_score(embeddings, labels)
            dens_d = compute_cluster_density(adjacency, labels)

            records.append({
                "Scenario": scenario,
                "Model": m.upper().replace("_", "-"),
                "Clusters_k": k,
                "Modularity_Q": round(mod_q, 4),
                "Silhouette_S": round(sil_s, 4),
                "Cluster_Density_D": round(dens_d, 4)
            })

    results_df = pd.DataFrame(records)
    out_csv = f"dataset/clustering_comparison_{scenario}.csv"
    results_df.to_csv(out_csv, index=False)

    print(f"\nComparative Evaluation Table across k in {k_values}:")
    print(results_df.to_string(index=False))
    print(f"\nSaved comparison to: {out_csv}\n")
    return results_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare clustering metrics across models")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        evaluate_model_clustering(s)
