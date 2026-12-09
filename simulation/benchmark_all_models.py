import os
import argparse
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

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

def benchmark_models(scenario, k_values=[2, 3, 4, 5, 6], seed=42):
    adjacency_file = f"dataset/adjacency_{scenario}.csv"
    adjacency = pd.read_csv(adjacency_file, header=None).values

    models = [
        ("GCN", f"dataset/embeddings_gcn_{scenario}.csv"),
        ("MixHopGCN", f"dataset/embeddings_mixhopgcn_{scenario}.csv"),
        ("VAST-GCN", f"dataset/embeddings_vast_gcn_{scenario}.csv"),
        ("DANMF+Attn", f"dataset/embeddings_danmf_{scenario}.csv")
    ]

    records = []

    print(f"\n=========================================================================")
    print(f" COMPREHENSIVE BENCHMARK: 4 MODELS ON SCENARIO {scenario}")
    print(f"=========================================================================")

    for name, emb_file in models:
        if not os.path.exists(emb_file):
            print(f"Warning: Missing embeddings {emb_file}")
            continue

        embeddings = pd.read_csv(emb_file, header=None).values

        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = kmeans.fit_predict(embeddings)

            mod_q = compute_modularity(adjacency, labels)
            sil_s = silhouette_score(embeddings, labels)
            db_s = davies_bouldin_score(embeddings, labels)
            dens_d = compute_cluster_density(adjacency, labels)

            records.append({
                "Scenario": scenario,
                "Model": name,
                "Clusters_k": k,
                "Modularity_Q": round(mod_q, 4),
                "Silhouette_S": round(sil_s, 4),
                "Davies_Bouldin_DB": round(db_s, 4),
                "Cluster_Density_D": round(dens_d, 4)
            })

    results_df = pd.DataFrame(records)
    out_csv = f"dataset/all_models_clustering_comparison_{scenario}.csv"
    results_df.to_csv(out_csv, index=False)

    print(f"\nComparative Benchmark Table (Scenario {scenario}):")
    # Display formatted pivot-like or ordered table
    print(results_df.to_string(index=False))
    print(f"\nSaved benchmark results to: {out_csv}\n")
    return results_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark all models including DANMF+Attention")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        benchmark_models(s)
