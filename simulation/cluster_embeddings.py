import os
import argparse
import pandas as pd
from sklearn.cluster import KMeans

def cluster_embeddings_for_scenario(scenario, num_clusters=4, seed=42):
    input_file = f"dataset/gcn_embeddings_{scenario}.csv"
    output_file = f"dataset/clusters_{scenario}.csv"

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Generate embeddings first.")
        return

    embeddings = pd.read_csv(input_file, header=None).values

    kmeans = KMeans(n_clusters=num_clusters, random_state=seed, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    result = pd.DataFrame({
        "vehicle_index": range(len(cluster_labels)),
        "cluster": cluster_labels
    })

    result.to_csv(output_file, index=False)

    print(f"[{scenario}] K-Means clustering completed successfully!")
    print(f"  Vehicles: {len(embeddings)}")
    print(f"  Number of clusters: {num_clusters} (Paper benchmark k in [2, 6])")
    print(f"  Cluster distribution:\n{result['cluster'].value_counts().sort_index().to_string()}")
    print(f"  Saved: {output_file}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster GCN embeddings using K-Means")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--k", type=int, default=4, help="Number of clusters (default: 4 from reference paper)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        cluster_embeddings_for_scenario(s, num_clusters=args.k, seed=args.seed)