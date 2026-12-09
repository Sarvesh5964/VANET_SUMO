import os
import pandas as pd

files = [
    "dataset/100_25.csv",
    "dataset/adjacency_100_25.csv",
    "dataset/features_100_25.csv",
    "dataset/gcn_embeddings_100_25.csv",
    "dataset/clusters_100_25.csv",
    "dataset/cluster_heads_100_25.csv",
    "dataset/clustering_evaluation_100_25.csv",
    "gcn_model.pth"
]

print("VANET PIPELINE SUMMARY")
print("=" * 40)

for file in files:
    if os.path.exists(file):
        size = os.path.getsize(file)
        print(f"[OK] {file} ({size:,} bytes)")
    else:
        print(f"[MISSING] {file}")

print("\nPipeline verification completed!")