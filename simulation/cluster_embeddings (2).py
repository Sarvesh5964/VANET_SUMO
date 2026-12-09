import pandas as pd
from sklearn.cluster import KMeans

input_file = "dataset/gcn_embeddings_100_25.csv"
output_file = "dataset/clusters_100_25.csv"

embeddings = pd.read_csv(
    input_file,
    header=None
).values

num_clusters = 10

kmeans = KMeans(
    n_clusters=num_clusters,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(embeddings)

result = pd.DataFrame({
    "vehicle_index": range(len(cluster_labels)),
    "cluster": cluster_labels
})

result.to_csv(
    output_file,
    index=False
)

print("Clustering completed successfully!")
print("Vehicles:", len(embeddings))
print("Number of clusters:", num_clusters)

print("Cluster sizes:")
print(
    result["cluster"]
    .value_counts()
    .sort_index()
)

print("Saved:", output_file)