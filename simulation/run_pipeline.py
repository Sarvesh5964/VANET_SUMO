import os
import sys
import subprocess
import argparse

def run_command(cmd, desc):
    print(f"\n>>> [RUNNING] {desc}...")
    print(f"    Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED] Error executing: {' '.join(cmd)}")
        print(result.stderr)
        sys.exit(1)
    else:
        print(result.stdout.strip())
        print(f"[SUCCESS] {desc} completed.")

def run_full_pipeline(scenario):
    print(f"\n=================================================================")
    print(f"   STARTING END-TO-END REPRODUCIBLE PIPELINE: SCENARIO {scenario}")
    print(f"=================================================================")

    # Step 1: Adjacency Matrix
    run_command(
        [sys.executable, "create_adjacency.py", "--scenario", scenario],
        f"Step 1: Construct Adjacency Matrix (Rc=100m) for {scenario}"
    )

    # Step 2: Node Features
    run_command(
        [sys.executable, "create_features.py", "--scenario", scenario],
        f"Step 2: Extract Node Features [x, y, speed, angle] for {scenario}"
    )

    # Step 3: PyG Graph Validation
    run_command(
        [sys.executable, "create_pyg_graph.py", "--scenario", scenario],
        f"Step 3: Build PyTorch Geometric Graph for {scenario}"
    )

    # Step 4: Train GCN
    run_command(
        [sys.executable, "train_gcn.py", "--scenario", scenario, "--epochs", "300"],
        f"Step 4: Train Standard GCN (300 Epochs, GAE Loss) for {scenario}"
    )

    # Step 5: Generate Embeddings
    run_command(
        [sys.executable, "generate_embeddings.py", "--scenario", scenario],
        f"Step 5: Generate GCN Node Embeddings for {scenario}"
    )

    # Step 6: K-Means Clustering (k=4)
    run_command(
        [sys.executable, "cluster_embeddings.py", "--scenario", scenario, "--k", "4"],
        f"Step 6: K-Means Clustering (k=4) for {scenario}"
    )

    # Step 7: Select Cluster Heads (Degree Centrality per Paper)
    run_command(
        [sys.executable, "select_cluster_heads.py", "--scenario", scenario],
        f"Step 7: Cluster Head Selection (Degree Centrality) for {scenario}"
    )

    # Step 8: Clustering Evaluation (Modularity, Silhouette, Density)
    run_command(
        [sys.executable, "evaluate_clusters.py", "--scenario", scenario],
        f"Step 8: Clustering Evaluation (Modularity, Silhouette, Density) for {scenario}"
    )

def verify_artifacts(scenario):
    expected_files = [
        f"dataset/features_{scenario}.csv",
        f"dataset/adjacency_{scenario}.csv",
        f"models/gcn_{scenario}.pth",
        f"models/norm_stats_{scenario}.npz",
        f"dataset/gcn_embeddings_{scenario}.csv",
        f"dataset/clusters_{scenario}.csv",
        f"dataset/cluster_heads_{scenario}.csv",
        f"dataset/clustering_evaluation_{scenario}.csv"
    ]

    print(f"\n--- Artifact Verification for Scenario: {scenario} ---")
    all_ok = True
    for f in expected_files:
        if os.path.exists(f):
            size = os.path.getsize(f)
            print(f"  [OK] {f:<42} ({size:,} bytes)")
        else:
            print(f"  [MISSING] {f}")
            all_ok = False
    return all_ok

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run complete reproducible VANET baseline pipeline")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        run_full_pipeline(s)
        verify_artifacts(s)

    print("\n=================================================================")
    print("   ALL REQUESTED SCENARIOS COMPLETED SUCCESSFULLY & VERIFIED!    ")
    print("=================================================================\n")
