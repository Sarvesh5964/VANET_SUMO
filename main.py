import os
import sys
import argparse
import subprocess

def run_step(cmd_args, desc):
    print(f"\n==========================================================================")
    print(f" >>> [EXECUTING] {desc}")
    print(f"==========================================================================")
    cmd = [sys.executable] + cmd_args
    res = subprocess.run(cmd, cwd="simulation")
    if res.returncode != 0:
        print(f"\n[ERROR] Step failed: {desc}")
        sys.exit(res.returncode)

def main():
    parser = argparse.ArgumentParser(
        description="VANET Dynamic Graph Clustering & Robust CH Selection Master Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --stage all                 # Run entire research pipeline end-to-end
  python main.py --stage baseline            # Run fixed plain GCN baseline
  python main.py --stage vast_gcn            # Train & evaluate VAST-GCN and MixHopGCN
  python main.py --stage danmf               # Train & evaluate DANMF + Attention
  python main.py --stage enhancement         # Evaluate Proposed MAL-ACH Enhancement
  python main.py --stage plots               # Generate all publication figures
        """
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "baseline", "vast_gcn", "danmf", "enhancement", "temporal", "plots", "multiseed", "ablation", "traditional", "zeroshot"],
        help="Pipeline stage to execute (default: all)"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["100_10", "100_25", "500_10", "1000_10", "all"],
        help="Traffic scenario (default: all)"
    )
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]

    print("\n" + "="*75)
    print("   VANET CLUSTERING & ROBUST CLUSTER HEAD SELECTION RESEARCH SUITE")
    print("   Reference: VAST-GCN (IJNDC 2025) & Proposed MAL-ACH Enhancement")
    print("="*75)

    if args.stage in ["baseline", "all"]:
        for s in scenarios:
            run_step(["run_pipeline.py", "--scenario", s], f"Baseline GCN Pipeline ({s})")

    if args.stage in ["vast_gcn", "all"]:
        for s in scenarios:
            run_step(["train_models.py", "--scenario", s], f"Train GCN, MixHop, VAST-GCN ({s})")
            run_step(["generate_embeddings_all.py", "--scenario", s], f"Extract Embeddings ({s})")
            run_step(["compare_clustering.py", "--scenario", s], f"Benchmark Clustering across k in [2..6] ({s})")

    if args.stage in ["danmf", "all"]:
        for s in scenarios:
            run_step(["train_danmf.py", "--scenario", s], f"Train DANMF + Attention ({s})")
            run_step(["benchmark_all_models.py", "--scenario", s], f"4-Model Benchmark ({s})")

    if args.stage in ["enhancement", "temporal", "all"]:
        for s in scenarios:
            run_step(["temporal_ch_evaluation.py", "--scenario", s, "--steps", "15"],
                     f"Multi-Timestep Temporal CH Stability Evaluation ({s})")
            run_step(["dynamic_cluster_stability.py", "--scenario", s, "--steps", "15"],
                     f"Dynamic Sliding-Window Clustering Stability Evaluation ({s})")

    if args.stage in ["plots", "all"]:
        for s in scenarios:
            run_step(["generate_plots.py", "--scenario", s], f"Generate Publication Figures ({s})")

    if args.stage == "multiseed":
        run_step(["run_multiseed.py", "--scenario", args.scenario],
                 f"Multi-Seed Training & Evaluation (5 seeds × {args.scenario})")

    if args.stage in ["ablation", "all"]:
        run_step(["run_ablation.py", "--scenario", args.scenario],
                 f"Phase 2 Ablation Study (5 seeds × {args.scenario})")

    if args.stage in ["traditional", "all"]:
        run_step(["traditional_baselines.py", "--scenario", args.scenario],
                 f"Traditional Non-ML Baselines (Lowest-ID, MOBIC, WCA)")

    if args.stage in ["zeroshot", "all"]:
        run_step(["zero_shot_eval.py"],
                 f"Zero-Shot Cross-Scenario Generalization Evaluation (5 seeds)")

    print("\n" + "="*75)
    print("   ALL REQUESTED STAGES COMPLETED SUCCESSFULLY!")
    print("   All results and high-resolution plots are available in results/")
    print("="*75 + "\n")

if __name__ == "__main__":
    main()
