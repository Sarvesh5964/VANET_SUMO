# Experimental Results Validation

## Evidence inspected

- Reference paper: `Major_project_ppt/Research_paper.pdf` and extracted text `paper_extracted.txt`.
- Proposed-model draft: `VANET_Journal_Draft_Updated.pdf` and source draft `PAPER_DRAFT.md`.
- Scenario data: `simulation/dataset/100_10.csv`, `100_25.csv`, `500_10.csv`, and `1000_10.csv`.
- Prepared graph data: scenario feature CSVs, adjacency CSVs, cluster CSVs, and saved embeddings.
- Model source: `gcn_model.py`, `mixhop_model.py`, `vast_gcn_model.py`, `danmf_model.py`, and `mobility_ch_selection.py`.
- Training/evaluation scripts: `train_models.py`, `train_danmf.py`, `benchmark_all_models.py`, `run_multiseed.py`, `run_ablation.py`, `traditional_baselines.py`, `zero_shot_eval.py`, and corrected temporal evaluation scripts.
- Frozen-results manifest: `FINAL_RESULTS_MANIFEST.md`.
- Result tables and figures under `simulation/dataset/`, `results/`, and `simulation/models/`.

## Verified implementation

The repository contains checkpoints for GCN, MixHopGCN, VAST-GCN, and DANMF for all four scenarios. The source code verifies the following defaults: 300 epochs, Adam with learning rate 0.01, GCN hidden width 16, MixHop powers [0, 1, 2], VAST-GCN transformer/channel/spatial attention followed by GCN layers, and DANMF widths [N, 64, 32, 8].

The graph uses a 100 m communication range and node features x, y, speed, and angle. The DANMF attention code applies learned sigmoid query-key attention, `exp(-abs(delta_v)/5)`, directional cosine alignment, adjacency plus self-loops, symmetrization, and maximum normalization. The encoder/decoder weights are projected to non-negative values after optimizer steps.

## Verified scenarios and seeds

The verified scenarios are `100_10`, `100_25`, `500_10`, and `1000_10`. The five-seed artifact set uses 42, 123, 456, 789, and 1024. Corrected temporal windows are 5--19, 3--17, 378--392, and 19--33, with common active-node counts 100, 100, 166, and 995 respectively.

## Verified results included

- Five-seed silhouette comparison across all four scenarios and all four learned models.
- Five-seed modularity and Davies-Bouldin comparison.
- Representative DANMF, VAST-GCN, and MAL-ACH ablations.
- Focused 100_10 MAL-ACH stability result: full CHCR 0.0536 and lifetime 8.57 s; without LET 0.0714 and 7.50 s; degree-only 0.1429 and 5.00 s.
- Scalability plots, zero-shot transfer plot, spatial cluster map, and corrected temporal figure.

The final manuscript intentionally presents only three result themes in the main results chapter: silhouette separation across scenarios, MAL-ACH CH stability, and zero-shot transfer. Other metrics remain discussed as interpretation or limitations rather than being added as extra result tables.

## Discrepancies and interpretation

1. The earlier draft described MAL-ACH as a four-term score using LET, RMS, community centrality, and degree centrality with weights 0.35, 0.25, 0.20, and 0.20. The verified implementation instead uses five terms: 0.35 LET, 0.25 intra-cluster connectivity, 0.20 DANMF community contribution, 0.10 overall centrality, and 0.10 incumbent lifetime. The complete manuscript uses the code-verified formula and identifies this discrepancy explicitly.
2. The earlier draft described an 80 m (0.8 R_c) and 15% connectivity safety rule. The verified selector checks at least 80% reachability and maximum distance no greater than the 100 m communication range. The manuscript reports the implementation rather than the earlier shorthand.
3. The corrected 15-step temporal pass reuses saved embeddings and uses a seed-42 checkpoint identifier. It is an evaluation-only consistency check, not a new five-seed temporal estimate.
4. Delay and throughput values are analytical proxies based on transmission and propagation calculations. They are not packet-level measurements from Veins, ns-3, or a wireless channel simulator.
5. Nominal 500- and 1000-vehicle labels are demand labels. The number of common active vehicles in a selected temporal window can be lower.

## Missing evidence not claimed

- No hardware-independent training-time claim is made.
- No packet-delivery ratio, packet loss, channel fading, or 5G-NR validation is claimed.
- No universal metric winner is claimed; DANMF+Attn leads latent separation, while GCN/VAST-GCN often lead physical modularity.
