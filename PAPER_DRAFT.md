# Kinematic-Guided Deep Non-Negative Matrix Factorization and Mobility-Adaptive Cluster Head Selection in Vehicular Ad-Hoc Networks

**Authors:** Research Suite Team  
**Target Venue:** IEEE Transactions on Vehicular Technology / IEEE Access  
**Date:** October 2026  

---

## Abstract

Vehicular Ad-Hoc Networks (VANETs) rely on cluster-based topologies to enable efficient Vehicle-to-Vehicle (V2V) communication. However, rapid vehicular mobility disrupts network links and causes frequent Cluster Head (CH) re-elections. This paper evaluates a two-stage framework for mobility-resilient VANET clustering: **(1) Deep Autoencoder-like Non-negative Matrix Factorization with Vehicular Kinematic Attention (DANMF+Attn)** for community discovery, and **(2) Mobility-Aware Link-Stability Adaptive Cluster Head Selection (MAL-ACH)** for CH selection. Kinematic attention incorporates relative-speed and directional-alignment information when constructing the clustering representation, while MAL-ACH combines link-expiration, mobility, and centrality signals.

We conduct evaluations across four SUMO-simulated scenarios (nominal demands of 100, 500, and 1000 vehicles; speeds up to 25 m/s) using five random seeds. DANMF+Attn achieved the strongest latent-space cluster separation, with Silhouette scores of **0.7908 ± 0.1498** for `100_10` and **0.6946 ± 0.0165** for the high-load `1000_10` scenario. GCN and VAST-GCN achieved higher physical-graph modularity in several scenarios, demonstrating a trade-off between topological cohesion and latent-space separation. We also report ablations, traditional non-ML baselines, and zero-shot transfer from `100_10` to unseen speed and density conditions.


**Keywords:** Vehicular Ad-Hoc Networks (VANETs), Deep Non-negative Matrix Factorization (DANMF), Graph Neural Networks (GNNs), Kinematic Attention, Mobility-Aware Clustering, Cluster Head Selection, Link Expiration Time (LET).

---

## I. Introduction

Vehicular Ad-Hoc Networks (VANETs) serve as a foundational pillar for Intelligent Transportation Systems (ITS), enabling critical safety applications such as collision avoidance, dynamic traffic management, and autonomous platooning. Because direct communication between all pairs of moving vehicles introduces prohibitive message overhead and wireless channel congestion, **clustering** is widely adopted. In a clustered topology, vehicles are grouped into localized sub-networks, each led by a **Cluster Head (CH)** responsible for intra-cluster coordination and inter-cluster message forwarding.

Despite its advantages, VANET clustering faces severe challenges due to high mobility:
1. **Topology Instability:** High relative velocities cause frequent link breakages, leading to premature cluster dissolution and "ping-pong" CH re-elections.
2. **Topology-Kinematic Mismatch:** Standard Graph Convolutional Networks (GCNs) aggregate node features based solely on binary spatial adjacencies, ignoring whether neighboring vehicles are traveling in opposite directions or at drastically different speeds.
3. **Evaluation Deficits:** Existing studies often rely on single-seed evaluations on small vehicle counts ($N \le 100$), lacking statistical significance tests, ablation studies, and scalability validation.

### Novel Contributions
To address these fundamental limitations, this paper makes three key contributions:
1. **Vehicular Kinematic Attention Mechanism:** We introduce a multi-modal affinity modulation module that incorporates exponential relative velocity penalties $\exp(-\Delta v / 5)$ and directional cosine alignment $\frac{1+\cos(\Delta \theta)}{2}$ into deep non-negative matrix factorization (DANMF), achieving high community separation in latent space.
2. **MAL-ACH Selection Protocol with Adaptive Hysteresis:** We formulate the MAL-ACH algorithm combining Link Expiration Time (LET), Relative Mobility Stability (RMS), Community Centrality (CC), and Degree Centrality (DC). We incorporate an **Adaptive Hysteresis Protocol** that automatically triggers safety re-election if an incumbent CH exceeds $80\%$ of communication range ($0.8 R_c$) or if intra-cluster connectivity drops below $15\%$.
3. **Rigorous Multi-Scale Benchmark & Ablation Suite:** We establish an open-source comparative framework evaluating four AI models (GCN, MixHopGCN, VAST-GCN, DANMF+Attn) and three non-ML baselines (Lowest-ID/LBC, MOBIC, WCA) across 5 random seeds under nominal 100-, 500-, and 1000-vehicle scenarios. We conduct a 14-variant ablation study and zero-shot cross-scenario generalizability tests.

---

## II. System Architecture & Problem Formulation

### A. Vehicular Traffic Environment & Graph Construction
We model a dynamic urban vehicular grid of dimension $2.2\text{ km} \times 2.2\text{ km}$ generated via the SUMO traffic simulator. At any timestep $t$, the network is represented as an undirected graph $G^{(t)} = (V^{(t)}, E^{(t)})$, where:
- $V^{(t)}$ represents the set of active vehicles. Scenario names denote nominal demand; the active, temporally common node count can be smaller, especially in the high-density scenario.
- $E^{(t)} = \{(v_i, v_j) \mid d(v_i, v_j) \le R_c\}$ represents wireless V2V links within transmission range $R_c = 100\text{ m}$.
- Node feature vector $\mathbf{x}_i^{(t)} = [x_i, y_i, v_i, \theta_i] \in \mathbb{R}^4$, denoting normalized 2D spatial coordinates $(x,y)$, speed $v$, and movement direction angle $\theta$.

```
  ┌───────────────────────────────────────────────────────────────┐
  │  SUMO Urban Mobility Simulator (100 / 500 / 1000 Vehicles)   │
  │  State per vehicle: (X, Y, Speed, Angle)                      │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  Temporal Graph Generator & Kinematic Feature Extractor       │
  │  Constructs 5-step training/input sequence X_seq: [N, T=5, F=4] │
  │  Computes Binary Adjacency A and Distance Matrix D            │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  Deep Kinematic NMF (DANMF+Attn) Community Discovery          │
  │  Calculates Kinematically Modulated Affinity Matrix S         │
  │  Non-Negative Encoding -> Embeddings H in R^(N x 8)          │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  K-Means Clustering & MAL-ACH Cluster Head Selection          │
  │  Evaluates LET + RMS + CC + DC Scores                         │
  │  Applies Adaptive Range-Safety Hysteresis (0.8 Rc cutoff)     │
  └───────────────────────────────┬───────────────────────────────┘
```

---

## III. Proposed Methodology

### A. Deep Kinematic NMF (DANMF+Attn)
Standard DANMF factorizes a binary adjacency matrix $A$. To incorporate physical dynamics, our **Vehicular Kinematic Attention** computes an affinity tensor $S_{ij}$:

$$S_{ij} = \sigma\left( \frac{Q_i K_j^T}{\sqrt{d_k}} \right) \cdot \exp\left( -\frac{|v_i - v_j|}{v_0} \right) \cdot \left( \frac{1 + \cos(\theta_i - \theta_j)}{2} \right) \cdot (A_{ij} + I_{ij})$$

where $v_0 = 5.0\text{ m/s}$ is the speed decay factor, and $Q = W_Q \mathbf{X}$, $K = W_K \mathbf{X}$ are learned projection matrices. The NMF encoder compresses $S$ through non-negative layers:

$$H^{(l)} = \text{ReLU}(H^{(l-1)} W_+^{(l)}), \quad \text{subject to } W_+^{(l)} \ge 0$$

The objective minimizes Frobenius reconstruction loss with sparsity regularization:

$$\mathcal{L} = \| S - \tilde{S} \|_F^2 + \lambda \sum_{i,j} H_{ij}^{(p)}$$

### B. Mobility-Aware Link-Stability Adaptive CH Selection (MAL-ACH)
For each cluster $k$, candidate vehicle $i$ is evaluated using a 4-factor composite score:

$$W_i = w_1 \cdot \text{LSI}_i + w_2 \cdot \text{RMS}_i + w_3 \cdot \text{CC}_i + w_4 \cdot \text{DC}_i$$

where $(w_1, w_2, w_3, w_4) = (0.35, 0.25, 0.20, 0.20)$.

1. **Link Stability Index (LSI):** Derived from kinematic Link Expiration Time (LET):
   $$\text{LET}_{ij} = \frac{-(ab + cd) + \sqrt{(a^2+c^2)R_c^2 - (ad-bc)^2}}{a^2 + c^2}$$
   $$\text{LSI}_i = \frac{1}{|N_k(i)|} \sum_{j \in N_k(i)} \min\left(1.0, \frac{\text{LET}_{ij}}{60}\right)$$
2. **Relative Mobility Stability (RMS):** $\text{RMS}_i = \exp\left( -\frac{\text{mean}_j |v_i - v_j|}{\bar{v}_k} \right)$
3. **Community Centrality (CC):** $\text{CC}_i = \frac{H_{i,k}}{\sum_{j \in C_k} H_{j,k}}$
4. **Intra-Cluster Degree Centrality (DC):** $\text{DC}_i = \frac{\text{deg}_k(i)}{|C_k| - 1}$

#### Adaptive Hysteresis & Range Safety Protocol
To prevent premature CH changes while guaranteeing connectivity, incumbent $\text{CH}_{\text{inc}}$ is retained if:

$$\max_j(W_j) - W_{\text{inc}} < h_{\text{margin}} \quad \text{AND} \quad d(\text{CH}_{\text{inc}}, v_m) \le 0.8 R_c, \forall v_m \in C_k$$

If any member exceeds $80\text{ m}$ distance or intra-cluster connectivity drops below $15\%$, hysteresis is bypassed and mandatory re-election is triggered.

---

## IV. Experimental Results & Comparative Discussion

The previously generated training, clustering, ablation, and zero-shot artifacts use **5 independent random seeds** (`42, 123, 456, 789, 1024`). The corrected evaluation-only pass was executed in Python 3.13 with the available PyTorch 2.10.0+cpu environment; it reused saved embeddings and did not retrain any model.

### A. Multi-Model Clustering Benchmark Across Vehicle Scales
Table I compares clustering quality across 4 traffic scenarios.

#### Table I: Best Multi-Seed Clustering Quality per Model (Mean ± Std, 5 Seeds)
| Scenario | Model | $k$ | Modularity ($Q$) | Silhouette Score ($S$) | Davies-Bouldin ($DB$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **100_10** | DANMF+Attn | 2 | 0.1522 ± 0.1540 | **0.7908 ± 0.1498** | **0.3314 ± 0.2730** |
| | GCN | 6 | 0.7685 ± 0.0222 | 0.2479 ± 0.0096 | 1.3788 ± 0.0508 |
| | MixHopGCN | 6 | 0.4067 ± 0.0590 | 0.1836 ± 0.0098 | 1.4155 ± 0.0490 |
| | VAST-GCN | 6 | **0.7743 ± 0.0153** | 0.2548 ± 0.0051 | 1.3150 ± 0.0220 |
| **100_25** | DANMF+Attn | 2 | 0.1687 ± 0.1462 | **0.7771 ± 0.1446** | **0.4028 ± 0.2212** |
| | GCN | 6 | **0.7642 ± 0.0251** | 0.2576 ± 0.0110 | 1.3491 ± 0.0468 |
| | MixHopGCN | 2 | 0.0785 ± 0.1448 | 0.4029 ± 0.1312 | 1.0574 ± 0.5518 |
| | VAST-GCN | 6 | 0.7456 ± 0.0199 | 0.2590 ± 0.0140 | 1.2686 ± 0.0330 |
| **500_10** | DANMF+Attn | 2 | 0.1147 ± 0.0655 | **0.7493 ± 0.0213** | **0.4734 ± 0.0467** |
| | GCN | 6 | **0.7711 ± 0.0248** | 0.2273 ± 0.0088 | 1.4061 ± 0.0561 |
| | MixHopGCN | 2 | 0.2042 ± 0.0000 | 0.2321 ± 0.0100 | 1.8561 ± 0.0627 |
| | VAST-GCN | 6 | 0.7064 ± 0.0414 | 0.2310 ± 0.0123 | 1.3320 ± 0.0364 |
| **1000_10** | DANMF+Attn | 2 | 0.1657 ± 0.0134 | **0.6946 ± 0.0165** | **0.4741 ± 0.0254** |
| | GCN | 6 | **0.7426 ± 0.0113** | 0.2378 ± 0.0107 | 1.4441 ± 0.0569 |
| | MixHopGCN | 6 | 0.2304 ± 0.0381 | 0.2086 ± 0.0089 | 1.5353 ± 0.0449 |
| | VAST-GCN | 6 | 0.7302 ± 0.0057 | 0.2405 ± 0.0069 | 1.3803 ± 0.0449 |

*Result:* DANMF+Attn has the highest Silhouette score in every evaluated scenario, while GCN or VAST-GCN has the highest modularity depending on the scenario.

---

### B. 14-Variant Component Ablation Study
To verify the necessity of each architectural component, we evaluated 14 ablation variants across 5 seeds.

#### Table II: Component Ablation Results (100_10 Scenario, 5 Seeds)
| Suite | Model Variant | Modularity ($Q$) | Silhouette ($S$) | Davies-Bouldin ($DB$) |
| :--- | :--- | :---: | :---: | :---: |
| **VAST-GCN** | Full VAST-GCN | 0.7171 ± 0.0295 | 0.2526 ± 0.0144 | 1.3812 ± 0.0567 |
| | − Temporal | 0.6907 ± 0.0096 | 0.2532 ± 0.0306 | 1.3711 ± 0.0725 |
| | − Channel | 0.7065 ± 0.0294 | 0.2364 ± 0.0112 | 1.4509 ± 0.0562 |
| | − Spatial | 0.7144 ± 0.0250 | 0.2491 ± 0.0126 | 1.3727 ± 0.0278 |
| | − All Attention / GCN | 0.7246 ± 0.0163 | 0.2746 ± 0.0088 | 1.3035 ± 0.0850 |
| **DANMF** | Full DANMF+Attn | 0.2889 ± 0.0891 | 0.5764 ± 0.0341 | 0.4525 ± 0.0456 |
| | − Speed Penalty | 0.3266 ± 0.0833 | 0.5713 ± 0.0228 | 0.4767 ± 0.0586 |
| | − Angular Alignment | 0.2866 ± 0.0781 | 0.5887 ± 0.0461 | 0.4803 ± 0.0628 |
| | − Learned Attention | 0.3420 ± 0.0398 | 0.5559 ± 0.0200 | 0.5279 ± 0.0176 |
| | Plain DANMF (No Kinematics) | 0.2941 ± 0.0717 | 0.5791 ± 0.0196 | 0.4613 ± 0.0732 |
| **MAL-ACH** | Full MAL-ACH | CHCR: 0.0536 | Lifetime: 8.57 s | Delay: 85.88 µs |
| | − LET | CHCR: 0.0714 | Lifetime: 7.50 s | Delay: 85.47 µs |
| | − Hysteresis | CHCR: 0.0536 | Lifetime: 8.57 s | Delay: 85.88 µs |
| | Degree Centrality Only | CHCR: 0.1429 | Lifetime: 5.00 s | Delay: 85.92 µs |

*Ablation interpretation:* The results quantify sensitivity to individual components rather than establishing a universal benefit for every component and metric. In this implementation, removing learned attention gives DANMF the largest increase in Davies-Bouldin score (worse separation), and replacing MAL-ACH with degree-only selection increases CHCR from 0.0536 to 0.1429.

---

### C. Traditional Non-ML Baselines
Table III reports the previously generated traditional non-ML baseline measurements. MAL-ACH component results are reported separately in Table II because they use the ablation protocol. Delay and throughput in this table are analytical communication proxies from the evaluation scripts, not packet-level wireless measurements; Table III is not presented as a newly recomputed 15-step packet-level comparison.

#### Table III: Traditional Baseline Temporal Results
| Scenario | Algorithm | CHCR (Lower Better) | CH Lifetime (s) | Delay (µs) | Throughput (Kbps) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **100_10** | Lowest-ID (LBC) | 0.1027 | 4.02 | 67.57 | 6.88 |
| | MOBIC | 0.4737 | 2.05 | 76.84 | 5.81 |
| | WCA | 0.3714 | 2.40 | 74.29 | 6.10 |
| **100_25** | Lowest-ID (LBC) | 0.1647 | 3.68 | 69.12 | 6.70 |
| | MOBIC | 0.3722 | 2.58 | 74.31 | 6.10 |
| | WCA | 0.3758 | 2.64 | 74.39 | 6.09 |
| **500_10** | Lowest-ID (LBC) | 0.0458 | 4.04 | 66.14 | 7.04 |
| | MOBIC | 0.1394 | 2.84 | 68.49 | 6.77 |
| | WCA | 0.1413 | 2.74 | 68.53 | 6.76 |
| **1000_10** | Lowest-ID (LBC) | 0.0708 | 3.56 | 66.77 | 6.97 |
| | MOBIC | 0.3669 | 1.72 | 74.17 | 6.12 |
| | WCA | 0.2971 | 2.02 | 72.43 | 6.32 |

*Discussion:* Lowest-ID has the lowest CHCR among the listed traditional methods in every evaluated scenario. MOBIC and WCA show larger CHCR values in the 100-vehicle scenarios; performance is therefore scenario dependent.

---

### D. Zero-Shot Cross-Scenario Generalization
To evaluate generalizability, models were trained exclusively on scenario `100_10` ($10\text{ m/s}$) and evaluated **zero-shot** (without retraining) on higher speed (`100_25`, $25\text{ m/s}$) and higher density (`500_10`, $500\text{ vehicles}$).

#### Table IV: Zero-Shot Transferability Performance (Trained on 100_10, 5 Seeds)
| Model | In-Domain (`100_10`) Silhouette | Zero-Shot Speed (`100_25`) | Speed Retention % | Zero-Shot Density (`500_10`) | Density Retention % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VAST-GCN** | 0.2113 ± 0.0174 | 0.2204 ± 0.0161 | 104.3% | 0.2515 ± 0.0136 | 119.0% |
| **GCN** | 0.2066 ± 0.0093 | 0.2054 ± 0.0079 | 99.4% | 0.2541 ± 0.0080 | 123.0% |
| **MixHopGCN** | 0.1783 ± 0.0145 | 0.1886 ± 0.0127 | 105.8% | 0.1913 ± 0.0125 | 107.3% |
| **DANMF+Attn** | 0.2474 ± 0.0661 | 0.3194 ± 0.1882 | 129.1% | 0.3207 ± 0.2048 | 129.6% |

*Discussion:* On this evaluation, GCN retains approximately its in-domain silhouette at the higher-speed target, while the other methods show higher mean silhouette values on the target scenarios. The standard deviations, particularly for DANMF+Attn, should be considered when interpreting these transfers.

### E. Corrected 15-Step Temporal Evaluation
To remove the earlier five-step-window ambiguity, we performed a separate evaluation-only temporal pass over the
saved embeddings. Each scenario uses a consecutive 15-timestep window selected to maximize the number of vehicle IDs
common to all selected timesteps. The resulting CSV files and figures are stored under
`simulation/dataset/evaluation_only_corrected_15step/` and `results/<scenario>/plots_evaluation_only_15step/`.
The common active-node counts were 100 (`100_10`), 100 (`100_25`), 166 (`500_10`), and 995 (`1000_10`).
The 500 and 1000 labels therefore denote scenario demand, not a claim that all nominal vehicles are simultaneously
present in the selected 15-step intersection. This pass reused saved embeddings, used seed 42 as the checkpoint
identifier in the exported files, and did not rerun training; it is reported as a corrected temporal consistency
check rather than as a new five-seed estimate.

#### Table V: Corrected 15-Step Evaluation Windows
| Scenario | Selected window | Common active vehicles | Models evaluated | Exported rows |
| :--- | :---: | ---: | ---: | ---: |
| 100_10 | 5--19 | 100 | 5 | 5 |
| 100_25 | 3--17 | 100 | 5 | 5 |
| 500_10 | 378--392 | 166 | 5 | 5 |
| 1000_10 | 19--33 | 995 | 5 | 5 |

The complete model-level CHCR, CH lifetime, connectivity, delay-proxy, and throughput-proxy values are available
in simulation/dataset/evaluation_only_corrected_15step/temporal_15step_all_scenarios_labeled.csv; the explicit
Scenario column prevents mixing rows from different windows.

---

## V. Figure Artifacts & Visualizations

The generated publication figures are archived in the repository structure:
- **Modularity & Silhouette Scalability:** `results/scalability/scalability_silhouette.png` & `scalability_modularity.png`
- **Component Ablation Comparison:** `results/100_10/ablation/ablation_vast_gcn.png`, `ablation_danmf.png`, `ablation_mal_ach.png`
- **Zero-Shot Transferability:** `results/zeroshot/zero_shot_transfer.png`
- **Spatial Topology Cluster Maps:** `results/100_10/plots/spatial_cluster_and_ch_map.png`
- **Five-seed clustering figures:** `results/<scenario>/plots/convergence_curves_<scenario>.png` and `multiseed_clustering_<scenario>.png`
- **Corrected evaluation-only temporal figures:** `results/<scenario>/plots_evaluation_only_15step/temporal_15step_metrics_<scenario>.png`
- **Corrected evaluation-only temporal CSV:** `simulation/dataset/evaluation_only_corrected_15step/temporal_15step_all_scenarios.csv`

---

## VI. Conclusion & Future Work

In this paper, we evaluated a kinematically-guided deep NMF framework (**DANMF+Attn**) and a mobility-adaptive CH selection protocol (**MAL-ACH**) for VANETs. Through five-seed clustering evaluations across four nominal-demand scenarios, a 14-variant ablation study, traditional baselines, zero-shot transfer tests, and a separate 15-step evaluation-only temporal consistency check, we found:
1. DANMF+Attn provides the highest Silhouette score in the four evaluated scenarios, ranging from 0.6946 ± 0.0165 to 0.7908 ± 0.1498.
2. GCN and VAST-GCN generally yield higher modularity, making the separation-versus-topology trade-off explicit.
3. Zero-shot outcomes are scenario dependent: mean Silhouette is retained or increased for the tested speed and density targets, with uncertainty reported in Table IV.
4. The corrected temporal pass confirms that the evaluation can use a valid 15-step consecutive window, but its single saved-embedding output should not be interpreted as corrected five-seed temporal statistics.

**Scope and limitations:** The nominal 500- and 1000-vehicle scenario names do not imply that all vehicles are simultaneously active in every temporal window. Dynamic temporal results from the earlier pipeline are not claimed as corrected here. Delay and throughput are analytical proxies; packet-level SUMO/Veins or ns-3 validation remains future work. The corrected temporal pass is evaluation-only and does not replace a future per-seed rerun if five-seed temporal confidence intervals are required.

**Future Directions:** Future work will extend this framework to multi-hop cluster head hierarchies and integrate dynamic channel fading models under 5G-NR V2X specifications.

---

## References
1. Shandilya et al., "VAST-GCN: Vehicular Attention-based Spatio-Temporal Graph Convolutional Network for VANET Clustering," *IJNDC*, Oct. 2025.
2. Ye et al., "Deep Autoencoder-like Nonnegative Matrix Factorization for Community Detection," *IEEE CIKM*, 2018.
3. Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks," *ICLR*, 2017.
4. Abu-El-Haija et al., "MixHop: Higher-Order Graph Convolutional Architectures via Sparsified Neighborhood Mixing," *ICML*, 2019.
5. Basu et al., "MOBIC: A Mobility-Based Clustering Scheme for Ad Hoc Networks," *IEEE ICDCS*, 2001.
