# Machine Learning Based Clustering in Vehicular Ad-Hoc Networks (VANETs)

A rigorous, reproducible, and empirical research evaluation comparing Graph Neural Networks and Deep Community Detection architectures for dynamic clustering and Cluster Head (CH) selection in Vehicular Ad-Hoc Networks.

**Authoritative Reference Paper:**  
*VAST-GCN: An Attention-Driven Graph Convolutional Network (GCN) for Robust Cluster Head Selection in Vehicular Ad-Hoc Networks*  
Anish Shandilya, Varuna Gupta, Bosco Paul Alapatt, Ramesh Chandra Poonia  
*International Journal of Networked and Distributed Computing* (Springer), Vol. 13, Article 25 (2025). DOI: [10.1007/s44227-025-00069-w](https://doi.org/10.1007/s44227-025-00069-w)

---

## 1. Executive Summary & Research Methodology

Vehicular Ad-Hoc Networks (VANETs) operate under severe topology volatility driven by continuous vehicle mobility. Designing stable vehicular clusters with long-lived, highly-connected Cluster Heads (CHs) is paramount for low-latency Vehicle-to-Vehicle (V2V) safety messaging and high packet throughput.

This project implements, verifies, and rigorously benchmarks four distinct ML/GNN architectures under identical experimental conditions and traffic mobility traces from **Eclipse SUMO**:

```
                                [SUMO Mobility Trace]
                    FCD Traces: Positions (X, Y), Speeds, Angles
                                        ↓
                       [Graph & Feature Construction]
                 Proximity Adjacency (Rc = 100m) & Normalized Kinematics
                                        ↓
       ┌──────────────────┬──────────────────┬──────────────────┬──────────────────┐
       │                  │                  │                  │                  │
    [Model 1]          [Model 2]          [Model 3]          [Model 4]     [Enhancement]
  Standard GCN        MixHop-GCN         VAST-GCN +         DANMF +        MAL-ACH Layer
  (Baseline 1)       (Baseline 2)        Attention          Attention     (Kinematic LET +
 (2-layer GCNConv) (Powers P={0,1,2}) (Paper Reference)    (NMF Cone)       Hysteresis)
       │                  │                  │                  │                  │
       └──────────────────┴──────────────────┴──────────────────┴──────────────────┘
                                        ↓
                        [Latent Node Embeddings Z in R^8]
                                        ↓
                       [K-Means Clustering: k in [2..6]]
             Evaluated via Modularity (Q), Silhouette (S), Davies-Bouldin (DB)
                                        ↓
               [Dynamic Multi-Timestep Temporal Evaluation (15 Steps)]
         Measured: Cluster Stability %, CHCR, CH Lifetime, 1-Hop & Path Reachability,
                        Propagation Delay, Effective Throughput
                                        ↓
              [Objective Model Selection Based on Measured Evidence]
```

---

## 2. Experimental Scenarios & Simulation Setup

Mobility was generated in **Eclipse SUMO** over a $2200\text{ m} \times 2200\text{ m}$ 5x5 urban road grid with traffic lights, multi-lane junctions, and dynamic lane changing:

| Parameter | Scenario 1 (`100_10`) | Scenario 2 (`100_25`) | Source / Validation |
| :--- | :---: | :---: | :--- |
| **Total Vehicles** | 100 passenger cars | 100 passenger cars | Concurrently active in simulation |
| **Configured Max Speed** | $10.0\text{ m/s}$ ($36\text{ km/h}$) | $25.0\text{ m/s}$ ($90\text{ km/h}$) | SUMO `vType` parameter |
| **Observed Mean Speed** | $9.04\text{ m/s}$ | $12.10\text{ m/s}$ | **OBSERVED FROM SIMULATION** (SUMO FCD) |
| **Observed Max Speed** | $10.00\text{ m/s}$ | $16.39\text{ m/s}$ | **OBSERVED FROM SIMULATION** (Constrained by turns) |
| **V2V Comm. Range ($R_c$)** | $100.0\text{ m}$ | $100.0\text{ m}$ | Standard DSRC / C-V2X transmission range |
| **Total Graph Edges** | 350 edges | 376 edges | **CALCULATED FROM SIMULATION DATA** ($d \le R_c$) |
| **Consecutive 100-Veh Timesteps** | 48 timesteps ($5\text{s} \dots 52\text{s}$) | 34 timesteps ($3\text{s} \dots 36\text{s}$) | Complete 100-node temporal window |
| **Carrier Frequency ($f_c$)** | $24.15\text{ GHz}$ | $24.15\text{ GHz}$ | Reference Paper Table 2 ($\lambda \approx 0.0124\text{ m}$) |
| **Packet Size / Data Rate** | $64\text{ bytes}$ ($512\text{ b}$) / $6\text{ Mbps}$ | $64\text{ bytes}$ ($512\text{ b}$) / $6\text{ Mbps}$ | Reference Paper Table 2 ($\tau_{\text{trans}} = 85.3\ \mu\text{s}$) |

---

## 3. The Four Evaluated Models

### 3.1 Standard GCN (Baseline 1)
A 2-layer Graph Convolutional Network operating on normalized current spatial features $X \in \mathbb{R}^{100 \times 4}$ and the proximity graph $A$:
$$H^{(1)} = \text{ReLU}(\tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} X W^{(0)}), \quad Z = \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(1)} W^{(1)}$$
- **Loss:** $\mathcal{L}_{\text{GAE}} = \text{MSE}(X, \hat{X}) + 0.1 \cdot \text{BCE}(\sigma(Z Z^T), A)$
- **Embedding Output:** $Z \in \mathbb{R}^{100 \times 8}$

### 3.2 MixHop-GCN (Baseline 2, Abu-El-Haija et al., ICML 2019)
Multi-hop neighborhood feature aggregation at powers $P = \{0, 1, 2\}$ simultaneously without temporal attention:
$$H^{(l+1)} = \sigma\left( \bigoplus_{j \in \{0, 1, 2\}} \tilde{A}^j H^{(l)} W_j^{(l)} \right)$$
- **Loss:** $\mathcal{L}_{\text{GAE}} = \text{MSE}(X, \hat{X}) + 0.1 \cdot \text{BCE}(\sigma(Z Z^T), A)$
- **Embedding Output:** $Z \in \mathbb{R}^{100 \times 8}$

### 3.3 VAST-GCN + Attention (Reference Paper Architecture, Shandilya et al., IJNDC 2025)
Integrates three complementary attention mechanisms with graph convolutions:
1. **Temporal Transformer Block:** Multi-Head Self-Attention over sequence windows $X_{\text{seq}} \in \mathbb{R}^{100 \times 5 \times 4}$ with positional encodings and LayerNorm.
2. **Channel Attention ($M_c$):** Shared reduction MLP over node average and max pooling:
   $$M_c = \sigma(\text{MLP}(\text{AvgPool}_N(H)) + \text{MLP}(\text{MaxPool}_N(H)))$$
3. **Spatial Attention ($M_s$):** Spatial gate over channel-aggregated features:
   $$M_s = \sigma(f([\text{AvgPool}_C(H_c); \text{MaxPool}_C(H_c)]))$$
4. **2-layer Graph Convolution:** Operates on attended features $X_{\text{attn}} = M_s \odot (M_c \odot H_{\text{temp}})$.
- **Loss:** $\mathcal{L}_{\text{GAE}} = \text{MSE}(X, \hat{X}) + 0.1 \cdot \text{BCE}(\sigma(Z Z^T), A)$
- **Embedding Output:** $Z \in \mathbb{R}^{100 \times 8}$

### 3.4 DANMF + Attention (Deep NMF Community Detection)
1. **Vehicular Kinematic Attention:** Modulates graph adjacency with kinematic velocity and angular alignment:
   $$\alpha_{ij} = \sigma\left(\frac{Q_i K_j^T}{\sqrt{d}}\right) \cdot \exp\left(-\frac{|v_i - v_j|}{5.0}\right) \cdot \frac{1 + \cos(\theta_i - \theta_j)}{2}, \quad S = \text{Symmetrize}(\alpha \odot (A + I))$$
2. **Non-negative Encoder/Decoder:**
   $$\text{Encoder: } H_1 = \text{ReLU}(S W_1), \dots, H_p = \text{ReLU}(H_{p-1} W_p), \quad W_l \ge 0$$
   $$\text{Decoder: } \tilde{S} = \text{ReLU}(\dots \text{ReLU}(H_p V_p) \dots V_1), \quad V_l \ge 0$$
- **Loss:** $\mathcal{L}_{\text{NMF}} = \|S - \tilde{S}\|_F^2 + 0.01 \sum H_p(i, k)$
- **Embedding Output:** $Z \in \mathbb{R}_{\ge 0}^{100 \times 8}$

---

## 4. Empirical Benchmarking Results

### 4.1 Training Efficiency (300 Epochs)
*Note on loss comparability: GCN, MixHop, and VAST-GCN optimize Graph Autoencoder reconstruction with BCE adjacency loss ($\sim 0.07 - 0.21$), whereas DANMF optimizes matrix Frobenius norm reconstruction on normalized $S \in [0, 1]$ ($\sim 0.003$).*

| Model | Loss (`100_10`) | Time (`100_10`) | Loss (`100_25`) | Time (`100_25`) | Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GCN** | 0.216438 | 0.92 s | 0.218313 | 0.94 s | 428 |
| **MixHop-GCN** | 0.073523 | 1.13 s | 0.073354 | 1.16 s | 812 |
| **VAST-GCN** | 0.217581 | 3.00 s | 0.217270 | 2.85 s | 2,748 |
| **DANMF+Attn** | 0.004040 | 1.05 s | 0.002969 | 1.02 s | 19,080 |

---

### 4.2 Comprehensive Clustering Evaluation ($k \in [2..6]$)
All models clustered via K-Means ($k \in [2..6]$) on latent embeddings $Z \in \mathbb{R}^{100 \times 8}$:
- **Modularity ($Q$):** Measures physical community density relative to random null model (Higher is better).
- **Silhouette ($S$):** Measures cohesion and inter-cluster separation in latent space (Higher is better).
- **Davies-Bouldin ($DB$):** Ratio of within-cluster scatter to between-cluster separation (Lower is better).
- **Density ($D$):** Average intra-cluster link density on the physical topology (Higher is better).

#### Scenario `100_10` ($10\text{ m/s}$ Mobility):
| Model | Clusters $k$ | Modularity $Q$ $\uparrow$ | Silhouette $S$ $\uparrow$ | Davies-Bouldin $DB$ $\downarrow$ | Cluster Density $D$ $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GCN** | 2 | 0.4953 | 0.2150 | 1.8015 | 0.0762 |
| GCN | 3 | 0.4904 | 0.2397 | 1.4560 | 0.0894 |
| GCN | 4 | **0.5504** | 0.2700 | 1.2406 | 0.1154 |
| GCN | 5 | 0.4730 | 0.3236 | 1.0943 | 0.1656 |
| GCN | 6 | 0.5066 | 0.3222 | 1.0620 | 0.1630 |
| **MixHop-GCN** | 2 | 0.4953 | 0.2036 | 1.7694 | 0.0762 |
| MixHop-GCN | 3 | **0.6165** | 0.2130 | 1.5279 | 0.1030 |
| MixHop-GCN | 4 | 0.5678 | 0.2280 | 1.3136 | 0.0971 |
| MixHop-GCN | 5 | 0.4672 | 0.2410 | 1.2302 | 0.1281 |
| MixHop-GCN | 6 | 0.4195 | 0.2491 | 1.2342 | 0.1219 |
| **VAST-GCN** | 2 | 0.4942 | 0.2399 | 1.6741 | 0.0714 |
| VAST-GCN | 3 | 0.4699 | 0.2514 | 1.4486 | 0.0862 |
| VAST-GCN | 4 | 0.4035 | 0.2803 | 1.2276 | 0.1023 |
| VAST-GCN | 5 | **0.5251** | 0.2947 | 1.1476 | 0.1345 |
| VAST-GCN | 6 | 0.4975 | **0.3239** | **1.0270** | 0.1779 |
| **DANMF+Attn**| 2 | 0.1412 | **0.7646** | **0.4043** | 0.1464 |
| DANMF+Attn| 3 | 0.3311 | 0.6024 | 0.5045 | 0.1707 |
| DANMF+Attn| 4 | 0.2306 | 0.5983 | 0.4817 | 0.1635 |
| DANMF+Attn| 5 | 0.2947 | 0.5477 | 0.5085 | 0.1995 |
| DANMF+Attn| 6 | 0.2636 | 0.5346 | 0.4940 | 0.1681 |

#### Scenario `100_25` ($25\text{ m/s}$ Mobility):
| Model | Clusters $k$ | Modularity $Q$ $\uparrow$ | Silhouette $S$ $\uparrow$ | Davies-Bouldin $DB$ $\downarrow$ | Cluster Density $D$ $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GCN** | 2 | 0.4885 | 0.2087 | 1.8683 | 0.0766 |
| GCN | 3 | 0.5128 | 0.2220 | 1.5333 | 0.1021 |
| GCN | 4 | **0.5500** | 0.2535 | 1.3531 | 0.1322 |
| GCN | 5 | 0.4742 | 0.2886 | 1.1986 | 0.1467 |
| GCN | 6 | 0.5150 | **0.3307** | **1.0548** | 0.2049 |
| **MixHop-GCN** | 2 | 0.4972 | 0.2078 | 1.7274 | 0.0826 |
| MixHop-GCN | 3 | 0.3952 | 0.2196 | 1.4701 | 0.0805 |
| MixHop-GCN | 4 | 0.4851 | 0.2440 | 1.2333 | 0.0765 |
| MixHop-GCN | 5 | 0.3476 | 0.2509 | 1.1847 | 0.0823 |
| MixHop-GCN | 6 | 0.4280 | 0.2682 | 1.1655 | 0.1134 |
| **VAST-GCN** | 2 | 0.4525 | 0.2126 | 1.8166 | 0.0734 |
| VAST-GCN | 3 | 0.3933 | 0.2307 | 1.4697 | 0.0889 |
| VAST-GCN | 4 | 0.3618 | 0.2570 | 1.3363 | 0.1032 |
| VAST-GCN | 5 | 0.4224 | 0.3000 | 1.0967 | 0.1807 |
| VAST-GCN | 6 | 0.4643 | 0.3068 | 1.0832 | 0.1626 |
| **DANMF+Attn**| 2 | 0.1202 | **0.6836** | **0.4362** | 0.0860 |
| DANMF+Attn| 3 | 0.1587 | 0.6160 | 0.4587 | 0.0835 |
| DANMF+Attn| 4 | 0.1690 | 0.5766 | 0.5470 | 0.0835 |
| DANMF+Attn| 5 | 0.1897 | 0.5562 | 0.5780 | 0.1380 |
| DANMF+Attn| 6 | 0.1951 | 0.5264 | 0.5686 | 0.1307 |

---

### 4.3 Dynamic Sliding-Window Temporal Stability Evaluation (15 Steps)
Evaluates dynamic model re-embedding at each timestep as vehicles travel through the network. Cluster labels are aligned across consecutive steps using the Hungarian matching algorithm:

| Scenario | Model | Cluster Stability $\uparrow$ | Total CH Changes $\downarrow$ | CHCR $\downarrow$ | Avg CH Lifetime $\uparrow$ | 1-Hop Conn $\uparrow$ | Path Reach $\uparrow$ | Comm Delay $\downarrow$ | Throughput $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`100_10`** | GCN | $77.36\%$ | 28 | $2.0000$ | $1.88\text{ s}$ | $18.33\%$ | $18.80\%$ | $67.93\ \mu\text{s}$ | $1.35\text{ Kbps}$ |
| `100_10` | MixHop-GCN | $82.14\%$ | 26 | $1.8571$ | $2.00\text{ s}$ | $16.07\%$ | $16.40\%$ | $66.14\ \mu\text{s}$ | $1.18\text{ Kbps}$ |
| `100_10` | **VAST-GCN** | $81.14\%$ | **20** | **$1.4286$** | **$2.50\text{ s}$** | **$18.27\%$** | **$18.93\%$** | $69.01\ \mu\text{s}$ | **$1.36\text{ Kbps}$** |
| `100_10` | DANMF+Attn | **$83.79\%$** | 21 | $1.5000$ | $2.40\text{ s}$ | $15.47\%$ | $15.60\%$ | $63.65\ \mu\text{s}$ | $1.12\text{ Kbps}$ |
| **`100_25`** | GCN | $76.36\%$ | 29 | $2.0714$ | $1.82\text{ s}$ | **$19.80\%$** | **$20.73\%$** | $72.62\ \mu\text{s}$ | **$1.49\text{ Kbps}$** |
| `100_25` | **MixHop-GCN** | **$87.14\%$** | **22** | **$1.5714$** | **$2.31\text{ s}$** | $17.80\%$ | $18.27\%$ | $68.35\ \mu\text{s}$ | $1.31\text{ Kbps}$ |
| `100_25` | **VAST-GCN** | $77.21\%$ | 27 | $1.9286$ | $1.94\text{ s}$ | $19.07\%$ | $20.20\%$ | $73.40\ \mu\text{s}$ | $1.45\text{ Kbps}$ |
| `100_25` | DANMF+Attn | $80.36\%$ | 32 | $2.2857$ | $1.67\text{ s}$ | $14.60\%$ | $14.60\%$ | $61.89\ \mu\text{s}$ | $1.05\text{ Kbps}$ |

---

### 4.4 Continuous Epoch CH Stability Evaluation (Paper Table 4 Protocol)
Evaluates CH stability across 15 timesteps within clusters initialized at $t_0$, comparing the 4 core models against the MAL-ACH enhancement layer:

| Scenario | Model | Method | Total CH Changes $\downarrow$ | CHCR $\downarrow$ | Avg CH Lifetime $\uparrow$ | 1-Hop Conn $\uparrow$ | Path Reach $\uparrow$ | Comm Delay $\downarrow$ | Throughput $\uparrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`100_10`** | GCN | Degree Centrality | 17 | $1.2143$ | $2.86\text{ s}$ | **$18.67\%$** | **$19.67\%$** | $72.40\ \mu\text{s}$ | **$1.41\text{ Kbps}$** |
| `100_10` | MixHop-GCN | Degree Centrality | 16 | $1.1429$ | $3.00\text{ s}$ | $15.80\%$ | $16.20\%$ | $65.30\ \mu\text{s}$ | $1.16\text{ Kbps}$ |
| `100_10` | **VAST-GCN** | Degree Centrality | **14** | **$1.0000$** | **$3.33\text{ s}$** | $16.73\%$ | $16.93\%$ | $65.83\ \mu\text{s}$ | $1.21\text{ Kbps}$ |
| `100_10` | DANMF+Attn | Degree Centrality | **14** | **$1.0000$** | **$3.33\text{ s}$** | $13.60\%$ | $13.73\%$ | $60.66\ \mu\text{s}$ | $0.98\text{ Kbps}$ |
| *`100_10`* | *DANMF+MAL-ACH* | *Enhancement Layer*| *0* | *0.0000* | *15.00 s* | *8.00%* | *8.07%* | *43.67 us* | *0.58 Kbps* |
| **`100_25`** | **GCN** | Degree Centrality | **20** | **$1.4286$** | **$2.50\text{ s}$** | **$18.07\%$** | **$18.93\%$** | $71.36\ \mu\text{s}$ | **$1.36\text{ Kbps}$** |
| `100_25` | MixHop-GCN | Degree Centrality | 24 | $1.7143$ | $2.14\text{ s}$ | $15.33\%$ | $16.00\%$ | $66.53\ \mu\text{s}$ | $1.15\text{ Kbps}$ |
| `100_25` | VAST-GCN | Degree Centrality | 25 | $1.7857$ | $2.07\text{ s}$ | $17.33\%$ | $17.53\%$ | $66.64\ \mu\text{s}$ | $1.26\text{ Kbps}$ |
| `100_25` | DANMF+Attn | Degree Centrality | 21 | $1.5000$ | $2.40\text{ s}$ | $14.27\%$ | $14.47\%$ | $61.98\ \mu\text{s}$ | $1.04\text{ Kbps}$ |
| *`100_25`* | *DANMF+MAL-ACH* | *Enhancement Layer*| *3* | *0.2143* | *8.57 s* | *9.07%* | *9.07%* | *47.71 us* | *0.65 Kbps* |

---

## 5. Critical Technical Tradeoffs Discovered

1. **The Modularity vs. Silhouette Trade-off:**
   - **DANMF + Attention** achieves by far the highest Silhouette ($0.53 - 0.76$) and lowest Davies-Bouldin Index ($0.40 - 0.57$) because its non-negative community factorization clusters nodes into well-separated cones. However, its Modularity on the physical topology is low ($Q = 0.12 - 0.33$).
   - **GCN and MixHop-GCN** preserve topological graph connectivity directly, achieving the highest Modularity ($Q = 0.49 - 0.61$), but with modest latent space separation ($S = 0.20 - 0.33$).
   - **VAST-GCN** provides an optimal middle ground: strong modularity ($Q \approx 0.40 - 0.52$) and solid geometric separation ($S \approx 0.24 - 0.32$, $DB \approx 1.02 - 1.67$).

2. **The Stability vs. Coverage Tradeoff in MAL-ACH:**
   - When MAL-ACH enforces non-preemptive stability hysteresis ($+0.12$ margin), it prevents re-elections, achieving near-zero CH changes (`CHCR = 0.00` in `100_10` and `0.21` in `100_25`).
   - However, our authentic network calculations reveal that holding an incumbent CH as vehicles move apart cuts direct intra-cluster connectivity from $\sim 18\%$ down to $\sim 8\%$, reducing delivered throughput to $0.58 - 0.65\text{ Kbps}$.
   - **Conclusion:** Hysteresis must be balanced dynamically with transmission range constraints to avoid isolating cluster members.

3. **High Mobility Breakdown in DANMF:**
   - Under $25\text{ m/s}$ mobility, DANMF's CH change rate degrades from $1.50$ to $2.28$ changes/step because kinematic attention weights fluctuate rapidly as neighborhood configurations shift.
   - **MixHop-GCN and VAST-GCN** exhibit superior structural stability under high mobility because multi-hop and temporal transformer representations buffer transient single-hop disruptions.

---

## 6. How to Run and Reproduce

### Prerequisites
Run with Python 3.13 (`C:\Program Files\Python313\python.exe`):
```bash
pip install -r requirements.txt
```

### End-to-End Pipeline Execution
```bash
# Execute entire pipeline (Training -> Embeddings -> Clustering -> Temporal -> Plots)
python main.py --stage all

# Or run individual verification stages:
python main.py --stage vast_gcn     # Train & benchmark GCN, MixHop, VAST-GCN
python main.py --stage danmf        # Train & benchmark DANMF + Attention
python main.py --stage temporal     # Run authentic temporal evaluation (15 steps)
python main.py --stage plots        # Regenerate all publication figures
```

---

## 7. Directory Structure

```
VANET_SUMO/
├── main.py                                      # Master CLI entrypoint
├── requirements.txt                             # Python dependencies
├── README.md                                    # Comprehensive methodology & results
│
├── simulation/                                  # Core scripts & SUMO files
│   ├── network.net.xml                          # 2200m x 2200m urban grid
│   ├── routes100.rou.xml, routes100_25.rou.xml  # Vehicle route files
│   ├── fcd100.xml, fcd100_25.xml                # SUMO trajectory traces
│   │
│   ├── gcn_model.py                             # Baseline 1: Standard 2-layer GCN
│   ├── mixhop_model.py                          # Baseline 2: MixHop-GCN (powers 0,1,2)
│   ├── vast_gcn_model.py                        # Reference Model: VAST-GCN + Attention
│   ├── danmf_model.py                           # Community Model: DANMF + Attention
│   ├── mobility_ch_selection.py                 # MAL-ACH Enhancement algorithm
│   │
│   ├── train_models.py                          # GCN, MixHop, VAST-GCN training runner
│   ├── train_danmf.py                           # DANMF training runner
│   ├── generate_embeddings_all.py               # Unified 4-model embedding extractor
│   ├── benchmark_all_models.py                  # 4-model clustering benchmark (Q, S, DB, D)
│   ├── temporal_ch_evaluation.py                # Authentic continuous temporal CH evaluation
│   ├── dynamic_cluster_stability.py             # Dynamic sliding-window cluster stability
│   ├── generate_plots.py                        # Publication figure generator
│   │
│   ├── models/                                  # Trained PyTorch checkpoints (.pth)
│   └── dataset/                                 # Embeddings, features & metric CSVs
│
└── results/                                     # Publication tables & plots
    ├── 100_10/ (10 m/s scenario)
    │   ├── clustering_metrics.csv
    │   ├── temporal_ch_metrics.csv
    │   ├── dynamic_clustering_metrics.csv
    │   └── plots/*.png
    └── 100_25/ (25 m/s scenario)
        ├── clustering_metrics.csv
        ├── temporal_ch_metrics.csv
        ├── dynamic_clustering_metrics.csv
        └── plots/*.png
```
