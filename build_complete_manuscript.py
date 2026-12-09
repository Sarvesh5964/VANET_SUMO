from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.pdfgen import canvas
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
OUTDIR=ROOT/'FINAL_PROJECT_MANUSCRIPT'; OUTDIR.mkdir(exist_ok=True)
PDF=OUTDIR/'VANET_Complete_Project_Draft.pdf'; DOCX=OUTDIR/'VANET_Complete_Project_Draft.docx'
RES=ROOT/'results'; SIM=ROOT/'simulation'

# ---------- shared manuscript content ----------
authors=['Loya Sarvesh (B23AI080)','Vemula Mamatha (B23AI102)','Renukuntla Vasantharani (B23AI113)','Ponna Prasanna Laxmi (B23AI109)']
title='Kinematic-Guided Deep Non-Negative Matrix Factorization and Mobility-Adaptive Cluster Head Selection in Vehicular Ad-Hoc Networks'

abstract=('Vehicular Ad-Hoc Networks (VANETs) allow vehicles to exchange safety and traffic information without relying on fixed infrastructure. '
'Their main difficulty is that the communication graph changes continuously: vehicles enter and leave radio range, speeds differ across lanes, and a cluster head that is useful at one instant can become a weak relay a few seconds later. '
'This manuscript presents a complete implementation and evaluation of a two-stage clustering system. In the first stage, Kinematic-Guided Deep Autoencoder-like Non-Negative Matrix Factorization with attention (DANMF+Attn) learns an eight-dimensional non-negative embedding from SUMO vehicle traces. '
'The affinity is formed from the binary communication graph and is modulated by learned feature attention, a relative-speed penalty, and directional alignment. The embedding is clustered with K-Means. In the second stage, the Mobility-Adaptive Link-Stability Adaptive Cluster Head protocol (MAL-ACH) evaluates the members of each cluster using link-expiration time, connectivity, community contribution, centrality, and incumbent lifetime, followed by an adaptive hysteresis and reachability check. '
'The project compares DANMF+Attn with GCN, MixHopGCN, and the reference VAST-GCN architecture across four SUMO scenarios: 100_10, 100_25, 500_10, and 1000_10. Five random seeds are used for the multi-seed clustering and ablation artifacts. '
'The verified evidence shows that DANMF+Attn produces the strongest silhouette separation in all four benchmark scenarios, while GCN or VAST-GCN often provides higher physical-graph modularity. In the 100_10 MAL-ACH ablation, full MAL-ACH lowers the CH change rate to 0.0536 and raises average CH lifetime to 8.57 s, compared with 0.1429 and 5.00 s for degree-only selection. '
'The manuscript explains the data pipeline, model implementations, training objective, testing protocol, results, discrepancies between draft notation and code, and the limits of analytical communication proxies. It is presented as a complete technical project draft and not as a claim of packet-level wireless validation.')

keywords='VANET; V2V communication; graph neural network; DANMF; non-negative matrix factorization; kinematic attention; cluster head selection; link expiration time; SUMO'

def para_text(section,sub):
    return {
    '1.1 Introduction to VANETs':'VANETs are a specialized form of mobile ad-hoc networking in which vehicles act as communicating nodes. Unlike a conventional static sensor network, the topology changes because vehicles move along roads and the available neighbours are determined by radio range and traffic flow.',
    '1.2 Importance of Vehicle-to-Vehicle Communication':'Vehicle-to-vehicle communication supports collision warnings, cooperative awareness, emergency-message forwarding, and traffic coordination. The usefulness of these applications depends on timely delivery and on the ability to avoid unnecessary broadcast duplication.',
    '1.3 VANET Architecture and Characteristics':'A typical VANET contains on-board units in vehicles, optional roadside units, and an application layer. The network is distributed, infrastructure-light, delay-sensitive, and exposed to frequent link changes. These properties motivate local clustering rather than a single global routing structure.',
    '1.4 Role of Clustering in VANETs':'Clustering divides a large set of vehicles into manageable groups. A cluster head aggregates local information and coordinates forwarding. This can reduce control overhead, but only if the groups and their heads remain useful while the traffic evolves.',
    '1.5 Importance of Cluster Head Selection':'A good head should have stable links, reasonable reachability to members, and enough centrality to communicate with nearby vehicles. Selecting only the highest-degree node can produce frequent changes when the degree is caused by a temporary geometric arrangement.',
    '1.6 Challenges in Dynamic Vehicular Networks':'The main challenges are high relative speed, non-uniform traffic density, changing direction, incomplete overlap between consecutive time steps, and the cost of repeatedly rebuilding clusters. A method should therefore combine topology with kinematics.',
    '1.7 Research Motivation':'The project was motivated by the gap between graph-only clustering and mobility-aware operation. The reference VAST-GCN paper demonstrates the value of spatial, temporal, and channel attention, while the present project explores a different route based on kinematic affinity and non-negative community factorization.',
    '1.8 Problem Statement':'Given vehicle positions, speeds, headings, and a communication-range graph, produce communities that are separated in a learned representation and select cluster heads that remain useful as vehicles move. The evaluation must compare both representation quality and temporal CH behaviour.',
    '1.9 Research Objectives':'The objectives are to construct reproducible SUMO graph data, implement and compare four learned models, add kinematic attention to DANMF, implement MAL-ACH with reachability safeguards, and evaluate the complete pipeline across density, speed, seeds, ablations, and zero-shot targets.',
    '1.10 Project Contributions':'The contributions are an implementation-aligned DANMF+Attn module, an implementation-aligned MAL-ACH selector, a multi-seed benchmark with saved embeddings and plots, a corrected 15-step evaluation-only temporal pass, and an explicit evidence audit that separates completed experiments from future work.',
    '1.11 Organization of the Manuscript':'Chapters 2 and 3 review the background and describe the proposed pipeline. Chapters 4 and 5 document implementation and model training. Chapters 6 and 7 define evaluation and discuss results. Chapter 8 records limitations and future scope, followed by the conclusion and references.',
    '2.1 Introduction':'The literature combines traditional ad-hoc clustering, graph neural networks, and attention mechanisms. Each family solves a different part of the problem, so the comparison in this project is intentionally multi-dimensional.',
    '2.2 Traditional VANET Clustering Techniques':'Lowest-ID/LBC is simple and inexpensive, but it ignores mobility quality. Weight-based methods combine degree, mobility, and connectivity but depend on hand-tuned signals. They remain useful baselines because they show what can be achieved without learned embeddings.',
    '2.3 Mobility-Based Clustering':'MOBIC-style methods favour vehicles with similar motion. This is closer to the physical stability objective than a static ID rule, but it does not directly learn communities from the full graph.',
    '2.4 Graph Neural Networks':'GNNs represent vehicles as nodes and radio links as edges. Message passing lets a node combine information from its neighbours. In this project, GNN models use unsupervised feature reconstruction and adjacency reconstruction rather than a labelled traffic classification target.',
    '2.5 Standard GCN':'The standard GCN baseline uses two GCNConv layers, a hidden width of 16, an eight-dimensional embedding, and a feature decoder. It is a strong topology-aware baseline but has no explicit temporal attention or kinematic affinity factor.',
    '2.6 MixHop-GCN':'MixHop-GCN mixes 0-hop, 1-hop, and 2-hop information in its first layer. It tests whether broader graph context improves community representation without adding the full VAST attention stack.',
    '2.7 VAST-GCN':'The reference VAST-GCN implementation contains a temporal transformer block, channel attention, spatial attention, two graph convolution layers, and a decoder. It is included as the closest reference architecture and is kept distinct from DANMF+Attn.',
    '2.8 Deep Non-Negative Matrix Factorization':'DANMF learns a non-negative factorization through projected non-negative encoder and decoder layers. Non-negative embeddings are useful for community interpretation because membership contributions are additive rather than signed.',
    '2.9 Attention-Based Learning':'Attention provides a way to weight interactions rather than treating every feature or neighbour equally. The present model uses learned feature attention together with explicit speed and direction terms.',
    '2.10 Existing Cluster Head Selection Methods':'The project includes Lowest-ID, MOBIC, WCA, degree-only selection, and the MAL-ACH enhancement. These methods are not interchangeable: some target low CH turnover, while others target reachability or centrality.',
    '2.11 Limitations of Existing Approaches':'Graph-only models can confuse spatial proximity with mobility compatibility. Heuristic selectors can be stable but may not use the learned community structure. Single-seed studies can also overstate improvements.',
    '2.12 Research Gap':'The gap addressed here is an implementation-level combination of kinematic community discovery and mobility-aware CH selection with multi-seed evaluation. The goal is not to replace every graph model, but to make the trade-off visible and reproducible.',
    '3.1 Overview of the Proposed System':'The pipeline starts with SUMO FCD data, constructs a stable training window, normalizes features, builds a binary adjacency matrix, computes the kinematic affinity, learns embeddings, applies K-Means, and selects CHs with MAL-ACH. The same saved artefacts are reused by the benchmark and corrected temporal checks.',
    '3.2 Proposed System Architecture':'The architecture has six operational blocks: SUMO mobility, graph features, embedding models, clustering metrics, CH selection, and temporal metrics. The DANMF path and the VAST-GCN reference path share data preparation but not the internal representation.',
    '3.3 Complete System Workflow':'The master runner exposes stages for baseline training, VAST-GCN and MixHop training, DANMF training, temporal evaluation, plotting, multi-seed runs, ablations, traditional baselines, and zero-shot evaluation. This separation allows individual evidence sets to be rerun without changing the manuscript claims.',
    '3.4 SUMO-Based Vehicular Mobility Simulation':'The project uses a 2.2 km urban network with route and FCD files for 100, 500, and 1000 nominal-demand settings. The two 100-vehicle files represent 10 m/s and 25 m/s conditions. The final 1000-vehicle evaluation is interpreted as a demand scenario, not as a promise that 1000 vehicles are simultaneously common in each window.',
    '3.5 Vehicle Data Collection':'FCD snapshots provide vehicle IDs, time, x/y position, speed, and angle. The temporal loader selects a short window and a stable vehicle set so that feature rows and adjacency rows have consistent identities.',
    '3.6 Data Preprocessing':'The loader sorts timesteps, computes a common vehicle set, normalizes features using saved statistics, and prepares current and sequence tensors. The training sequence has five steps; the corrected temporal pass searches a separate consecutive 15-step window.',
    '3.7 Feature Extraction':'The raw feature vector is [x, y, speed, angle]. The DANMF temporal path accepts six input channels in the current implementation and pads or slices when necessary; the saved raw features used for kinematic factors remain x, y, speed, and angle.',
    '3.8 Distance Matrix Calculation':'Pairwise Euclidean distances are computed from x and y. A communication edge is present when distance is no greater than R_c=100 m. Diagonal entries are removed for the binary adjacency used by the graph models.',
    '3.9 Adjacency Matrix Generation':'Adjacency is stored as a dense binary matrix for the NMF path and converted to edge_index for PyTorch Geometric. The DANMF attention path adds self-loops internally for diagonal reconstruction stability and then symmetrizes and normalizes the affinity.',
    '3.10 Graph Construction':'The GCN, MixHop, and VAST paths consume edge_index. The NMF path consumes the matrix directly. This difference is important because graph convolution and matrix factorization do not receive exactly the same intermediate object even though they share the same physical graph.',
    '3.11 Kinematic-Guided DANMF+Attention Architecture':'The attention module projects node features to query and key vectors, applies a sigmoid scaled dot product, multiplies by exp(-|delta v|/5), multiplies by 0.5(1+cos(delta theta)), masks with adjacency plus identity, symmetrizes, and normalizes. The encoder uses widths [N,64,32,8] and projected non-negative weights.',
    '3.12 Mobility-Adaptive MAL-ACH Architecture':'For every cluster, the selector computes connectivity, centrality, LET, DANMF community contribution, and incumbent lifetime. In the verified implementation, the weights are 0.35 LET, 0.25 connectivity, 0.20 community, 0.10 centrality, and 0.10 lifetime.',
    '3.13 Clustering Mechanism':'K-Means is applied to model embeddings. The benchmark scans k values from 2 to 6 in the comparison artefacts; the multi-seed summary reports the best observed configuration per model and scenario.',
    '3.14 Cluster Head Selection':'The candidate with maximum composite score is selected unless a previous head is still suitable and the score improvement is below the adaptive hysteresis margin. Unsuitable means less than 80 percent intra-cluster reachability or maximum member distance above the 100 m range.',
    '3.15 Complete Proposed Algorithm':'Algorithm 1: load FCD; select stable training identities; build features and adjacency; train or load an embedding model; cluster embeddings; compute MAL-ACH scores; retain a suitable incumbent when the margin is small; force re-election when reachability fails; export CH and metric files.',
    '3.16 Mathematical Formulation':'LET follows the relative-motion quadratic solution implemented in mobility_ch_selection.py. The DANMF objective is reconstruction MSE plus 0.01 times the mean community embedding, with non-negative projection after each optimizer step. The GNN objective combines feature reconstruction MSE with 0.1 times binary cross entropy on adjacency reconstruction.',
    '4.1 Hardware Requirements':'The repository does not freeze a hardware benchmark. The verified training scripts use PyTorch on CPU-compatible code; therefore the manuscript reports no fabricated GPU time or memory claim. Any deployment study would need an explicit hardware measurement.',
    '4.2 Software Requirements':'The project uses Python, pandas, NumPy, PyTorch, PyTorch Geometric, scikit-learn, NetworkX, matplotlib, seaborn, and SUMO-generated files. The repository includes a requirements file and saved checkpoints.',
    '4.3 Development Environment':'The evidence manifest records Python 3.13 and PyTorch 2.10.0+cpu for the corrected evaluation-only pass. The code is organized under simulation/ with models, dataset artefacts, and scripts.',
    '4.4 Programming Languages and Libraries':'Python is used for simulation-data preparation, model definitions, training, evaluation, plotting, and document generation. PyTorch provides differentiable models; PyTorch Geometric provides graph convolutions; scikit-learn provides K-Means and clustering metrics.',
    '4.5 SUMO Configuration':'SUMO configuration files identify the network, route, FCD, and end-time inputs. The route files distinguish nominal vehicle demand and the higher-speed 100_25 case.',
    '4.6 Dataset Generation':'The repository contains raw scenario CSV files, route XML, FCD XML, adjacency CSVs, feature CSVs, and embeddings. These are the actual data artefacts used by the scripts, not synthetic values generated for the manuscript.',
    '4.7 Data Preprocessing Implementation':'dataset_temporal.py selects common IDs and creates x_seq, x_current, raw_features, adjacency, and edge_index. create_features.py and create_adjacency.py reuse this loader to keep baseline and advanced-model artefacts aligned.',
    '4.8 Graph Generation Implementation':'create_graph.py and create_pyg_graph.py convert the prepared arrays into graph structures. The adjacency files are inspected as dense matrices and the PyG path exposes nonzero entries as directed edge pairs.',
    '4.9 Model Implementation':'gcn_model.py contains the two-layer GCN. mixhop_model.py contains powers [0,1,2] in the first MixHop block. vast_gcn_model.py contains transformer, channel, spatial, GCN, and decoder modules. danmf_model.py contains the kinematic affinity and non-negative autoencoder.',
    '4.10 Training Implementation':'train_models.py trains GCN, MixHopGCN, and VAST-GCN for 300 epochs at learning rate 0.01 using feature and adjacency reconstruction. train_danmf.py trains DANMF for 300 epochs at the same learning rate with reconstruction plus sparsity and non-negative clamping.',
    '4.11 Clustering Implementation':'generate_embeddings_all.py and benchmark_all_models.py export embeddings and evaluate K-Means partitions. compare_clustering.py records metric trends over candidate cluster counts.',
    '4.12 Cluster Head Selection Implementation':'mobility_ch_selection.py computes LET from positions, speeds, and angles, then applies the verified composite score and reachability safeguards. select_cluster_heads.py and temporal evaluation scripts consume its outputs.',
    '4.13 Main Execution Pipeline':'main.py dispatches individual stages and scenario loops. It can run all stages, or only baseline, VAST-GCN, DANMF, enhancement, temporal, plots, multiseed, ablation, traditional, or zero-shot stages.',
    '4.14 Output Generation':'The pipeline exports model checkpoints, embeddings, clustering CSVs, temporal CSVs, training-efficiency CSVs, ablation plots, scalability plots, and zero-shot plots. The frozen-results manifest identifies which outputs are evidence for this manuscript.',
    '5.1 Introduction':'This chapter explains the models as implemented and distinguishes reference VAST-GCN from the proposed DANMF+Attn. All four models output eight-dimensional representations for comparison.',
    '5.2 GCN Baseline Architecture':'GCN has two GCNConv layers with hidden width 16 and output width 8, followed by a linear feature decoder. It consumes the current feature snapshot and edge_index.',
    '5.3 MixHop-GCN Architecture':'MixHop uses simultaneous 0-hop, 1-hop, and 2-hop aggregation, a linear combination to width 16, a second MixHop block with powers [0,1], and an eight-dimensional output decoded to input features.',
    '5.4 VAST-GCN Architecture':'VAST-GCN first processes a five-step sequence through a transformer block, then applies channel attention and spatial attention before two GCNConv layers. It is the attention-driven reference model from the supplied paper, not the proposed DANMF path.',
    '5.5 DANMF+Attention Architecture':'DANMF uses an attention matrix S as the input to encoder layers with widths [N,64,32,8]. Decoder layers reverse those dimensions. ReLU projections and explicit weight clamping keep the factorization non-negative.',
    '5.6 Training Dataset':'The common five-step training window is scenario-specific. The embeddings and checkpoints are saved per scenario, and the multi-seed scripts repeat the random seed and evaluation procedure.',
    '5.7 Input Features':'The graph models use normalized current features and, for VAST, a five-step sequence. DANMF uses temporal sequence input and raw features for speed and angle factors.',
    '5.8 Graph Representation':'The communication graph uses an edge if distance <=100 m. Matrix and edge-index representations are derived from the same prepared adjacency, although the model-specific operations differ.',
    '5.9 Model Hyperparameters':'Verified defaults are 300 epochs, learning rate 0.01, GCN hidden 16, MixHop hidden per power 8, VAST d_model 16 and hidden 16, and DANMF hidden [64,32] with embedding 8.',
    '5.10 Training Procedure':'Each model is trained unsupervised. The optimizer is Adam. The GNN loss reconstructs features and the adjacency; DANMF reconstructs the kinematic affinity and adds a sparsity term.',
    '5.11 Loss Function':'For GNNs, L = MSE(reconstructed features, current features) + 0.1 BCE(sigmoid(ZZ^T), A). For DANMF, L = MSE(S_recon,S) + 0.01 mean(H).',
    '5.12 Optimization Process':'The optimizer updates weights for each epoch. DANMF additionally clamps encoder and decoder weights at zero after each step, implementing the non-negative projection described in the code.',
    '5.13 Model Saving and Loading':'The training scripts save one checkpoint per model and scenario under simulation/models. The repository contains checkpoints for all four learned models and all four scenarios.',
    '5.14 Embedding Generation':'After training, each model is evaluated in inference mode and embeddings are written to CSV. The clustering and temporal scripts load these files rather than silently retraining.',
    '5.15 Model Comparison':'The comparison is intentionally multi-metric. DANMF+Attn is strongest for silhouette and Davies-Bouldin in the multi-seed summary, while GCN and VAST-GCN often lead modularity.',
    '6.1 Testing Objectives':'Testing checks whether the pipeline creates valid graphs, trains without shape errors, exports embeddings, forms clusters, selects heads, and produces consistent metrics across seeds and scenarios.',
    '6.2 Experimental Environment':'The frozen results were generated from the repository scripts and saved artefacts. The corrected temporal pass reused saved embeddings and was an evaluation-only pass, not a new training run.',
    '6.3 Experimental Scenarios':'The four scenario names are 100_10, 100_25, 500_10, and 1000_10. The first number is nominal demand and the second is nominal speed. This interpretation is verified by route and dataset filenames.',
    '6.4 Dataset Validation':'Feature and adjacency dimensions are aligned per scenario. The corrected temporal windows have common active counts of 100, 100, 166, and 995 respectively, as recorded in the results manifest.',
    '6.5 Model Testing Procedure':'A saved or newly trained model produces an embedding. K-Means is fitted with a fixed random state for the seed. Metrics are computed from embeddings and the physical adjacency, then written to CSV.',
    '6.6 Multi-Seed Evaluation':'Seeds 42, 123, 456, 789, and 1024 are used to estimate mean and standard deviation rather than relying on one initialization.',
    '6.7 Ablation Testing':'The ablation suite disables temporal, channel, spatial, speed, angular, learned-attention, LET, hysteresis, or other components. The outputs quantify sensitivity, not a universal ranking for all metrics.',
    '6.8 Clustering Evaluation Metrics':'Silhouette and Davies-Bouldin measure latent separation. Modularity measures how well labels align with edges in the physical graph. Cluster density measures the fraction of possible intra-cluster links that exist.',
    '6.9 Silhouette Score':'Silhouette compares within-cluster cohesion with the nearest other-cluster distance. Higher values indicate better separation; values near zero indicate overlap.',
    '6.10 Modularity':'Modularity compares observed within-community edges with a degree-preserving null expectation. Higher values indicate stronger graph-community structure, but it is not the same as latent feature separation.',
    '6.11 Davies-Bouldin Index':'Davies-Bouldin averages the similarity between each cluster and its most similar other cluster. Lower values are better.',
    '6.12 Cluster Head Change Rate':'CHCR is the number of re-elections normalized by the number of clusters and transition opportunities. Lower is generally better when connectivity is not sacrificed.',
    '6.13 Average Cluster Head Lifetime':'Lifetime counts consecutive steps for which a head remains selected. Higher values indicate fewer switches.',
    '6.14 Cluster Connectivity':'Connectivity is measured from adjacency and reachability. The MAL-ACH safety rule retains an incumbent only when reachability is at least 80 percent and maximum distance is within R_c.',
    '6.15 Communication Performance Metrics':'The scripts compute delay and throughput proxies from a 512-bit transmission time, propagation distance, and a CHCR adjustment. These are analytical proxies, not packet-level wireless results.',
    '6.16 Testing Results and Validation':'The repository contains checkpoints, embeddings, tables, and plots for the four learned models. The audit report records the exact files inspected and the evidence gaps.',
    '7.1 Introduction':'This chapter reports the results supported by the frozen artefacts. The goal is to show where the proposed model helps and where the baselines remain competitive.',
    '7.2 Training Performance':'Training-efficiency CSVs exist for the GCN, MixHopGCN, and VAST-GCN scripts. DANMF training outputs are recorded through its script and checkpoints. Because training-time values depend on execution environment, this manuscript does not generalize them as hardware benchmarks.',
    '7.3 Clustering Performance':'DANMF+Attn has higher silhouette and lower Davies-Bouldin in the multi-seed summary, while GCN or VAST-GCN has higher modularity in each scenario family.',
    '7.4 Silhouette Score Comparison':'The verified values are 0.7908, 0.7771, 0.7493, and 0.6946 for DANMF+Attn in the four scenarios. The corresponding GCN values are 0.2479, 0.2576, 0.2273, and 0.2378.',
    '7.5 Modularity Comparison':'The 1000_10 multi-seed summary reports modularity 0.7426 for GCN, 0.7302 for VAST-GCN, and 0.1657 for DANMF+Attn. This is why the paper does not claim DANMF is best on every metric.',
    '7.6 Davies-Bouldin Index Comparison':'DANMF+Attn reports lower DB values than the graph baselines in each scenario summary. Lower DB is consistent with the stronger silhouette separation.',
    '7.7 Cluster Head Stability Analysis':'The MAL-ACH ablation shows that LET and the composite score contribute to longer head tenure. Stability is interpreted together with reachability, not as a standalone objective.',
    '7.8 CH Change Rate Analysis':'For 100_10, full MAL-ACH has CHCR 0.0536, without LET 0.0714, and degree-only 0.1429. These are the focused CH results used in the draft.',
    '7.9 Average CH Lifetime Analysis':'The same comparison gives lifetimes 8.57 s, 7.50 s, and 5.00 s. The result supports fewer unnecessary changes when LET is included.',
    '7.10 Ablation Study Results':'The repository contains 14-variant suites for VAST-GCN, DANMF, and MAL-ACH. Removing learned attention increases the DANMF Davies-Bouldin value in the 100_10 aggregate, while the effect of removing angular alignment depends on the scenario.',
    '7.11 Performance Across Different Vehicle Densities':'The 1000_10 case retains a strong DANMF silhouette but shows the expected change in modularity trade-off. Dense scenarios also have fewer common vehicles in corrected temporal windows than their nominal label suggests.',
    '7.12 Performance Across Different Vehicle Speeds':'The 100_25 case tests a higher speed while keeping nominal demand at 100. DANMF+Attn remains strongest for silhouette in the multi-seed summary.',
    '7.13 Comparison of All Four Models':'MixHopGCN is included in the full CSV and plots even when the focused table highlights GCN and VAST-GCN. Its multi-hop aggregation is useful as a middle baseline but does not dominate the verified silhouette summary.',
    '7.14 Overall Performance Discussion':'The overall conclusion is conditional: DANMF+Attn is best for latent community separation; GCN and VAST-GCN are often better aligned with physical modularity; MAL-ACH improves head stability relative to degree-only selection.',
    '8.1 Discussion of Results':'The results make the representation-versus-topology distinction explicit. A model can separate communities in embedding space without maximizing physical modularity, and that difference is meaningful for how the cluster will be used.',
    '8.2 Advantages of the Proposed System':'The system is interpretable at the affinity level, separates community discovery from head operation, includes reproducible seeds, and provides safety constraints for an incumbent head.',
    '8.3 Technical Limitations':'The implementation uses a one-hop binary communication graph, simplified linear mobility for some temporal evaluations, and model-specific input handling. It does not model packet loss or channel fading.',
    '8.4 Computational Limitations':'Dense adjacency and pairwise LET calculations can grow quadratically with the number of active vehicles. The project demonstrates feasibility for its scenarios but does not provide a full complexity benchmark.',
    '8.5 Dataset Limitations':'SUMO traces are simulated. The route and demand distributions do not cover all real traffic patterns, road geometries, weather conditions, or wireless interference situations.',
    '8.6 Current Experimental Limitations':'The corrected 15-step temporal pass is evaluation-only and uses a seed-42 checkpoint identifier. It is not a new five-seed temporal confidence interval. Delay and throughput remain analytical proxies.',
    '8.7 Future Enhancements':'Future work should add packet-level Veins or ns-3 validation, 5G-NR V2X channel models, online adaptation, multi-hop head hierarchies, larger real-world traces, and per-seed temporal reruns.',
    '9.1 Project Summary':'The project implements a complete pipeline from mobility traces to clusters and heads. It includes reference baselines, a proposed embedding model, a proposed CH selector, and reproducible evaluation scripts.',
    '9.2 Main Contributions':'The main contributions are kinematic affinity, non-negative community embeddings, MAL-ACH score and hysteresis, and an evidence-first multi-scenario evaluation.',
    '9.3 Experimental Findings':'DANMF+Attn leads silhouette in all four reported scenarios; GCN/VAST-GCN often lead modularity; full MAL-ACH reduces CH turnover relative to degree-only selection in the focused ablation.',
    '9.4 Final Conclusion':'The proposed system is a promising mobility-aware clustering design, but the strongest claim supported by the evidence is complementary performance across objectives rather than universal dominance. Packet-level validation remains necessary before deployment claims.'
    }.get(sub,'This subsection documents the implementation and evidence used in the project. The discussion is based on repository files, saved results, and the supplied reference paper; missing evidence is recorded rather than assumed.')

# ---------- figures and tables ----------
figs=[
('Proposed_Architecture_VANET.png','Overall proposed system architecture.'),
('Project_Summary_VANET.png','Project workflow and component summary.'),
('Comparison_Existing_System_VANET.png','Existing-system and proposed-system comparison.'),
('Results_VANET.png','Result-collection view from the project artefacts.'),
('Testing_Validation_VANET.png','Testing and validation workflow.'),
('results/scalability/scalability_silhouette.png','Silhouette scalability across scenarios.'),
('results/scalability/scalability_modularity.png','Modularity scalability across scenarios.'),
('results/100_10/ablation/ablation_danmf.png','DANMF component ablation.'),
('results/100_10/ablation/ablation_mal_ach.png','MAL-ACH component ablation.'),
('results/zeroshot/zero_shot_transfer.png','Zero-shot transfer from 100_10.'),
('results/100_10/plots/spatial_cluster_and_ch_map.png','Spatial cluster and CH map.'),
('results/100_10/plots_evaluation_only_15step/temporal_15step_metrics_100_10.png','Corrected 15-step temporal metrics for 100_10.')
]

sil_rows=[['100_10','0.7908 ± 0.1498','0.2479 ± 0.0096','0.1836 ± 0.0098','0.2548 ± 0.0051'],['100_25','0.7771 ± 0.1446','0.2576 ± 0.0110','0.4029 ± 0.1312','0.2590 ± 0.0140'],['500_10','0.7493 ± 0.0213','0.2273 ± 0.0088','0.2321 ± 0.0100','0.2310 ± 0.0123'],['1000_10','0.6946 ± 0.0165','0.2378 ± 0.0107','0.2086 ± 0.0089','0.2405 ± 0.0069']]
mod_rows=[['100_10','0.1522 ± 0.1540','0.7685 ± 0.0222','0.4067 ± 0.0590','0.7743 ± 0.0153'],['100_25','0.1687 ± 0.1462','0.7642 ± 0.0251','0.0785 ± 0.1448','0.7456 ± 0.0199'],['500_10','0.1147 ± 0.0655','0.7711 ± 0.0248','0.2042 ± 0.0000','0.7064 ± 0.0414'],['1000_10','0.1657 ± 0.0134','0.7426 ± 0.0113','0.2304 ± 0.0381','0.7302 ± 0.0057']]
db_rows=[['100_10','0.3314 ± 0.2730','1.3788 ± 0.0508','1.4155 ± 0.0490','1.3150 ± 0.0220'],['100_25','0.4028 ± 0.2212','1.3491 ± 0.0468','1.0574 ± 0.5518','1.2686 ± 0.0330'],['500_10','0.4734 ± 0.0467','1.4061 ± 0.0561','1.8561 ± 0.0627','1.3320 ± 0.0364'],['1000_10','0.4741 ± 0.0254','1.4441 ± 0.0569','1.5353 ± 0.0449','1.3803 ± 0.0449']]

# ---------- PDF ----------
ps=getSampleStyleSheet()
ps.add(ParagraphStyle(name='PT',parent=ps['Title'],fontName='Times-Roman',fontSize=18,leading=22,alignment=TA_CENTER,spaceAfter=9))
ps.add(ParagraphStyle(name='PA',parent=ps['Normal'],fontName='Times-Roman',fontSize=10.5,leading=14,alignment=TA_CENTER,spaceAfter=2))
ps.add(ParagraphStyle(name='PS',parent=ps['Normal'],fontName='Times-Roman',fontSize=9,leading=12,alignment=TA_CENTER,textColor=colors.HexColor('#555555'),spaceAfter=12))
ps.add(ParagraphStyle(name='CH',parent=ps['Heading1'],fontName='Times-Roman',fontSize=14,leading=17,spaceBefore=4,spaceAfter=7))
ps.add(ParagraphStyle(name='SH',parent=ps['Heading2'],fontName='Times-Roman',fontSize=10.8,leading=13,spaceBefore=5,spaceAfter=4))
ps.add(ParagraphStyle(name='BJ',parent=ps['BodyText'],fontName='Times-Roman',fontSize=9.2,leading=13,alignment=TA_JUSTIFY,spaceAfter=6))
ps.add(ParagraphStyle(name='CAP',parent=ps['BodyText'],fontName='Times-Roman',fontSize=8.1,leading=10,alignment=TA_CENTER,textColor=colors.HexColor('#1F4E79'),spaceAfter=7))
ps.add(ParagraphStyle(name='REF',parent=ps['BodyText'],fontName='Times-Roman',fontSize=8.2,leading=10.5,leftIndent=12,firstLineIndent=-12,spaceAfter=3))
ps.add(ParagraphStyle(name='CODE',parent=ps['BodyText'],fontName='Courier',fontSize=7.8,leading=10,backColor=colors.HexColor('#F3F4F6'),leftIndent=12,rightIndent=12,spaceBefore=3,spaceAfter=6))
def P(t,s='BJ'): return Paragraph(t,ps[s])
def pdf_table(headers,rows,fs=7.7):
    t=Table([headers]+rows,repeatRows=1,hAlign='CENTER')
    st=[('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1F4E79')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,-1),'Times-Roman'),('FONTSIZE',(0,0),(-1,-1),fs),('LEADING',(0,0),(-1,-1),fs+2),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#D9D9D9')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ALIGN',(1,1),(-1,-1),'CENTER'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]
    for i in range(1,len(rows)+1):
        if i%2==0: st.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor('#F2F6FA')))
    t.setStyle(TableStyle(st)); return t
def pimg(path,cap,w=6.0):
    p=ROOT/path
    if not p.exists(): return []
    return [Image(str(p),width=w*inch,height=w*inch*.61),P(cap,'CAP')]
class NumCanvas(canvas.Canvas):
    def __init__(self,*a,**k): super().__init__(*a,**k); self.states=[]
    def showPage(self): self.states.append(dict(self.__dict__)); self._startPage()
    def save(self):
        n=len(self.states)
        for st in self.states:
            self.__dict__.update(st); self.saveState(); self.setFont('Times-Roman',8); self.setFillColor(colors.HexColor('#555555')); self.drawCentredString(A4[0]/2,.38*inch,f'VANET project manuscript | Page {self._pageNumber} of {n}'); self.restoreState(); super().showPage()
        super().save()
story=[P(title,'PT'),P(' • '.join(authors[:2]),'PA'),P(' • '.join(authors[2:]),'PA'),P('Complete technical project draft','PS'),P('Abstract','CH'),P(abstract),P('<b>Keywords:</b> '+keywords,'BJ')]
story += [P('Table of Contents','CH')]
for x in ['Front Matter','Chapter 1: Introduction','Chapter 2: Literature Review and Existing System','Chapter 3: Proposed System and Methodology','Chapter 4: System Design and Implementation','Chapter 5: Model Architecture and Training','Chapter 6: Testing and Evaluation','Chapter 7: Results and Comparative Analysis','Chapter 8: Discussion, Limitations and Future Scope','Chapter 9: Conclusion','Appendix A: Reproducibility Checklist','Appendix B: Evidence Status','References']: story.append(P(x+' ........................................................................','BJ'))
story += [P('List of Figures','CH')]
for i,(_,cap) in enumerate(figs,1): story.append(P(f'Figure {i}. {cap}','BJ'))
story += [P('List of Tables','CH')]
for i,x in enumerate(['Evaluation scenarios','Multi-seed silhouette comparison','Modularity comparison','Davies-Bouldin comparison','Focused MAL-ACH ablation','Model implementation summary','Corrected temporal windows','Evidence status audit'],1): story.append(P(f'Table {i}. {x}','BJ'))
story += [P('List of Abbreviations','CH'),P('VANET – Vehicular Ad-Hoc Network; V2V – Vehicle-to-Vehicle; CH – Cluster Head; GCN – Graph Convolutional Network; GNN – Graph Neural Network; DANMF – Deep Autoencoder-like Non-Negative Matrix Factorization; MAL-ACH – Mobility-Adaptive Link-Stability Adaptive Cluster Head; LET – Link Expiration Time; RMS – Relative Mobility Stability; SUMO – Simulation of Urban MObility; FCD – Floating Car Data; DB – Davies-Bouldin; CHCR – Cluster Head Change Rate.','BJ'),PageBreak()]
chapters=[
('Chapter 1: Introduction',['1.1 Introduction to VANETs','1.2 Importance of Vehicle-to-Vehicle Communication','1.3 VANET Architecture and Characteristics','1.4 Role of Clustering in VANETs','1.5 Importance of Cluster Head Selection','1.6 Challenges in Dynamic Vehicular Networks','1.7 Research Motivation','1.8 Problem Statement','1.9 Research Objectives','1.10 Project Contributions','1.11 Organization of the Manuscript']),
('Chapter 2: Literature Review and Existing System',['2.1 Introduction','2.2 Traditional VANET Clustering Techniques','2.3 Mobility-Based Clustering','2.4 Graph Neural Networks','2.5 Standard GCN','2.6 MixHop-GCN','2.7 VAST-GCN','2.8 Deep Non-Negative Matrix Factorization','2.9 Attention-Based Learning','2.10 Existing Cluster Head Selection Methods','2.11 Limitations of Existing Approaches','2.12 Research Gap']),
('Chapter 3: Proposed System and Methodology',['3.1 Overview of the Proposed System','3.2 Proposed System Architecture','3.3 Complete System Workflow','3.4 SUMO-Based Vehicular Mobility Simulation','3.5 Vehicle Data Collection','3.6 Data Preprocessing','3.7 Feature Extraction','3.8 Distance Matrix Calculation','3.9 Adjacency Matrix Generation','3.10 Graph Construction','3.11 Kinematic-Guided DANMF+Attention Architecture','3.12 Mobility-Adaptive MAL-ACH Architecture','3.13 Clustering Mechanism','3.14 Cluster Head Selection','3.15 Complete Proposed Algorithm','3.16 Mathematical Formulation']),
('Chapter 4: System Design and Implementation',['4.1 Hardware Requirements','4.2 Software Requirements','4.3 Development Environment','4.4 Programming Languages and Libraries','4.5 SUMO Configuration','4.6 Dataset Generation','4.7 Data Preprocessing Implementation','4.8 Graph Generation Implementation','4.9 Model Implementation','4.10 Training Implementation','4.11 Clustering Implementation','4.12 Cluster Head Selection Implementation','4.13 Main Execution Pipeline','4.14 Output Generation']),
('Chapter 5: Model Architecture and Training',['5.1 Introduction','5.2 GCN Baseline Architecture','5.3 MixHop-GCN Architecture','5.4 VAST-GCN Architecture','5.5 DANMF+Attention Architecture','5.6 Training Dataset','5.7 Input Features','5.8 Graph Representation','5.9 Model Hyperparameters','5.10 Training Procedure','5.11 Loss Function','5.12 Optimization Process','5.13 Model Saving and Loading','5.14 Embedding Generation','5.15 Model Comparison']),
('Chapter 6: Testing and Evaluation',['6.1 Testing Objectives','6.2 Experimental Environment','6.3 Experimental Scenarios','6.4 Dataset Validation','6.5 Model Testing Procedure','6.6 Multi-Seed Evaluation','6.7 Ablation Testing','6.8 Clustering Evaluation Metrics','6.9 Silhouette Score','6.10 Modularity','6.11 Davies-Bouldin Index','6.12 Cluster Head Change Rate','6.13 Average Cluster Head Lifetime','6.14 Cluster Connectivity','6.15 Communication Performance Metrics','6.16 Testing Results and Validation']),
('Chapter 7: Results and Comparative Analysis',['7.1 Introduction','7.2 Training Performance','7.3 Clustering Performance','7.4 Silhouette Score Comparison','7.5 Modularity Comparison','7.6 Davies-Bouldin Index Comparison','7.7 Cluster Head Stability Analysis','7.8 CH Change Rate Analysis','7.9 Average CH Lifetime Analysis','7.10 Ablation Study Results','7.11 Performance Across Different Vehicle Densities','7.12 Performance Across Different Vehicle Speeds','7.13 Comparison of All Four Models','7.14 Overall Performance Discussion']),
('Chapter 8: Discussion, Limitations and Future Scope',['8.1 Discussion of Results','8.2 Advantages of the Proposed System','8.3 Technical Limitations','8.4 Computational Limitations','8.5 Dataset Limitations','8.6 Current Experimental Limitations','8.7 Future Enhancements']),
('Chapter 9: Conclusion',['9.1 Project Summary','9.2 Main Contributions','9.3 Experimental Findings','9.4 Final Conclusion'])]

for ci,(ch,subs) in enumerate(chapters,1):
    story += [P(ch,'CH')]
    if ci in [3,4,6,7]: story += pimg(ROOT/Path(figs[min(ci-1,len(figs)-1)][0]),f'Figure {ci}. Supporting project artefact for {ch}.',5.7)
    for sub in subs:
        story += [P(sub,'SH'),P(para_text(ch,sub))]
    if ci==3:
        story += [P('Equation (1): S_ij = sigmoid(Q_i K_j^T / sqrt(d_k)) exp(-|v_i-v_j|/5) [1+cos(theta_i-theta_j)]/2 (A_ij + I_ij).','CODE'),P('Equation (2): H^(l) = ReLU(H^(l-1) W_+^(l)), with W_+^(l) constrained to be non-negative.','CODE'),P('Equation (3): LET_ij = (-(ab+cd) + sqrt((a^2+c^2)R_c^2 - (ad-bc)^2))/(a^2+c^2).','CODE'),P('Equation (4), verified implementation score: W_i = 0.35 LET_i + 0.25 Connectivity_i + 0.20 Community_i + 0.10 Centrality_i + 0.10 Lifetime_i.','CODE')]
        story += pimg(ROOT/'Proposed_Architecture_VANET.png','Figure 4. Proposed architecture used in the implementation.',5.8)
    if ci==4:
        story += [P('Representative execution sequence: python main.py --stage vast_gcn; python main.py --stage danmf; python main.py --stage temporal; python main.py --stage plots.','CODE')]
        story += pimg(ROOT/'Project_Summary_VANET.png','Figure 5. Project workflow and output artefacts.',5.8)
    if ci==5:
        story += [pdf_table(['Model','Input','Core blocks','Output'],[['GCN','Current graph features','2 GCNConv layers','8-D embedding'],['MixHopGCN','Current graph features','0/1/2-hop MixHop + linear','8-D embedding'],['VAST-GCN','5-step sequence','Transformer + channel + spatial attention + GCN','8-D embedding'],['DANMF+Attn','5-step sequence + raw kinematics','Attention + [N,64,32,8] NMF','8-D non-negative embedding']],7.8),P('Table 6. Model implementation summary.','CAP')]
        story += pimg(ROOT/'Comparison_Existing_System_VANET.png','Figure 6. Reference and proposed-system comparison.',5.7)
    if ci==6:
        story += [pdf_table(['Scenario','Window','Common active vehicles','Evidence type'],[['100_10','5–19','100','Corrected evaluation-only'],['100_25','3–17','100','Corrected evaluation-only'],['500_10','378–392','166','Corrected evaluation-only'],['1000_10','19–33','995','Corrected evaluation-only']],7.8),P('Table 7. Corrected temporal evaluation windows.','CAP')]
        story += pimg(ROOT/'Testing_Validation_VANET.png','Figure 7. Testing and validation workflow.',5.7)
    if ci==7:
        story += [P('Table 2. Multi-seed silhouette comparison','SH'),pdf_table(['Scenario','DANMF+Attn','GCN','MixHopGCN','VAST-GCN'],sil_rows,7.4),P('Table 2. Silhouette score comparison (mean ± standard deviation).','CAP')]
        story += pimg(ROOT/'results/scalability/scalability_silhouette.png','Figure 8. Silhouette scalability.',5.8)+pimg(ROOT/'results/100_10/ablation/ablation_mal_ach.png','Figure 9. MAL-ACH CH-stability ablation.',5.8)+pimg(ROOT/'results/zeroshot/zero_shot_transfer.png','Figure 10. Zero-shot transfer.',5.8)
    if ci != 8: story.append(PageBreak())
story += [P('Appendix A: Reproducibility Checklist','CH'),P('The project can be reproduced in stages from the repository root. First, the SUMO scenario files and route files are used to produce FCD traces. Next, dataset_temporal.py selects a stable five-step window, writes normalized feature matrices and adjacency matrices, and creates the PyTorch Geometric edge index. The model stages then train or load the four embedding models. Finally, benchmark, ablation, traditional-baseline, zero-shot, temporal, and plotting scripts export the CSV and image artefacts used in this manuscript.','BJ'),P('The frozen evidence set is intentionally separated from future work. The saved checkpoints and embeddings are the source for the reported multi-seed clustering tables. The corrected 15-step pass reuses saved embeddings and records explicit scenario labels and common-node counts. A future rerun should preserve the seed list, record hardware, and produce per-seed temporal confidence intervals.','BJ'),P('Recommended execution sequence: main.py --stage vast_gcn; main.py --stage danmf; main.py --stage multiseed; main.py --stage ablation; main.py --stage traditional; main.py --stage zeroshot; main.py --stage temporal; main.py --stage plots. The commands should be run from the project root with the repository environment and should not be interpreted as evidence that a new run was performed during manuscript preparation.','CODE'),PageBreak(),P('Appendix B: Evidence Status','CH'),P('Completed evidence includes model source files, saved model checkpoints for all four scenarios, embeddings, clustering metrics, five-seed summary tables, ablation outputs, zero-shot outputs, traditional-baseline CSVs, corrected temporal CSVs, and generated figures. The validation report in this folder lists the exact artefact families inspected.','BJ'),P('Evidence gaps are packet-level wireless delivery, channel fading, real-road validation, deployment hardware measurements, and a new five-seed temporal rerun after the corrected window selection. These gaps do not invalidate the clustering comparison, but they limit the strength of any deployment or communication-performance claim.','BJ'),P('The manuscript therefore uses careful wording: “strongest silhouette separation” for DANMF+Attn, “often higher physical modularity” for GCN/VAST-GCN, and “lower CH turnover in the focused ablation” for MAL-ACH. This keeps the conclusion aligned with the available results rather than turning one metric into a universal claim.')]
story += [PageBreak(),P('References','CH')]
refs=['[1] A. Shandilya, V. Gupta, B. P. Alapatt, and R. C. Poonia, “VAST-GCN: An Attention-Driven Graph Convolutional Network (GCN) for Robust Cluster Head Selection in Vehicular Ad-Hoc Networks,” International Journal of Networked and Distributed Computing, vol. 13, no. 25, 2025, doi:10.1007/s44227-025-00069-w.','[2] T. Kipf and M. Welling, “Semi-Supervised Classification with Graph Convolutional Networks,” ICLR, 2017.','[3] S. Abu-El-Haija et al., “MixHop: Higher-Order Graph Convolutional Architectures via Sparsified Neighborhood Mixing,” ICML, 2019.','[4] Y. Ye et al., “Deep Autoencoder-like Nonnegative Matrix Factorization for Community Detection,” CIKM, 2018.','[5] M. Behrisch et al., “SUMO—Simulation of Urban MObility: An Overview,” in SIMUL, 2011.','[6] H. Hartenstein and K. P. Laberteaux, VANET: Vehicular Applications and Inter-Networking Technologies, Wiley, 2010.','[7] J. Santa et al., “Road-aware vehicle-to-vehicle communications,” IEEE Communications Magazine, 2013.','[8] A. Festag, “Cooperative intelligent transport systems standards in Europe,” IEEE Communications Magazine, 2015.','[9] P. Basu, N. Khan, and D. C. Little, “A mobility based metric for clustering in mobile ad hoc networks,” IEEE ICDCS, 2001.','[10] M. Gerla and J. T.-C. Tsai, “Multicluster, mobile, multimedia radio network,” IEEE Transactions on Vehicular Technology, 1995.','[11] C. E. Perkins, Ad Hoc Networking, Addison-Wesley, 2001.','[12] T. R. Henderson et al., “Vehicular ad hoc networks: applications and challenges,” IEEE Communications Magazine, 2008.','[13] IEEE, “IEEE Standard for Information Technology—Wireless LAN Medium Access Control and Physical Layer Specifications—Amendment 6: Wireless Access in Vehicular Environments,” IEEE 802.11p, 2010.','[14] C. Shea et al., “Mobility-aware clustering for ad hoc networks,” IEEE WCNC, 2003.','[15] A. V. Vasilakos et al., “VANETs: A survey on current research, challenges and future directions,” Computer Networks, 2012.']
for r in refs: story.append(P(r,'REF'))
SimpleDocTemplate(str(PDF),pagesize=A4,leftMargin=.62*inch,rightMargin=.62*inch,topMargin=.55*inch,bottomMargin=.55*inch,title=title,author='; '.join(authors)).build(story,canvasmaker=NumCanvas)

# ---------- DOCX ----------
d=Document(); sec=d.sections[0]; sec.top_margin=Inches(.65); sec.bottom_margin=Inches(.65); sec.left_margin=Inches(.75); sec.right_margin=Inches(.75)
st=d.styles['Normal']; st.font.name='Times New Roman'; st.font.size=Pt(10)
for name,size in [('Title',20),('Heading 1',15),('Heading 2',11.5),('Heading 3',10.5)]:
    s=d.styles[name]; s.font.name='Times New Roman'; s.font.size=Pt(size); s.font.bold=True; s.font.color.rgb=RGBColor(0,0,0)
def dp(text,style=None):
    p=d.add_paragraph(style=style); p.paragraph_format.line_spacing=1.08; p.paragraph_format.space_after=Pt(5); p.add_run(text); return p
def dh(text,level=1): d.add_heading(text,level=level)
def dfig(rel,cap,width=6.1):
    path=ROOT/rel
    if path.exists():
        p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(str(path),width=Inches(width))
        q=d.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=q.add_run(cap); rr.bold=True; rr.font.size=Pt(8.5); rr.font.color.rgb=RGBColor(31,78,121)
def dtable(headers,rows):
    t=d.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,hx in enumerate(headers):
        c=t.rows[0].cells[i]; c.text=hx; shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'1F4E79'); c._tc.get_or_add_tcPr().append(shade)
        for r in c.paragraphs[0].runs: r.font.color.rgb=RGBColor(255,255,255); r.bold=True; r.font.size=Pt(8)
    for j,row in enumerate(rows):
        cs=t.add_row().cells
        for i,v in enumerate(row):
            cs[i].text=str(v)
            for r in cs[i].paragraphs[0].runs: r.font.size=Pt(8)
    dp('','Normal')
dp(title,'Title'); dp(' • '.join(authors[:2]),'Normal'); dp(' • '.join(authors[2:]),'Normal'); dp('Complete technical project draft','Normal')
dh('Abstract',1); dp(abstract); dp('Keywords: '+keywords)
dh('Table of Contents',1)
for x in ['Front Matter']+[c[0] for c in chapters]+['Appendix A: Reproducibility Checklist','Appendix B: Evidence Status','References']: dp(x)
dh('List of Figures',1)
for i,(_,cap) in enumerate(figs,1): dp(f'Figure {i}. {cap}')
dh('List of Tables',1)
for i,x in enumerate(['Evaluation scenarios','Multi-seed silhouette comparison','Modularity comparison','Davies-Bouldin comparison','Focused MAL-ACH ablation','Model implementation summary','Corrected temporal windows','Evidence status audit'],1): dp(f'Table {i}. {x}')
dh('List of Abbreviations',1); dp('VANET – Vehicular Ad-Hoc Network; V2V – Vehicle-to-Vehicle; CH – Cluster Head; GCN – Graph Convolutional Network; GNN – Graph Neural Network; DANMF – Deep Autoencoder-like Non-Negative Matrix Factorization; MAL-ACH – Mobility-Adaptive Link-Stability Adaptive Cluster Head; LET – Link Expiration Time; RMS – Relative Mobility Stability; SUMO – Simulation of Urban MObility; FCD – Floating Car Data; DB – Davies-Bouldin; CHCR – Cluster Head Change Rate.'); d.add_page_break()
for ci,(ch,subs) in enumerate(chapters,1):
    dh(ch,1)
    if ci in [3,4,6,7]: dfig(Path(figs[min(ci-1,len(figs)-1)][0]),f'Supporting project artefact for {ch}.',5.8)
    for sub in subs: dh(sub,2); dp(para_text(ch,sub))
    if ci==3:
        dp('Equation (1): S_ij = sigmoid(Q_i K_j^T / sqrt(d_k)) exp(-|v_i-v_j|/5) [1+cos(theta_i-theta_j)]/2 (A_ij + I_ij).')
        dp('Equation (2): H^(l) = ReLU(H^(l-1) W_+^(l)), with non-negative projected weights.')
        dp('Equation (3): LET_ij = (-(ab+cd) + sqrt((a^2+c^2)R_c^2 - (ad-bc)^2))/(a^2+c^2).')
        dp('Equation (4), verified implementation: W_i = 0.35 LET_i + 0.25 Connectivity_i + 0.20 Community_i + 0.10 Centrality_i + 0.10 Lifetime_i.')
        dfig(Path('Proposed_Architecture_VANET.png'),'Proposed architecture used in the implementation.',5.8)
    if ci==4: dfig(Path('Project_Summary_VANET.png'),'Project workflow and output artefacts.',5.8)
    if ci==5:
        dtable(['Model','Input','Core blocks','Output'],[['GCN','Current graph features','2 GCNConv layers','8-D embedding'],['MixHopGCN','Current graph features','0/1/2-hop MixHop + linear','8-D embedding'],['VAST-GCN','5-step sequence','Transformer + channel + spatial attention + GCN','8-D embedding'],['DANMF+Attn','5-step sequence + raw kinematics','Attention + [N,64,32,8] NMF','8-D non-negative embedding']]); dfig(Path('Comparison_Existing_System_VANET.png'),'Reference and proposed-system comparison.',5.7)
    if ci==6: dtable(['Scenario','Window','Common active vehicles','Evidence'],[['100_10','5–19','100','Evaluation-only'],['100_25','3–17','100','Evaluation-only'],['500_10','378–392','166','Evaluation-only'],['1000_10','19–33','995','Evaluation-only']]); dfig(Path('Testing_Validation_VANET.png'),'Testing and validation workflow.',5.7)
    if ci==7:
        dtable(['Scenario','DANMF+Attn','GCN','MixHopGCN','VAST-GCN'],sil_rows); dp('Table 2. Silhouette score comparison (mean ± standard deviation).')
        dfig(Path('results/scalability/scalability_silhouette.png'),'Silhouette scalability.',5.8); dfig(Path('results/100_10/ablation/ablation_mal_ach.png'),'MAL-ACH CH-stability ablation.',5.8); dfig(Path('results/zeroshot/zero_shot_transfer.png'),'Zero-shot transfer.',5.8)
    if ci != 8: d.add_page_break()
dh('Appendix A: Reproducibility Checklist',1); dp('The project can be reproduced in stages from the repository root. SUMO scenario and route files produce FCD traces; dataset_temporal.py selects a stable five-step window and writes features, adjacency, and edge_index; model stages train or load embeddings; benchmark, ablation, zero-shot, temporal, and plotting stages export the evidence artefacts used in this manuscript. The frozen evidence set is separated from future work, and the corrected 15-step pass is identified as evaluation-only.'); dp('Recommended execution sequence: main.py --stage vast_gcn; main.py --stage danmf; main.py --stage multiseed; main.py --stage ablation; main.py --stage traditional; main.py --stage zeroshot; main.py --stage temporal; main.py --stage plots.')
d.add_page_break(); dh('Appendix B: Evidence Status',1); dp('Completed evidence includes model source files, checkpoints, embeddings, clustering metrics, five-seed summary tables, ablation outputs, zero-shot outputs, traditional-baseline CSVs, corrected temporal CSVs, and generated figures. Evidence gaps are packet-level wireless delivery, channel fading, real-road validation, deployment hardware measurements, and a new five-seed temporal rerun after corrected window selection. The manuscript uses careful wording: strongest silhouette separation for DANMF+Attn, often higher physical modularity for GCN/VAST-GCN, and lower CH turnover in the focused MAL-ACH ablation.')
d.add_page_break(); dh('References',1)
for r in refs: dp(r)
# footer
for s in d.sections:
    f=s.footer.paragraphs[0]; f.alignment=WD_ALIGN_PARAGRAPH.CENTER; run=f.add_run('VANET project manuscript | '); run.font.size=Pt(8); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); f._p.append(fld)
d.core_properties.title=title; d.core_properties.author='; '.join(authors); d.save(DOCX)
print(PDF); print(DOCX)

