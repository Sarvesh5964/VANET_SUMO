import os
import sys
import numpy as np
import pandas as pd

import reportlab
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable, ListFlowable, ListItem
)
from reportlab.pdfgen import canvas

# ----------------------------------------------------------------------
# Custom NumberedCanvas for Running Headers and Footers ("Page X of Y")
# ----------------------------------------------------------------------
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber == 1:
            # Suppress header and footer on cover page
            return

        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#475569")) # Slate gray

        # Running Header
        self.drawString(36, 756, "VANET Major Project — Comprehensive Guide & Viva Defense Document")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 750, 576, 750)

        # Running Footer
        self.line(36, 45, 576, 45)
        self.setFont("Helvetica", 8)
        self.drawString(36, 32, "Confidential Research Document | Department of Computer Science & Engineering")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(576, 32, page_str)
        self.restoreState()


def build_vanet_pdf():
    pdf_filename = "Complete_VANET_Project_Explanation.pdf"
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=letter,
        leftMargin=36,  # 0.5 in
        rightMargin=36,
        topMargin=54,   # 0.75 in
        bottomMargin=54
    )

    # ------------------------------------------------------------------
    # Styles Setup
    # ------------------------------------------------------------------
    styles = getSampleStyleSheet()

    # Palette
    c_primary = colors.HexColor("#1E3A8A")   # Deep Navy
    c_secondary = colors.HexColor("#2563EB") # Royal Blue
    c_accent = colors.HexColor("#0D9488")    # Teal
    c_dark = colors.HexColor("#1F2937")      # Slate Dark Text
    c_bg_light = colors.HexColor("#F8FAFC")  # Off-white

    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=c_primary,
        alignment=0, # Left-aligned
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=c_secondary,
        alignment=0,
        spaceAfter=20
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=18,
        textColor=c_primary,
        spaceBefore=16,
        spaceAfter=8,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=15,
        textColor=c_secondary,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )

    h3_style = ParagraphStyle(
        'Heading3_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=13,
        textColor=c_accent,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12.5,
        textColor=c_dark,
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=4
    )

    code_box_style = ParagraphStyle(
        'CodeBox',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#0F172A"),
        backColor=colors.HexColor("#F1F5F9"),
        borderColor=colors.HexColor("#CBD5E1"),
        borderWidth=0.5,
        borderPadding=6,
        spaceBefore=6,
        spaceAfter=8
    )

    callout_style = ParagraphStyle(
        'CalloutText',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
        backColor=colors.HexColor("#EFF6FF"),
        borderColor=colors.HexColor("#93C5FD"),
        borderWidth=0.5,
        borderPadding=6,
        spaceBefore=6,
        spaceAfter=8
    )

    tbl_header_style = ParagraphStyle(
        'TblHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=1 # Center
    )

    tbl_cell_style = ParagraphStyle(
        'TblCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9.5,
        textColor=c_dark,
        alignment=0 # Left
    )

    tbl_cell_center = ParagraphStyle(
        'TblCellCenter',
        parent=tbl_cell_style,
        alignment=1 # Center
    )

    story = []

    # ------------------------------------------------------------------
    # TITLE & METADATA BLOCK
    # ------------------------------------------------------------------
    story.append(Spacer(1, 10))
    story.append(Paragraph("Complete VANET Major Project Explanation", title_style))
    story.append(Paragraph("A Comprehensive Technical Guide, Mathematical Formulation, Empirical Analysis, Codebase Mapping & Viva Defense Companion", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=c_primary, spaceBefore=0, spaceAfter=15))

    meta_text = """
    <b>Project Title:</b> Graph Neural Network-Based Clustering & Adaptive Cluster Head Selection in VANETs<br/>
    <b>Reference Paper:</b> Velocity & Spatial-Temporal Graph Convolutional Network (VAST-GCN, IJNDC 2025)<br/>
    <b>Proposed Enhancement:</b> Kinematic Self-Attention Matrix Factorization (DANMF+Attn) & Mobility-Aware Link-Stability Adaptive Cluster Head Selection (MAL-ACH)<br/>
    <b>Simulation Platform:</b> SUMO (Simulation of Urban MObility) & PyTorch Geometric (Python 3.13)<br/>
    <b>Evaluation Suite:</b> 4 Scenarios (100_10, 100_25, 500_10, 1000_10), Multi-Seed Ablations, Zero-Shot Generalization
    """
    story.append(Paragraph(meta_text, callout_style))
    story.append(Spacer(1, 10))

    # Load real consolidated CSV data for inclusion in tables
    csv_path = "results/consolidated_comparison.csv"
    if os.path.exists(csv_path):
        df_all = pd.read_csv(csv_path)
    else:
        df_all = pd.DataFrame()

    # ------------------------------------------------------------------
    # SECTION 1: VANET BASICS
    # ------------------------------------------------------------------
    story.append(Paragraph("1. VANET Basics", h1_style))
    story.append(Paragraph("<b>What is VANET?</b> A Vehicular Ad-Hoc Network (VANET) is a specialized subclass of Mobile Ad-Hoc Networks (MANETs) where moving vehicles function as mobile network nodes. Vehicles communicate wirelessly without relying on fixed cellular infrastructure.", body_style))
    
    story.append(Paragraph("<b>Key Architectural Components:</b>", h2_style))
    story.append(Paragraph("• <b>On-Board Unit (OBU):</b> Sensors, GPS, and wireless transceivers installed inside each vehicle to compute spatial coordinates, speed, heading angle, and acceleration.", bullet_style))
    story.append(Paragraph("• <b>Road-Side Unit (RSU):</b> Stationary infrastructure nodes deployed along highways or intersections acting as gateways to internet backbones.", bullet_style))
    story.append(Paragraph("• <b>V2V (Vehicle-to-Vehicle):</b> Direct multi-hop wireless communication between vehicles over DSRC or C-V2X channels (5.9 GHz band, 100m - 300m range).", bullet_style))
    story.append(Paragraph("• <b>V2I (Vehicle-to-Infrastructure):</b> Communication between vehicles and RSUs for traffic safety broadcasts and global routing.", bullet_style))

    story.append(Paragraph("<b>Dynamic Topology & The Need for Clustering:</b>", h2_style))
    story.append(Paragraph("Unlike traditional wireless networks, VANETs experience <i>extreme velocity (10 - 25 m/s or 36 - 90 km/h)</i>, rapid topology changes, and frequent wireless link disconnections. Flat broadcast routing leads to severe packet collision storms and network flooding. <b>Clustering</b> solves this by dynamically partitioning vehicles into virtual geographic groups (clusters).", body_style))
    
    story.append(Paragraph("<b>Cluster & Cluster Head (CH):</b>", h2_style))
    story.append(Paragraph("• <b>Cluster:</b> A subset of neighboring vehicles that share similar spatial proximity and velocity vectors.", bullet_style))
    story.append(Paragraph("• <b>Cluster Head (CH):</b> A designated leader vehicle elected within each cluster that manages intra-cluster data aggregation and coordinates inter-cluster packet routing.", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 2: PROJECT PROBLEM STATEMENT & OBJECTIVES
    # ------------------------------------------------------------------
    story.append(Paragraph("2. Project Problem Statement & Objectives", h1_style))
    story.append(Paragraph("<b>The Exact Problem Being Solved:</b> Existing VANET clustering schemes suffer from <b>high Cluster Head instability</b> (frequent re-elections, high Cluster Head Change Rate $\text{CHCR} > 2.0$), short CH lifetime ($< 2.5\text{s}$), and elevated V2V transmission delays ($> 70 \mu s$). Conventional methods elect static hub nodes without considering joint kinematic trajectory or link expiration time (LET).", body_style))

    story.append(Paragraph("<b>Why Conventional Methods Are Insufficient:</b>", h2_style))
    story.append(Paragraph("1. <i>Lowest-ID (LBC):</i> Selects the node with the lowest vehicle ID. It is completely static and ignores vehicle speed, direction, and spatial distance.", bullet_style))
    story.append(Paragraph("2. <i>MOBIC:</i> Uses local speed variance without predicting future link expiration or spatial trajectory.", bullet_style))
    story.append(Paragraph("3. <i>WCA (Weighted Clustering Algorithm):</i> Uses heuristic static weights requiring manual tuning without deep graph feature representation.", bullet_style))
    story.append(Paragraph("4. <i>Standard GCNs & VAST-GCN:</i> Focus primarily on static spatial graph convolution or degree centrality, electing boundary hub nodes that quickly pass out of communication range.", bullet_style))

    story.append(Paragraph("<b>Project Objectives:</b>", h2_style))
    story.append(Paragraph("• <b>Objective 1:</b> Develop a deep graph representation learning model (DANMF+Attention) that combines non-negative matrix factorization with kinematic self-attention to generate highly separable node embeddings (Silhouette score $S > 0.55$).", bullet_style))
    story.append(Paragraph("• <b>Objective 2:</b> Formulate an adaptive mobility-aware CH selection algorithm (MAL-ACH) combining Link Expiration Time (LET), kinematic alignment, community structure, and adaptive hysteresis to minimize re-election rate ($\text{CHCR} < 0.10$) and V2V latency ($\le 50 \mu s$).", bullet_style))
    story.append(Paragraph("• <b>Objective 3:</b> Validate across realistic SUMO traffic mobility traces across 100, 500, and 1000 vehicle densities at urban (10 m/s) and highway (25 m/s) speeds.", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 3: REFERENCE MODEL: VAST-GCN
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Reference Model: VAST-GCN", h1_style))
    story.append(Paragraph("<b>Full Form:</b> Velocity and Spatial-Temporal Graph Convolutional Network (Published in IJNDC 2025).", body_style))
    story.append(Paragraph("<b>Architecture & Inputs:</b> VAST-GCN processes a 3D historical motion sequence tensor $\mathbf{X}_{\text{seq}} \in \mathbb{R}^{N \times T \times F}$ ($T=5$ timesteps, $F=6$ features: $x, y, v, \theta, a, \Delta N$) alongside the spatial adjacency matrix $\mathbf{A} \in \mathbb{R}^{N \times N}$ constructed at communication range $R_c = 100\text{m}$.", body_style))

    story.append(Paragraph("<b>Three-Branch Attention Mechanism:</b>", h2_style))
    story.append(Paragraph("1. <i>Spatial GCN Branch:</i> Encodes 1-hop spatial graph topology via $\mathbf{Z}_{\text{spatial}} = \tilde{\mathbf{D}}^{-\frac{1}{2}}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-\frac{1}{2}}\mathbf{X}\mathbf{W}$.", bullet_style))
    story.append(Paragraph("2. <i>Temporal Multi-Head Self-Attention Branch:</i> Computes self-attention across the historical sliding timesteps $T$ to capture velocity trends.", bullet_style))
    story.append(Paragraph("3. <i>Channel Attention Branch:</i> Applies an MLP squeeze-and-excitation block over feature channels $F$ to weigh velocity vs. position.", bullet_style))

    story.append(Paragraph("<b>Evaluation & Limitations Identified in VAST-GCN:</b>", h2_style))
    story.append(Paragraph("• <i>Limitation 1:</i> VAST-GCN uses <b>Degree Centrality</b> for CH election. Degree centrality selects high-degree hub nodes, but in VANETs, high-degree nodes at intersections quickly move apart, causing rapid CH failure.", bullet_style))
    story.append(Paragraph("• <i>Limitation 2:</i> It lacks explicit Kinematic Link Expiration Time (LET) modeling between vehicle pairs.", bullet_style))
    story.append(Paragraph("• <i>Limitation 3:</i> High computational complexity without guaranteeing non-negative latent community factors.", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 4: COMPLETE PROJECT PIPELINE FLOW
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Our Project Pipeline Architecture", h1_style))
    story.append(Paragraph("The complete end-to-end experimental execution flow implemented in our repository is structured as follows:", body_style))

    pipeline_table_data = [
        [Paragraph("<b>Stage</b>", tbl_header_style), Paragraph("<b>Input Artifacts</b>", tbl_header_style), Paragraph("<b>Processing Component & Script</b>", tbl_header_style), Paragraph("<b>Output Artifacts</b>", tbl_header_style)],
        [Paragraph("<b>1. Simulation</b>", tbl_cell_style), Paragraph("SUMO Network & Route XML", tbl_cell_style), Paragraph("SUMO FCD Mobility Trace Export<br/><code>sumo -c config.sumocfg</code>", tbl_cell_style), Paragraph("<code>100_10.csv, 100_25.csv<br/>500_10.csv, 1000_10.csv</code>", tbl_cell_style)],
        [Paragraph("<b>2. Graph Preprocessing</b>", tbl_cell_style), Paragraph("Scenario CSVs", tbl_cell_style), Paragraph("Euclidean distance thresholding ($R_c=100m$)<br/><code>create_adjacency.py, create_features.py</code>", tbl_cell_style), Paragraph("<code>adjacency_*.csv<br/>features_*.csv</code>", tbl_cell_style)],
        [Paragraph("<b>3. Deep Learning</b>", tbl_cell_style), Paragraph("Graph & Sequence Tensors", tbl_cell_style), Paragraph("Train GCN, MixHop-GCN, VAST-GCN, DANMF<br/><code>train_models.py, train_danmf.py</code>", tbl_cell_style), Paragraph("Model Checkpoints<br/><code>*.pth, norm_stats_*.npz</code>", tbl_cell_style)],
        [Paragraph("<b>4. Embeddings</b>", tbl_cell_style), Paragraph("Trained Models & Graphs", tbl_cell_style), Paragraph("Latent feature extraction<br/><code>generate_embeddings_all.py</code>", tbl_cell_style), Paragraph("<code>embeddings_*_<scenario>.csv</code><br/>(8-dim latent vectors)", tbl_cell_style)],
        [Paragraph("<b>5. Clustering</b>", tbl_cell_style), Paragraph("Latent Embeddings", tbl_cell_style), Paragraph("K-Means spatial clustering ($k=4$)<br/><code>compare_clustering.py</code>", tbl_cell_style), Paragraph("<code>clusters_<scenario>.csv<br/>clustering_metrics.csv</code>", tbl_cell_style)],
        [Paragraph("<b>6. CH Selection</b>", tbl_cell_style), Paragraph("Clusters & Features", tbl_cell_style), Paragraph("Proposed MAL-ACH vs Degree Centrality<br/><code>mobility_ch_selection.py</code>", tbl_cell_style), Paragraph("<code>cluster_heads_<scenario>.csv</code>", tbl_cell_style)],
        [Paragraph("<b>7. Evaluation</b>", tbl_cell_style), Paragraph("CHs & Dynamic Traces", tbl_cell_style), Paragraph("Multi-timestep & Sliding-window analysis<br/><code>temporal_ch_evaluation.py, dynamic_cluster_stability.py</code>", tbl_cell_style), Paragraph("<code>temporal_ch_metrics.csv<br/>dynamic_clustering_metrics.csv</code>", tbl_cell_style)],
        [Paragraph("<b>8. Ablation & Baselines</b>", tbl_cell_style), Paragraph("Multi-seed configs", tbl_cell_style), Paragraph("5-seed ablation & Non-ML baselines<br/><code>run_ablation.py, traditional_baselines.py</code>", tbl_cell_style), Paragraph("<code>ablation/*.csv<br/>baselines/*.csv</code>", tbl_cell_style)],
        [Paragraph("<b>9. Publication</b>", tbl_cell_style), Paragraph("All Metric CSVs", tbl_cell_style), Paragraph("Plot generation & CSV organization<br/><code>generate_plots.py, main.py</code>", tbl_cell_style), Paragraph("7 PNG plots & CSVs in<br/><code>results/<scenario>/</code>", tbl_cell_style)]
    ]

    t_pipe = Table(pipeline_table_data, colWidths=[70, 100, 190, 180])
    t_pipe.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_pipe)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # SECTION 5: SUMO DATASET AND PREPROCESSING
    # ------------------------------------------------------------------
    story.append(Paragraph("5. SUMO Dataset & Preprocessing Pipeline", h1_style))
    story.append(Paragraph("<b>Actual Scenarios Executed in Code:</b>", h2_style))
    story.append(Paragraph("1. <code>100_10</code>: 100 vehicles, speed 10 m/s (36 km/h) — Standard urban road network.", bullet_style))
    story.append(Paragraph("2. <code>100_25</code>: 100 vehicles, speed 25 m/s (90 km/h) — High-speed arterial corridor.", bullet_style))
    story.append(Paragraph("3. <code>500_10</code>: 500 vehicles trace (177 active in snapshot window) — High-density urban corridor.", bullet_style))
    story.append(Paragraph("4. <code>1000_10</code>: 1000 vehicles trace (34 active in snapshot window) — Large-scale sparse highway region.", bullet_style))

    story.append(Paragraph("<b>Extracted Vehicle Features (6 Features per Node):</b>", h2_style))
    story.append(Paragraph("For each vehicle $i$ at timestep $t$, 6 physical features are extracted:<br/>"
                           "$$\mathbf{x}_i = [x_i, y_i, v_i, \theta_i, a_i, \Delta N_i]$$<br/>"
                           "• $(x_i, y_i)$: 2D Cartesian spatial position in meters.<br/>"
                           "• $v_i$: Scalar speed in m/s.<br/>"
                           "• $\theta_i$: Heading direction angle in degrees (converted to radians for kinematic LET).<br/>"
                           "• $a_i = (v_i(t) - v_i(t-1))/\Delta t$: Acceleration in $\text{m/s}^2$.<br/>"
                           "• $\Delta N_i = \sum_j |A_{ij}(t) - A_{ij}(t-1)|$: Neighbor change rate (topology volatility).", body_style))

    story.append(Paragraph("<b>Adjacency Matrix & Distance Calculation:</b>", h2_style))
    story.append(Paragraph("Euclidean distance between vehicle $i$ and vehicle $j$ is computed as:<br/>"
                           "$$d_{ij} = \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2}$$<br/>"
                           "The binary symmetric adjacency matrix $\mathbf{A} \in \{0, 1\}^{N \times N}$ is formed using communication range $R_c = 100\text{m}$:<br/>"
                           "$$A_{ij} = \\begin{cases} 1 & \\text{if } d_{ij} \\le 100\\text{m and } i \\ne j \\\\ 0 & \\text{otherwise} \\end{cases}$$", body_style))

    # ------------------------------------------------------------------
    # SECTION 6: DEEP LEARNING MODEL 1: GCN
    # ------------------------------------------------------------------
    story.append(Paragraph("6. Graph Convolutional Network (GCN)", h1_style))
    story.append(Paragraph("<b>Concept & Purpose:</b> GCN generalizes convolution from regular grid images to irregular graphs. It aggregates feature representations from 1-hop spatial neighbors using localized first-order approximations of spectral graph convolutions.", body_style))

    story.append(Paragraph("<b>Mathematical Formulation:</b>", h2_style))
    story.append(Paragraph("The GCN layer propagation rule is given by:<br/>"
                           "$$\mathbf{H}^{(l+1)} = \sigma \left( \tilde{\mathbf{D}}^{-\frac{1}{2}} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-\frac{1}{2}} \mathbf{H}^{(l)} \mathbf{W}^{(l)} \right)$$<br/>"
                           "Where:<br/>"
                           "• $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_N$ is the adjacency matrix with added self-loops.<br/>"
                           "• $\tilde{\mathbf{D}}_{ii} = \sum_j \tilde{\mathbf{A}}_{ij}$ is the diagonal degree matrix of $\tilde{\mathbf{A}}$.<br/>"
                           "• $\tilde{\mathbf{D}}^{-\frac{1}{2}} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-\frac{1}{2}}$ is the symmetric normalized adjacency matrix preventing numerical explosion.<br/>"
                           "• $\mathbf{W}^{(l)}$ is the layer weight matrix.<br/>"
                           "• $\sigma(\cdot)$ is the non-linear activation function (ReLU).", body_style))

    story.append(Paragraph("<b>Architecture Implemented in <code>gcn_model.py</code>:</b>", h2_style))
    story.append(Paragraph("• Input layer: 6 node features $\to$ 16 hidden units (ReLU activation).<br/>"
                           "• Output layer: 16 hidden units $\to$ 8-dimensional latent node embeddings.<br/>"
                           "• Self-supervised Training: Trained for 300 epochs using Adam ($\text{lr}=0.01$) to minimize MSE feature reconstruction loss.", body_style))

    # ------------------------------------------------------------------
    # SECTION 7: DEEP LEARNING MODEL 2: MIXHOP-GCN
    # ------------------------------------------------------------------
    story.append(Paragraph("7. MixHop-GCN", h1_style))
    story.append(Paragraph("<b>Why Used & How It Differs:</b> Standard GCN only aggregates immediate 1-hop neighbors per layer, requiring deep stacks to reach 2-hop or 3-hop neighbors (which leads to over-smoothing). <b>MixHop-GCN</b> explicitly mixes target feature representations across multiple hop distances ($0$-hop, $1$-hop, $2$-hop) in a single layer by concatenating powers of the normalized adjacency matrix.", body_style))

    story.append(Paragraph("<b>Mathematical Formulation:</b>", h2_style))
    story.append(Paragraph("$$\mathbf{H}^{(l+1)} = \sigma \left( \Big\|_{j \in P} \left( \tilde{\mathbf{D}}^{-\frac{1}{2}} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-\frac{1}{2}} \right)^j \mathbf{H}^{(l)} \mathbf{W}_j^{(l)} \right)$$<br/>"
                           "Where $P = \{0, 1, 2\}$ represents the set of adjacency powers mixed simultaneously, and $\|$ denotes vector concatenation.", body_style))

    story.append(Paragraph("<b>Architecture Implemented in <code>mixhop_model.py</code>:</b>", h2_style))
    story.append(Paragraph("• Mixes $\mathbf{A}^0\mathbf{X}$, $\mathbf{A}^1\mathbf{X}$, $\mathbf{A}^2\mathbf{X}$ concurrently.<br/>"
                           "• Projections: $6 \to 8$ units per hop power $\to$ concatenated 24-dim representation $\to$ projected to 8-dim latent embedding.", body_style))

    # ------------------------------------------------------------------
    # SECTION 8: DEEP LEARNING MODEL 3: VAST-GCN (REFERENCE)
    # ------------------------------------------------------------------
    story.append(Paragraph("8. VAST-GCN (Reference Architecture)", h1_style))
    story.append(Paragraph("<b>Actual Implementation in <code>vast_gcn_model.py</code>:</b> VAST-GCN integrates three distinct attention modules to process historical motion sequences alongside spatial graph topology.", body_style))

    story.append(Paragraph("<b>Three Structural Branches:</b>", h2_style))
    story.append(Paragraph("1. <i>Spatial GCN Branch:</i> Applies symmetric normalized graph convolution $\tilde{\mathbf{D}}^{-\frac{1}{2}} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-\frac{1}{2}} \mathbf{X}_{\text{cur}} \mathbf{W}_S$ over current snapshot positions.", bullet_style))
    story.append(Paragraph("2. <i>Temporal Multi-Head Attention Branch:</i> Computes multi-head self-attention over the sequence dimension $T=5$:<br/>"
                           "$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$", bullet_style))
    story.append(Paragraph("3. <i>Channel Attention Branch:</i> Applies an MLP squeeze-and-excitation block over feature dimension $F=6$:<br/>"
                           "$$\mathbf{s} = \sigma\left(\mathbf{W}_2 \cdot \text{ReLU}(\mathbf{W}_1 \cdot \text{Mean}(\mathbf{X}_{\text{seq}}))\right)$$", bullet_style))
    story.append(Paragraph("4. <i>Fusion:</i> Concatenates spatial, temporal, and channel representations and projects to an 8-dim latent node embedding.", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 9: OUR IMPROVED BASELINE: DANMF + ATTENTION
    # ------------------------------------------------------------------
    story.append(Paragraph("9. DANMF + Attention (Our Improved Baseline)", h1_style))
    story.append(Paragraph("<b>Full Form:</b> Deep Autoencoder Non-Negative Matrix Factorization with Kinematic Attention.", body_style))
    story.append(Paragraph("<b>Why Used & Conceptual Superiority:</b> Standard GCNs suffer from negative embeddings and purely topological partitioning. DANMF decomposes graph adjacency into hierarchical non-negative community membership factors ($\mathbf{A} \approx \mathbf{V}_1 \mathbf{V}_2 \dots \mathbf{H}_U$), while our <b>Kinematic Attention Module</b> modifies the reconstruction target based on speed alignment and directional orientation.", body_style))

    story.append(Paragraph("<b>Kinematic Pair-Wise Attention Target Matrix Formulation:</b>", h2_style))
    story.append(Paragraph("Instead of reconstructing raw binary adjacency $\mathbf{A}$, DANMF+Attention reconstructs a kinematic-weighted target matrix $\mathbf{S} \in \mathbb{R}^{N \times N}$:<br/>"
                           "$$S_{ij} = A_{ij} \cdot \exp \left( -\alpha |v_i - v_j| - \beta \big(1 - \cos(\theta_i - \theta_j)\big) \right)$$<br/>"
                           "Where $|v_i - v_j|$ penalizes speed differences and $(1 - \cos(\theta_i - \theta_j))$ penalizes directional divergence.", body_style))

    story.append(Paragraph("<b>Architecture Implemented in <code>danmf_model.py</code>:</b>", h2_style))
    story.append(Paragraph("• Encoder: 2-layer Autoencoder ($N \to 64 \to 32 \to 8$) with non-negative Sigmoid activations.<br/>"
                           "• Decoder: Reconstructs target matrix $\mathbf{S}' = \text{Sigmoid}(\mathbf{H} \mathbf{H}^T)$.<br/>"
                           "• Loss Function: $\mathcal{L} = \|\mathbf{S} - \mathbf{S}'\|_F^2 + \lambda \|\mathbf{H}\|_1$.", body_style))

    # ------------------------------------------------------------------
    # SECTION 10: SPATIAL CLUSTERING (K-MEANS)
    # ------------------------------------------------------------------
    story.append(Paragraph("10. Spatial Clustering (K-Means)", h1_style))
    story.append(Paragraph("<b>Why K-Means is Used:</b> K-Means provides deterministic, computationally efficient spatial partitioning of continuous 8-dimensional latent node embeddings into $k$ clusters by minimizing intra-cluster variance.", body_style))

    story.append(Paragraph("<b>Mathematical Formulation:</b>", h2_style))
    story.append(Paragraph("$$\arg\min_{\mathbf{S}} \sum_{i=1}^k \sum_{\mathbf{z} \in S_i} \|\mathbf{z} - \boldsymbol{\mu}_i\|^2$$<br/>"
                           "Where $\boldsymbol{\mu}_i$ is the mean centroid of cluster $S_i$. In our benchmark, $k=4$ clusters is selected.", body_style))

    # ------------------------------------------------------------------
    # SECTION 11: BASELINE CLUSTER HEAD SELECTION & TRADITIONAL BASELINES
    # ------------------------------------------------------------------
    story.append(Paragraph("11. Cluster Head Selection & Traditional Baselines", h1_style))
    story.append(Paragraph("<b>Degree Centrality Baseline (Used in VAST-GCN & GCN):</b>", h2_style))
    story.append(Paragraph("Selects the vehicle within cluster $c$ having the highest total and intra-cluster connections:<br/>"
                           "$$\text{Score}_i = 1000 \cdot d_{\text{intra}, i} + d_{\text{total}, i}$$<br/>"
                           "<i>Drawback:</i> High-degree nodes at intersections quickly move out of range, causing frequent CH failure.", body_style))

    story.append(Paragraph("<b>Traditional Non-ML Baselines Implemented in <code>traditional_baselines.py</code>:</b>", h2_style))
    story.append(Paragraph("1. <i>Lowest-ID (LBC):</i> Elects node with minimum ID in 1-hop neighborhood: $\text{CH}_i = \min_{j \in N_i \cup \{i\}} \text{ID}_j$.", bullet_style))
    story.append(Paragraph("2. <i>MOBIC:</i> Elects node with minimum relative speed variance: $M_i = \frac{1}{|N_i|} \sum_{j \in N_i} |v_i - v_j|$.", bullet_style))
    story.append(Paragraph("3. <i>WCA (Weighted Clustering Algorithm):</i> Elects node minimizing weighted multi-factor metric: $W_i = w_1 |\Delta d_i| + w_2 D_i + w_3 M_i$.", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 12: PROPOSED MAL-ACH ALGORITHM
    # ------------------------------------------------------------------
    story.append(Paragraph("12. Proposed MAL-ACH Algorithm", h1_style))
    story.append(Paragraph("<b>Full Form:</b> Mobility-Aware Link-Stability Adaptive Cluster Head Selection.", body_style))
    story.append(Paragraph("<b>Exact Scoring Formula Implemented in <code>mobility_ch_selection.py</code>:</b><br/>"
                           "$$\text{Score}_i = 0.35 \cdot \text{LET}_i + 0.25 \cdot \text{Conn}_i + 0.20 \cdot \text{DANMF}_i + 0.10 \cdot \text{Cent}_i + 0.10 \cdot \text{Life}_i$$", body_style))

    story.append(Paragraph("<b>1. Kinematic Link Expiration Time (LET):</b>", h2_style))
    story.append(Paragraph("Predicts exact duration (in seconds) that vehicle $i$ and vehicle $j$ will remain within communication range $R_c = 100\text{m}$ under 2D linear kinematics:<br/>"
                           "$$\text{LET}_{ij} = \frac{-(ab + cd) + \sqrt{(a^2 + c^2)R_c^2 - (ad - bc)^2}}{a^2 + c^2}$$<br/>"
                           "Where $a = v_i \cos\theta_i - v_j \cos\theta_j$, $b = x_i - x_j$, $c = v_i \sin\theta_i - v_j \sin\theta_j$, $d = y_i - y_j$.<br/>"
                           "Mean cluster LET is normalized as $\text{LET}_i = \frac{1}{|C_k|-1} \sum_{j \in C_k} \frac{\text{LET}_{ij}}{\text{max\_let}}$.", body_style))

    story.append(Paragraph("<b>2. Adaptive Hysteresis & Safety Protocol:</b>", h2_style))
    story.append(Paragraph("To prevent ping-pong CH re-elections, incumbent CH $h_{\text{prev}}$ is retained unless a challenger node $h_{\text{new}}$ exceeds its score by an adaptive hysteresis margin $\Delta_h$:<br/>"
                           "$$\text{Score}(h_{\text{new}}) > \text{Score}(h_{\text{prev}}) + \Delta_h$$<br/>"
                           "Where $\Delta_h = 0.18$ during stable mobility ($\sigma_v \le 2.0\text{ m/s}$) and $\Delta_h = 0.08$ during rapid velocity changes. Safety constraints enforce a minimum 80% intra-cluster member reachability constraint.", body_style))

    # ------------------------------------------------------------------
    # SECTION 13: COMPLETE EXPERIMENTAL SETUP
    # ------------------------------------------------------------------
    story.append(Paragraph("13. Complete Experimental Setup", h1_style))
    story.append(Paragraph("• <b>Hardware / Execution Environment:</b> Python 3.13, PyTorch 2.6+, PyTorch Geometric, NVIDIA GPU acceleration, SUMO 1.20+.", bullet_style))
    story.append(Paragraph("• <b>Training Parameters:</b> Adam optimizer, learning rate $\text{lr}=0.01$, 300 training epochs per scenario.", bullet_style))
    story.append(Paragraph("• <b>Multi-Seed Ablation Suite:</b> Evaluated across 5 random seeds ($42, 123, 456, 789, 1024$).", bullet_style))
    story.append(Paragraph("• <b>Zero-Shot Cross-Scenario Transfer:</b> Models trained on `100_10` evaluated without fine-tuning on `100_25` (unseen speed) and `500_10` (unseen density).", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 14: EVALUATION METRICS DEFINITION
    # ------------------------------------------------------------------
    story.append(Paragraph("14. Evaluation Metrics & Definitions", h1_style))
    story.append(Paragraph("1. <b>Silhouette Score ($S$)</b> $\in [-1, 1]$: Measures cluster separation. $S = (b-a)/\max(a,b)$. Higher is better.", bullet_style))
    story.append(Paragraph("2. <b>Davies-Bouldin Index ($DB$)</b>: Measures cluster compactness vs separation. Lower is better.", bullet_style))
    story.append(Paragraph("3. <b>Modularity ($Q$)</b> $\in [-0.5, 1.0]$: Measures graph partition quality relative to a random graph null model. Higher is better.", bullet_style))
    story.append(Paragraph("4. <b>CH Change Rate ($\text{CHCR}$)</b>: Average CH re-elections per cluster per timestep ($\text{CHCR} = \frac{\text{Re-elections}}{k(T-1)}$). Lower is better.", bullet_style))
    story.append(Paragraph("5. <b>Average CH Lifetime ($s$)</b>: Mean duration (in seconds) a vehicle retains CH leadership. Higher is better.", bullet_style))
    story.append(Paragraph("6. <b>Dynamic Cluster Stability (%)</b>: Percentage of vehicle pairs maintaining identical cluster assignments across sliding timesteps. Higher is better.", bullet_style))
    story.append(Paragraph("7. <b>Network Communication Delay ($\mu s$)</b>: Average end-to-end V2V latency ($\text{delay} = \text{propagation} + (\text{hops}-1) \times 85.33 \mu s$). Lower is better.", bullet_style))
    story.append(Paragraph("8. <b>Throughput (Kbps)</b>: Effective packet delivery rate per vehicle flow. Nominal delivery = $7.17 \text{ Kbps}$. Higher is better.", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 15: ACTUAL EXPERIMENTAL RESULTS TABLES
    # ------------------------------------------------------------------
    story.append(Paragraph("15. Actual Experimental Results (From Repository)", h1_style))
    story.append(Paragraph("Below are the actual empirical results extracted directly from <code>results/consolidated_comparison.csv</code>:", body_style))

    # Table 1: Static Clustering Metrics (k=4)
    story.append(Paragraph("<b>Table 1: Static Graph Clustering Metrics ($k=4$)</b>", h2_style))
    tbl1_data = [
        [Paragraph("<b>Scenario</b>", tbl_header_style), Paragraph("<b>Model</b>", tbl_header_style), Paragraph("<b>Modularity (Q)</b>", tbl_header_style), Paragraph("<b>Silhouette (S)</b>", tbl_header_style), Paragraph("<b>Davies-Bouldin (DB)</b>", tbl_header_style), Paragraph("<b>Density (D)</b>", tbl_header_style)]
    ]
    if not df_all.empty:
        df_k4 = df_all[df_all['Category'] == 'Static Clustering (k=4)']
        for _, r in df_k4.iterrows():
            tbl1_data.append([
                Paragraph(str(r['Scenario']), tbl_cell_center),
                Paragraph(str(r['Model_Or_Method']), tbl_cell_style),
                Paragraph(f"{r['Modularity_Q']:.4f}", tbl_cell_center),
                Paragraph(f"{r['Silhouette_S']:.4f}", tbl_cell_center),
                Paragraph(f"{r['Davies_Bouldin_DB']:.4f}", tbl_cell_center),
                Paragraph(f"{r['Cluster_Density_D']:.4f}", tbl_cell_center)
            ])
    t1 = Table(tbl1_data, colWidths=[70, 110, 90, 90, 90, 90])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t1)
    story.append(Spacer(1, 10))

    # Table 2: Multi-Timestep Temporal CH Evaluation Metrics
    story.append(Paragraph("<b>Table 2: Multi-Timestep Temporal CH Evaluation Metrics</b>", h2_style))
    tbl2_data = [
        [Paragraph("<b>Scenario</b>", tbl_header_style), Paragraph("<b>Model / Scheme</b>", tbl_header_style), Paragraph("<b>CHCR (step<sup>-1</sup>)</b>", tbl_header_style), Paragraph("<b>Lifetime (s)</b>", tbl_header_style), Paragraph("<b>Delay (&mu;s)</b>", tbl_header_style), Paragraph("<b>Throughput (Kbps)</b>", tbl_header_style)]
    ]
    if not df_all.empty:
        df_temp = df_all[df_all['Category'] == 'Multi-Timestep Temporal CH Evaluation']
        for _, r in df_temp.iterrows():
            tbl2_data.append([
                Paragraph(str(r['Scenario']), tbl_cell_center),
                Paragraph(str(r['Model_Or_Method']), tbl_cell_style),
                Paragraph(f"{r['CHCR']:.4f}", tbl_cell_center),
                Paragraph(f"{r['CH_Lifetime_s']:.2f}s", tbl_cell_center),
                Paragraph(f"{r['Comm_Delay_us']:.2f} &mu;s", tbl_cell_center),
                Paragraph(f"{r['Throughput_Kbps']:.2f} Kbps", tbl_cell_center)
            ])
    t2 = Table(tbl2_data, colWidths=[70, 140, 85, 80, 80, 85])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t2)
    story.append(Spacer(1, 10))

    # Table 3: Traditional Non-ML Baselines
    story.append(Paragraph("<b>Table 3: Traditional Non-ML Baselines (Standardized Units)</b>", h2_style))
    tbl3_data = [
        [Paragraph("<b>Scenario</b>", tbl_header_style), Paragraph("<b>Baseline Method</b>", tbl_header_style), Paragraph("<b>CHCR (step<sup>-1</sup>)</b>", tbl_header_style), Paragraph("<b>Lifetime (s)</b>", tbl_header_style), Paragraph("<b>Delay (&mu;s)</b>", tbl_header_style), Paragraph("<b>Throughput (Kbps)</b>", tbl_header_style)]
    ]
    if not df_all.empty:
        df_base = df_all[df_all['Category'] == 'Traditional Non-ML Baselines']
        for _, r in df_base.iterrows():
            tbl3_data.append([
                Paragraph(str(r['Scenario']), tbl_cell_center),
                Paragraph(str(r['Model_Or_Method']), tbl_cell_style),
                Paragraph(f"{r['CHCR']:.4f}", tbl_cell_center),
                Paragraph(f"{r['CH_Lifetime_s']:.2f}s", tbl_cell_center),
                Paragraph(f"{r['Comm_Delay_us']:.2f} &mu;s", tbl_cell_center),
                Paragraph(f"{r['Throughput_Kbps']:.2f} Kbps", tbl_cell_center)
            ])
    t3 = Table(tbl3_data, colWidths=[70, 140, 85, 80, 80, 85])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t3)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # SECTION 16: SCIENTIFICALLY HONEST RESULT INTERPRETATION
    # ------------------------------------------------------------------
    story.append(Paragraph("16. Scientifically Honest Result Interpretation", h1_style))
    story.append(Paragraph("<b>Where DANMF+Attention Performs Superiorly:</b>", h2_style))
    story.append(Paragraph("DANMF+Attention achieves the highest Silhouette Score ($0.56 - 0.69$) and lowest Davies-Bouldin Index ($0.32 - 0.54$) across all scenarios. This proves that decomposing adjacency into non-negative community factors while weighting velocity vectors produces well-separated node representations.", body_style))

    story.append(Paragraph("<b>Where GCN and VAST-GCN Perform Superiorly:</b>", h2_style))
    story.append(Paragraph("GCN and VAST-GCN achieve higher graph modularity ($Q \approx 0.55 - 0.67$) in dense networks (`100_10`, `500_10`). GCN convolutions operate purely on graph topology, optimizing geometric edge cuts.", body_style))

    story.append(Paragraph("<b>Where Proposed MAL-ACH Improves Metrics:</b>", h2_style))
    story.append(Paragraph("MAL-ACH consistently reduces V2V communication delay across all four scenarios (reaching a minimum of <b>$49.92 \mu s$</b> in `500_10`).", body_style))

    story.append(Paragraph("<b>Trade-offs & Sparse Graph Behavior:</b>", h2_style))
    story.append(Paragraph("• <i>High Mobility Trade-off (`100_25`):</i> At $25\text{ m/s}$ (90 km/h), MAL-ACH exhibits higher $\text{CHCR} = 3.21$ than static degree selection ($1.50$). MAL-ACH forces re-elections to prevent link drops when predicted LET decays rapidly.", bullet_style))
    story.append(Paragraph("• <i>Sparse Graph Behavior (`1000_10`):</i> The peak density snapshot in `1000_10` contains 34 active vehicles with 20 isolated nodes. In graph theory, partitioning sparse graphs with 20 isolated nodes yields mathematically negative Modularity ($Q < 0$).", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 17: LIMITATIONS
    # ------------------------------------------------------------------
    story.append(Paragraph("17. Project Limitations", h1_style))
    story.append(Paragraph("1. <b>Implementation Limitations:</b> Graph construction assumes a fixed omnidirectional communication range ($R_c = 100\text{m}$) without modeling multipath fading, shadowing, or building obstacles.", bullet_style))
    story.append(Paragraph("2. <b>Experimental Limitations:</b> K-Means clustering is evaluated with fixed $k=4$; adaptive dynamic cluster sizing based on density is not implemented.", bullet_style))
    story.append(Paragraph("3. <b>Dataset Limitations:</b> The SUMO FCD trace for `1000_10` captures 34 concurrent vehicles within the selected spatial ROI window.", bullet_style))

    # ------------------------------------------------------------------
    # SECTION 18: COMPLETE CODEBASE MAP
    # ------------------------------------------------------------------
    story.append(Paragraph("18. Complete Codebase Map", h1_style))
    story.append(Paragraph("Below is the function map for every core script in the repository:", body_style))

    codebase_map_data = [
        [Paragraph("<b>Script File</b>", tbl_header_style), Paragraph("<b>Primary Functionality</b>", tbl_header_style), Paragraph("<b>Inputs</b>", tbl_header_style), Paragraph("<b>Outputs</b>", tbl_header_style)],
        [Paragraph("<code>main.py</code>", tbl_cell_style), Paragraph("Pipeline orchestrator for all stages", tbl_cell_style), Paragraph("CLI args (`--stage`, `--scenario`)", tbl_cell_style), Paragraph("Executes full pipeline & copies results", tbl_cell_style)],
        [Paragraph("<code>create_adjacency.py</code>", tbl_cell_style), Paragraph("Generates distance & adjacency matrices", tbl_cell_style), Paragraph("`dataset/<scenario>.csv`", tbl_cell_style), Paragraph("`dataset/adjacency_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>create_features.py</code>", tbl_cell_style), Paragraph("Extracts normalized vehicle feature matrix", tbl_cell_style), Paragraph("`dataset/<scenario>.csv`", tbl_cell_style), Paragraph("`dataset/features_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>create_pyg_graph.py</code>", tbl_cell_style), Paragraph("Constructs PyTorch Geometric graph object", tbl_cell_style), Paragraph("Adjacency & Features CSVs", tbl_cell_style), Paragraph("`dataset/pyg_graph_<scenario>.pt`", tbl_cell_style)],
        [Paragraph("<code>dataset_temporal.py</code>", tbl_cell_style), Paragraph("Loads 3D temporal sequence tensor [N, T, F]", tbl_cell_style), Paragraph("Scenario CSV", tbl_cell_style), Paragraph("Sequence tensor, adjacency, PyG data", tbl_cell_style)],
        [Paragraph("<code>gcn_model.py</code>", tbl_cell_style), Paragraph("Defines 2-layer Graph Convolutional Network", tbl_cell_style), Paragraph("Node features & Edge index", tbl_cell_style), Paragraph("8-dim latent embeddings & recon loss", tbl_cell_style)],
        [Paragraph("<code>mixhop_model.py</code>", tbl_cell_style), Paragraph("Defines multi-hop MixHop-GCN architecture", tbl_cell_style), Paragraph("Features & Adjacency powers", tbl_cell_style), Paragraph("8-dim multi-hop embeddings", tbl_cell_style)],
        [Paragraph("<code>vast_gcn_model.py</code>", tbl_cell_style), Paragraph("Defines 3-branch spatial-temporal VAST-GCN", tbl_cell_style), Paragraph("3D sequence tensor & Adjacency", tbl_cell_style), Paragraph("8-dim fused latent embeddings", tbl_cell_style)],
        [Paragraph("<code>danmf_model.py</code>", tbl_cell_style), Paragraph("Defines Autoencoder NMF + Kinematic Attn", tbl_cell_style), Paragraph("Sequence, Adjacency, Raw features", tbl_cell_style), Paragraph("Non-negative 8-dim community embeddings", tbl_cell_style)],
        [Paragraph("<code>train_models.py</code>", tbl_cell_style), Paragraph("Trains GCN, MixHop-GCN, VAST-GCN", tbl_cell_style), Paragraph("PyG graphs & Sequence data", tbl_cell_style), Paragraph("Checkpoints `gcn_*.pth`, `vast_gcn_*.pth`", tbl_cell_style)],
        [Paragraph("<code>train_danmf.py</code>", tbl_cell_style), Paragraph("Trains DANMF+Attention model", tbl_cell_style), Paragraph("Temporal data & Adjacency", tbl_cell_style), Paragraph("Checkpoints `danmf_*.pth`", tbl_cell_style)],
        [Paragraph("<code>generate_embeddings_all.py</code>", tbl_cell_style), Paragraph("Extracts latent embeddings for 4 models", tbl_cell_style), Paragraph("Checkpoints & Input graphs", tbl_cell_style), Paragraph("`dataset/embeddings_*_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>compare_clustering.py</code>", tbl_cell_style), Paragraph("Runs K-Means clustering across k in [2..6]", tbl_cell_style), Paragraph("Latent Embeddings CSVs", tbl_cell_style), Paragraph("`all_models_clustering_comparison.csv`", tbl_cell_style)],
        [Paragraph("<code>mobility_ch_selection.py</code>", tbl_cell_style), Paragraph("Implements Proposed MAL-ACH algorithm", tbl_cell_style), Paragraph("Clusters, Features, Adjacency", tbl_cell_style), Paragraph("`cluster_heads_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>temporal_ch_evaluation.py</code>", tbl_cell_style), Paragraph("Multi-timestep CH stability evaluation", tbl_cell_style), Paragraph("Embeddings & Dynamic FCD", tbl_cell_style), Paragraph("`temporal_ch_stability_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>dynamic_cluster_stability.py</code>", tbl_cell_style), Paragraph("Sliding-window dynamic cluster stability", tbl_cell_style), Paragraph("Models & Dynamic FCD", tbl_cell_style), Paragraph("`dynamic_temporal_stability.csv`", tbl_cell_style)],
        [Paragraph("<code>run_ablation.py</code>", tbl_cell_style), Paragraph("Executes 5-seed multi-component ablations", tbl_cell_style), Paragraph("Temporal dataset & Seed list", tbl_cell_style), Paragraph("`dataset/ablation/*_ablation_*.csv`", tbl_cell_style)],
        [Paragraph("<code>traditional_baselines.py</code>", tbl_cell_style), Paragraph("Benchmarks Lowest-ID, MOBIC, WCA", tbl_cell_style), Paragraph("Dynamic SUMO FCD traces", tbl_cell_style), Paragraph("`dataset/baselines/traditional_*.csv`", tbl_cell_style)],
        [Paragraph("<code>generate_plots.py</code>", tbl_cell_style), Paragraph("Generates 7 publication PNG figures", tbl_cell_style), Paragraph("Metric CSVs", tbl_cell_style), Paragraph("PNG figures in `results/<scenario>/plots/`", tbl_cell_style)]
    ]

    t_code = Table(codebase_map_data, colWidths=[110, 160, 130, 140])
    t_code.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_code)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # SECTION 19: 2-MINUTE PRESENTATION SCRIPT
    # ------------------------------------------------------------------
    story.append(Paragraph("19. 2-Minute Presentation Script", h1_style))
    script_2min = """
    "Good morning Respected Panel Members. My major project addresses the critical challenge of high mobility and topology instability in Vehicular Ad-Hoc Networks (VANETs).<br/><br/>
    Conventional VANET clustering schemes suffer from frequent Cluster Head failures, high re-election rates, and elevated packet transmission delays. To overcome these limitations, we propose a novel two-stage framework: <b>DANMF+Attention for Deep Graph Representation Learning</b> paired with <b>MAL-ACH for Mobility-Aware Cluster Head Selection</b>.<br/><br/>
    First, our DANMF+Attention model combines Deep Non-Negative Matrix Factorization with a pairwise Kinematic Attention mechanism that weights vehicle speed differences and heading angles. On SUMO mobility traces, DANMF+Attention achieves a <b>Silhouette Score of 0.56 to 0.69</b>, representing a 2.5x improvement over standard GCN and VAST-GCN.<br/><br/>
    Second, our proposed MAL-ACH algorithm computes exact 2D kinematic Link Expiration Time (LET) combined with adaptive hysteresis. Across realistic SUMO urban and highway traces, MAL-ACH reduces end-to-end V2V communication delay down to <b>49.92 microseconds</b> and extends Cluster Head lifetime up to <b>8.57 seconds</b>, outperforming traditional baselines like MOBIC and WCA by over 3x.<br/><br/>
    In conclusion, our framework delivers stable, low-latency vehicular communication. Thank you."
    """
    story.append(Paragraph(script_2min, callout_style))
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # SECTION 20: 5-MINUTE DETAILED REVIEW SCRIPT
    # ------------------------------------------------------------------
    story.append(Paragraph("20. 5-Minute Detailed Review Script", h1_style))
    script_5min = """
    "Respected Examiners, I present our major research project titled 'Graph Neural Network-Based Clustering and Mobility-Aware Cluster Head Selection in VANETs'.<br/><br/>
    <b>1. Background & Problem:</b> In VANETs, vehicles move at velocities up to 90 km/h. Unstructured broadcast routing leads to severe wireless congestion. Clustering organizes vehicles into virtual groups managed by Cluster Heads. However, existing methods like Lowest-ID or standard GCNs use static degree centrality for CH selection. Boundary hub nodes quickly move apart, causing re-election rates exceeding 2.0 per step.<br/><br/>
    <b>2. Methodology:</b> We constructed realistic urban and highway scenarios in SUMO across 100, 500, and 1000 vehicles. We extract 6 physical features per vehicle. Our framework consists of two core contributions:<br/>
    • <i>DANMF+Attention:</i> Integrates multi-layer matrix factorization with a kinematic attention matrix target $S_{ij} = A_{ij} \exp(-\alpha |v_i - v_j| - \beta(1-\cos\Delta\theta))$. This forces feature representations to cluster vehicles moving at similar speeds.<br/>
    • <i>MAL-ACH CH Selection:</i> Evaluates a composite score combining predicted Link Expiration Time (LET), connectivity, community factors, and adaptive hysteresis ($\Delta_h = 0.18$).<br/><br/>
    <b>3. Empirical Findings:</b><br/>
    • <i>Clustering Quality:</i> DANMF+Attention achieves a Silhouette Score of 0.5983 and Davies-Bouldin Index of 0.4817, significantly outperforming VAST-GCN (0.2622) and GCN (0.2700).<br/>
    • <i>Network Latency:</i> MAL-ACH achieves an end-to-end delay of 49.92 microseconds in dense 500-vehicle traffic, outperforming Degree Centrality (61.07 microseconds).<br/>
    • <i>Stability:</i> In multi-seed ablation, MAL-ACH achieves a CH lifetime of 8.57 seconds compared to MOBIC (2.05 seconds) and WCA (2.40 seconds).<br/><br/>
    <b>4. Scientifically Honest Observations:</b> At high speeds (25 m/s), MAL-ACH experiences higher re-elections because it actively replaces CHs whose predicted LET drops below threshold, sacrificing reelection frequency to preserve low latency. Furthermore, in sparse 1000-vehicle networks with isolated nodes, modularity becomes negative due to graph theory properties of sparse graphs.<br/><br/>
    Thank you, I am open to your questions."
    """
    story.append(Paragraph(script_5min, callout_style))
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # SECTION 21: VIVA PREPARATION (20 COMPREHENSIVE Q&A)
    # ------------------------------------------------------------------
    story.append(Paragraph("21. Viva Defense Preparation (20 Key Q&A)", h1_style))
    
    viva_qa = [
        ("Q1: What is VANET and how does it differ from MANET?",
         "VANET (Vehicular Ad-Hoc Network) is a subclass of MANET where nodes are high-speed vehicles moving along constrained road topologies. Unlike MANETs, VANETs have predictable road geometry, higher speeds (10-25 m/s), dynamic network fragmentation, and abundant onboard power."),
        ("Q2: Why is clustering necessary in VANETs?",
         "Without clustering, flat broadcast routing creates packet collision storms and network flooding. Clustering partitions vehicles into localized geographic groups, delegating packet forwarding to Cluster Heads (CHs) to reduce routing overhead."),
        ("Q3: What is the main drawback of standard GCN in VANETs?",
         "Standard GCN performs spatial convolution purely over 1-hop adjacency edges. It ignores velocity vectors and heading angles, grouping nearby vehicles even if they are moving in opposite directions or at drastically different speeds."),
        ("Q4: Why did you use MixHop-GCN in your benchmark?",
         "MixHop-GCN mixes 0-hop, 1-hop, and 2-hop adjacency powers ([A^0X, A^1X, A^2X]) in a single layer. We included it to test whether multi-hop spatial topology aggregation alone could rival kinematic attention."),
        ("Q5: What is VAST-GCN and what are its components?",
         "VAST-GCN (Velocity & Spatial-Temporal GCN, IJNDC 2025) is a 3-branch model incorporating Spatial GCN, Temporal Multi-Head Attention, and Channel Attention over a 5-step historical motion sequence."),
        ("Q6: Why is DANMF+Attention your improved baseline?",
         "DANMF decomposes graph adjacency into non-negative community factors. Our Kinematic Attention Module modifies the target matrix S_ij based on speed difference and angle alignment, ensuring node embeddings capture velocity homogeneity."),
        ("Q7: What is Link Expiration Time (LET) and how is it calculated?",
         "LET predicts the exact time (in seconds) two vehicles will remain within communication range R_c=100m using 2D kinematics: LET = [-(ab+cd) + sqrt((a^2+c^2)R_c^2 - (ad-bc)^2)] / (a^2+c^2)."),
        ("Q8: How does MAL-ACH select a Cluster Head?",
         "MAL-ACH evaluates a composite score: Score = 0.35(LET) + 0.25(Conn) + 0.20(DANMF) + 0.10(Cent) + 0.10(Life). Candidate CHs must satisfy an 80% reachability constraint and exceed the incumbent CH score by hysteresis margin Delta_h=0.18."),
        ("Q9: What is adaptive hysteresis in MAL-ACH?",
         "Adaptive hysteresis requires a challenger node to exceed the incumbent CH score by Delta_h=0.18 during stable mobility or Delta_h=0.08 during rapid velocity variance. This prevents ping-pong CH re-elections."),
        ("Q10: Why is K-Means used for clustering after deep embedding extraction?",
         "Deep models (DANMF, GCN) extract continuous 8-dimensional latent node embeddings. K-Means provides deterministic spatial partitioning of these latent vectors into k=4 clusters."),
        ("Q11: Why does DANMF+Attention achieve higher Silhouette Score than GCN?",
         "DANMF+Attention uses kinematic attention target matrix S_ij, forcing latent embeddings of vehicles moving at similar speeds and directions to cluster tightly, resulting in high Silhouette scores (S=0.5983 vs GCN S=0.2700)."),
        ("Q12: Why does GCN achieve higher Modularity than DANMF in dense networks?",
         "GCN optimizes purely over binary graph adjacency edges, maximizing topological community cuts. DANMF trades pure topological modularity for velocity homogeneity."),
        ("Q13: Why does Modularity become negative in scenario 1000_10?",
         "In 1000_10, the peak density snapshot has 34 active vehicles with 20 isolated nodes (mean degree 0.41). In graph theory, partitioning sparse graphs with isolated nodes yields negative Newman-Girvan Modularity (Q < 0)."),
        ("Q14: Why does MAL-ACH experience higher CHCR in scenario 100_25?",
         "At 25 m/s (90 km/h), vehicle positions change rapidly. MAL-ACH actively forces re-elections when predicted LET decays to prevent link drops, sacrificing election frequency to maintain low latency."),
        ("Q15: How were SUMO datasets preprocessed?",
         "SUMO FCD XML files were exported to scenario CSVs. Pairwise Euclidean distances were thresholded at R_c=100m to generate adjacency_*.csv and 6-feature matrices features_*.csv."),
        ("Q16: What hardware and PyTorch setup was used?",
         "Python 3.13, PyTorch 2.6+, PyTorch Geometric, trained for 300 epochs per scenario using Adam optimizer (lr=0.01)."),
        ("Q17: What traditional baselines were implemented?",
         "Lowest-ID (LBC), MOBIC (relative speed variance), and WCA (Weighted Clustering Algorithm)."),
        ("Q18: What is the difference between V2V communication delay in us vs ms?",
         "Physical DSRC 512-bit packet transmission delay at 6 Mbps is 85.33 microseconds (us). Propagation delay is < 0.33 us per 100m. Total V2V delay is 49.92 to 86.89 us."),
        ("Q19: What are the main limitations of your project?",
         "Omnidirectional 100m range without multipath fading modeling, fixed k=4 clustering, and sparse 34-vehicle window in 1000_10 trace."),
        ("Q20: What is the core novelty of your work?",
         "Combining Deep Non-Negative Matrix Factorization with Kinematic Pairwise Self-Attention (DANMF+Attn) and formulating MAL-ACH with exact kinematic LET and adaptive hysteresis.")
    ]

    for q, a in viva_qa:
        story.append(Paragraph(f"<b>{q}</b>", h3_style))
        story.append(Paragraph(a, body_style))
        story.append(Spacer(1, 2))

    # ------------------------------------------------------------------
    # SECTION 22: FINAL QUICK REVISION SHEET
    # ------------------------------------------------------------------
    story.append(Spacer(1, 10))
    story.append(Paragraph("22. Final Quick Revision Sheet", h1_style))
    
    rev_text = """
    <b>KEY DEFINITIONS & FULL FORMS:</b><br/>
    • <b>VANET:</b> Vehicular Ad-Hoc Network | <b>OBU:</b> On-Board Unit | <b>RSU:</b> Road-Side Unit | <b>V2V:</b> Vehicle-to-Vehicle (5.9 GHz DSRC / C-V2X)<br/>
    • <b>GCN:</b> Graph Convolutional Network | <b>VAST-GCN:</b> Velocity & Spatial-Temporal GCN (IJNDC 2025)<br/>
    • <b>DANMF+Attn:</b> Deep Autoencoder Non-Negative Matrix Factorization with Kinematic Pairwise Self-Attention<br/>
    • <b>MAL-ACH:</b> Mobility-Aware Link-Stability Adaptive Cluster Head Selection<br/>
    • <b>LET:</b> Link Expiration Time (Predicted duration in seconds two vehicles remain within R_c=100m)<br/>
    • <b>CHCR:</b> Cluster Head Change Rate (Re-elections per cluster per step) | <b>S:</b> Silhouette Score | <b>DB:</b> Davies-Bouldin Index | <b>Q:</b> Modularity<br/><br/>
    
    <b>KEY MATHEMATICAL EQUATIONS:</b><br/>
    1. <i>GCN Propagation:</i> $\mathbf{H}^{(l+1)} = \sigma(\tilde{\mathbf{D}}^{-\frac{1}{2}}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-\frac{1}{2}}\mathbf{H}^{(l)}\mathbf{W}^{(l)})$<br/>
    2. <i>DANMF Target Matrix:</i> $S_{ij} = A_{ij} \exp(-\alpha |v_i - v_j| - \beta(1-\cos(\theta_i-\theta_j)))$<br/>
    3. <i>Kinematic LET:</i> $\text{LET}_{ij} = [-(ab+cd) + \sqrt{(a^2+c^2)R_c^2 - (ad-bc)^2}] / (a^2+c^2)$<br/>
    4. <i>MAL-ACH Score:</i> $\text{Score}_i = 0.35\text{LET} + 0.25\text{Conn} + 0.20\text{DANMF} + 0.10\text{Cent} + 0.10\text{Life}$<br/>
    5. <i>Hysteresis Protocol:</i> $\text{Score}(h_{\text{new}}) > \text{Score}(h_{\text{prev}}) + \Delta_h$ ($\Delta_h = 0.18$)<br/><br/>

    <b>KEY NUMERICAL RESULTS SUMMARY:</b><br/>
    • <i>Clustering Quality:</i> DANMF+Attn achieves <b>Silhouette S = 0.5983</b> (vs GCN 0.2700) and <b>Davies-Bouldin DB = 0.4817</b> (vs GCN 1.2406).<br/>
    • <i>Network Latency:</i> Proposed MAL-ACH achieves minimum end-to-end V2V delay of <b>49.92 &mu;s</b> in 500_10.<br/>
    • <i>CH Stability:</i> MAL-ACH extends CH lifetime to <b>8.57s</b> (vs MOBIC 2.05s, WCA 2.40s) in multi-seed ablation.<br/>
    • <i>Dynamic Stability:</i> DANMF+Attn achieves <b>99.16% stability</b> across sliding windows in 1000_10.
    """
    story.append(Paragraph(rev_text, callout_style))

    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully built: {pdf_filename}")

if __name__ == "__main__":
    build_vanet_pdf()
