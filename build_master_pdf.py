import os
import sys
import pandas as pd

import reportlab
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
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
            return  # Cover page

        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#334155"))

        # Running Header
        self.drawString(36, 756, "VANET Major Project — Complete Master Study & Defense Guide")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 750, 576, 750)

        # Running Footer
        self.line(36, 45, 576, 45)
        self.setFont("Helvetica", 8)
        self.drawString(36, 32, "Confidential Master Study Document | Department of Computer Science & Engineering")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(576, 32, page_str)
        self.restoreState()


def build_master_guide_pdf():
    pdf_filename = "Complete_VANET_Master_Study_Guide.pdf"
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=letter,
        leftMargin=36,   # 0.5 in
        rightMargin=36,
        topMargin=54,    # 0.75 in
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Color Palette
    c_primary = colors.HexColor("#1E3A8A")   # Deep Navy
    c_secondary = colors.HexColor("#2563EB") # Royal Blue
    c_accent = colors.HexColor("#0D9488")    # Teal
    c_dark = colors.HexColor("#1F2937")      # Slate Dark Text
    c_bg_light = colors.HexColor("#F8FAFC")  # Light Gray BG

    title_style = ParagraphStyle(
        'MasterCoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=c_primary,
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        'MasterCoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=c_secondary,
        spaceAfter=18
    )

    part_style = ParagraphStyle(
        'PartHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=17,
        textColor=colors.HexColor("#93C5FD"),
        backColor=c_primary,
        borderPadding=6,
        spaceBefore=16,
        spaceAfter=10,
        keepWithNext=True
    )

    h1_style = ParagraphStyle(
        'H1_Master',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=15,
        textColor=c_primary,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'H2_Master',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=13.5,
        textColor=c_secondary,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    h3_style = ParagraphStyle(
        'H3_Master',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=12.5,
        textColor=c_accent,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Master',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12.5,
        textColor=c_dark,
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'Bullet_Master',
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=4
    )

    callout_style = ParagraphStyle(
        'Callout_Master',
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

    code_box_style = ParagraphStyle(
        'CodeBox_Master',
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

    tbl_header_style = ParagraphStyle(
        'TblHeaderMaster',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=1
    )

    tbl_cell_style = ParagraphStyle(
        'TblCellMaster',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9.5,
        textColor=c_dark,
        alignment=0
    )

    tbl_cell_center = ParagraphStyle(
        'TblCellCenterMaster',
        parent=tbl_cell_style,
        alignment=1
    )

    story = []

    # Title Banner
    story.append(Spacer(1, 10))
    story.append(Paragraph("Complete VANET Major Project Master Study Guide", title_style))
    story.append(Paragraph("Comprehensive Pedagogical Guide, Codebase Map, PPT Analysis & 50-Question Viva Defense Manual", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2.5, color=c_primary, spaceBefore=0, spaceAfter=12))

    meta_box = """
    <b>Project Title:</b> Graph Neural Network-Based Clustering & Adaptive Cluster Head Selection in VANETs<br/>
    <b>Primary Reference:</b> Velocity & Spatial-Temporal Graph Convolutional Network (VAST-GCN, IJNDC 2025)<br/>
    <b>Proposed Enhancement:</b> DANMF+Attention (Deep Autoencoder NMF + Kinematic Pairwise Attention) & MAL-ACH (Mobility-Aware Link-Stability Adaptive Cluster Head Selection)<br/>
    <b>Verified Scenarios:</b> 100_10 (urban), 100_25 (highway speed), 500_10 (dense corridor), 1000_10 (sparse highway)<br/>
    <b>Artifact Source Priority:</b> 1. Project Source Code | 2. Verified Result CSVs | 3. Phase-2 PPT | 4. Research Paper | 5. Study Modules
    """
    story.append(Paragraph(meta_box, callout_style))
    story.append(Spacer(1, 10))

    # Read verified consolidated comparison CSV
    csv_file = "results/consolidated_comparison.csv"
    if os.path.exists(csv_file):
        df_all = pd.read_csv(csv_file)
    else:
        df_all = pd.DataFrame()

    # ------------------------------------------------------------------
    # PART 1 — PROJECT FROM ZERO
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 1 — PROJECT FROM ZERO: VANET FUNDAMENTALS", part_style))
    story.append(Paragraph("<b>1. What is VANET?</b> A Vehicular Ad-Hoc Network (VANET) is a self-configuring wireless communication network formed by moving vehicles on a road network. It allows vehicles to wirelessly exchange real-time traffic alerts, emergency brake warnings, and spatial coordinates without relying on fixed base stations.", body_style))
    story.append(Paragraph("<b>2. Why VANET is Required:</b> Human drivers have limited line-of-sight. VANET enables 360-degree non-line-of-sight awareness to prevent forward collisions, assist lane changes, coordinate emergency vehicles, and optimize traffic light timing.", body_style))
    story.append(Paragraph("<b>3. Vehicles as Nodes:</b> In VANET graph modeling, every moving vehicle is a graph node $v_i \in \mathcal{V}$ with spatial coordinates $(x_i, y_i)$, speed $v_i$, angle $\theta_i$, acceleration $a_i$, and neighbor change rate $\Delta N_i$.", body_style))
    story.append(Paragraph("<b>4. OBU (On-Board Unit):</b> An electronic transceiver box inside the car that reads GPS/speedometer data and transmits 512-bit Basic Safety Messages (BSMs) over 5.9 GHz channels.", body_style))
    story.append(Paragraph("<b>5. RSU (Road-Side Unit):</b> Fixed roadside access points mounted on traffic poles that act as gateways between vehicle OBUs and internet/traffic control centers.", body_style))
    story.append(Paragraph("<b>6. V2V Communication:</b> Direct peer-to-peer wireless transmission between moving vehicles within communication range ($R_c = 100\text{m}$).", body_style))
    story.append(Paragraph("<b>7. V2I Communication:</b> Wireless transmission between a moving vehicle and a stationary roadside unit.", body_style))
    story.append(Paragraph("<b>8. Communication Range ($R_c$):</b> The maximum Euclidean distance ($100.0\text{ meters}$) over which two vehicle OBUs can directly communicate wirelessly.", body_style))
    story.append(Paragraph("<b>9. Dynamic Topology:</b> Because vehicles travel at $10-25 \text{ m/s}$ (36-90 km/h), graph edges $\mathcal{E}(t) = \{(i,j) \mid d_{ij}(t) \le 100\text{m}\}$ connect and disconnect continuously.", body_style))
    story.append(Paragraph("<b>10. Why Clustering is Required:</b> Flat uncoordinated broadcasting causes massive wireless packet collisions ('broadcast storms'). Clustering partitions vehicles into local teams (clusters), appointing 1 Cluster Head (CH) to aggregate and route packets.", body_style))
    story.append(Paragraph("<b>11. Cluster & Cluster Head (CH):</b> A cluster is a localized group of nearby vehicles with similar velocity vectors. The Cluster Head is the elected leader node that manages communication within that team.", body_style))
    story.append(Paragraph("<b>Connection to OUR Project:</b> In our code (`create_adjacency.py`, `dataset_temporal.py`), SUMO vehicles are extracted as nodes, connected via 100m proximity edges, mapped to 8D latent embeddings using DANMF+Attention, clustered into $K=4$ groups via K-Means, and assigned stable leaders via MAL-ACH.", body_style))

    # ------------------------------------------------------------------
    # PART 2 — EXACT PROJECT PROBLEM & RESEARCH GAP
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 2 — EXACT PROJECT PROBLEM & RESEARCH GAP", part_style))
    story.append(Paragraph("<b>The Problem We Solve:</b> High Cluster Head instability in VANETs. Traditional CH selection algorithms elect static hub nodes or static vehicle IDs, causing frequent re-elections ($\text{CHCR} > 2.0$), short leader lifetimes ($< 2.5\text{s}$), and high transmission delays ($> 70 \mu s$).", body_style))
    
    gap_table_data = [
        [Paragraph("<b>Component</b>", tbl_header_style), Paragraph("<b>Existing Baseline Approach</b>", tbl_header_style), Paragraph("<b>Identified Limitation</b>", tbl_header_style), Paragraph("<b>Our Proposed Improvement</b>", tbl_header_style)],
        [Paragraph("<b>Feature Learning</b>", tbl_cell_style), Paragraph("Standard GCN / MixHop-GCN", tbl_cell_style), Paragraph("Convolves purely over 1-hop topology; ignores velocity vectors and heading alignment.", tbl_cell_style), Paragraph("<b>DANMF+Attention:</b> Integrates non-negative matrix factorization with pairwise kinematic attention target $S_{ij}$.", tbl_cell_style)],
        [Paragraph("<b>Reference Model</b>", tbl_cell_style), Paragraph("VAST-GCN (IJNDC 2025)", tbl_cell_style), Paragraph("Uses Degree Centrality for CH selection; produces signed embeddings ($S \approx 0.26$).", tbl_cell_style), Paragraph("Replaces Degree Centrality with <b>MAL-ACH</b> kinematic LET scoring ($S = 0.5983$).", tbl_cell_style)],
        [Paragraph("<b>CH Selection</b>", tbl_cell_style), Paragraph("Degree Centrality / MOBIC / WCA", tbl_cell_style), Paragraph("Elects intersection hub nodes that rapidly separate, causing ping-pong re-elections.", tbl_cell_style), Paragraph("<b>MAL-ACH:</b> Combines 2D kinematic LET, DANMF centrality, adaptive hysteresis ($\Delta_h=0.18$), and 80% reachability constraint.", tbl_cell_style)]
    ]
    t_gap = Table(gap_table_data, colWidths=[90, 130, 160, 160])
    t_gap.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_gap)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # PART 3 — REFERENCE MODEL (VAST-GCN)
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 3 — REFERENCE MODEL: VAST-GCN (IJNDC 2025)", part_style))
    story.append(Paragraph("<b>Full Form & Purpose:</b> Velocity & Spatial-Temporal Graph Convolutional Network. It serves as the state-of-the-art reference model from the 2025 literature.", body_style))
    story.append(Paragraph("<b>Architecture & Processing:</b> VAST-GCN processes a 3D historical sequence tensor $\mathbf{X}_{\text{seq}} \in \mathbb{R}^{N \times T \times F}$ ($T=5$ timesteps, $F=6$ features) and 100m adjacency matrix $\mathbf{A}$ using 3 parallel branches:<br/>"
                           "1. <i>Spatial GCN Branch:</i> Aggregates 1-hop spatial neighbor features via $\tilde{\mathbf{D}}^{-\frac{1}{2}}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-\frac{1}{2}}\mathbf{X}_{\text{cur}}\mathbf{W}$.<br/>"
                           "2. <i>Temporal Multi-Head Attention Branch:</i> Computes self-attention across sequence dimension $T=5$.<br/>"
                           "3. <i>Channel Attention Branch:</i> Applies Squeeze-and-Excitation MLP over feature channels $F=6$.<br/>"
                           "Concatenated features are projected to an 8-dim latent node embedding matrix $\mathbf{Z} \in \mathbb{R}^{N \times 8}$. K-Means clusters nodes, and Degree Centrality elects Cluster Heads.", body_style))
    story.append(Paragraph("<b>Limitations Identified:</b> Degree Centrality elects central intersection nodes that quickly separate, causing rapid CH failure. Signed embeddings reduce Silhouette separation ($S \approx 0.26$).", body_style))

    # ------------------------------------------------------------------
    # PART 4 — OUR COMPLETE ARCHITECTURE & PIPELINE DIAGRAM
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 4 — OUR COMPLETE ARCHITECTURE & PIPELINE", part_style))
    story.append(Paragraph("The complete data-to-decision pipeline implemented across our repository is structured as follows:", body_style))

    pipe_diagram_text = """
    SUMO Mobility Simulation (FCD XML Export)
         │
         ▼
    Graph & Kinematic Preprocessing (create_adjacency.py & create_features.py)
    [A Matrix: 100m Euclidean Threshold | X Matrix: 6 Physical Features]
         │
         ▼
    Deep Representation Learning Models (train_models.py & train_danmf.py)
    [GCN / MixHop-GCN / VAST-GCN / DANMF+Attention (300 Epochs, Adam lr=0.01)]
         │
         ▼
    Latent Embedding Extraction (generate_embeddings_all.py -> 8D Node Embeddings Z)
         │
         ▼
    Spatial Clustering (compare_clustering.py -> K-Means with K=4)
         │
         ▼
    Cluster Head Selection (mobility_ch_selection.py -> Proposed MAL-ACH vs Degree Centrality)
         │
         ▼
    Multi-Aspect Performance & Stability Evaluation (temporal_ch_evaluation.py & dynamic_cluster_stability.py)
         │
         ▼
    Multi-Seed Ablation & Traditional Baselines (run_ablation.py [5 seeds] & traditional_baselines.py)
         │
         ▼
    Publication Figure Generation & Result Packing (generate_plots.py & main.py -> results/<scenario>/)
    """
    story.append(Paragraph(pipe_diagram_text, code_box_style))

    # ------------------------------------------------------------------
    # PART 5 — DATASET AND SUMO PREPROCESSING
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 5 — DATASET & SUMO PREPROCESSING", part_style))
    story.append(Paragraph("<b>Actual SUMO Scenarios Implemented:</b><br/>"
                           "• <code>100_10</code>: 100 vehicles, speed 10 m/s (36 km/h) — Urban grid network.<br/>"
                           "• <code>100_25</code>: 100 vehicles, speed 25 m/s (90 km/h) — High-speed highway corridor.<br/>"
                           "• <code>500_10</code>: 500 vehicles trace (177 active in peak window) — Dense urban corridor.<br/>"
                           "• <code>1000_10</code>: 1000 vehicles trace (34 active in peak window) — Sparse highway region.", body_style))
    story.append(Paragraph("<b>6 Node Features Extracted:</b> $\mathbf{x}_i = [x_i, y_i, v_i, \theta_i, a_i, \Delta N_i]$, where $a_i = (v_i(t)-v_i(t-1))/\Delta t$ and $\Delta N_i = \sum_j |A_{ij}(t) - A_{ij}(t-1)|$.", body_style))
    story.append(Paragraph("<b>Sparse Network Behavior in <code>1000_10</code>:</b> The peak density snapshot in `1000_10.csv` contains 34 active vehicles with 20 isolated nodes (degree 0) and only 7 edges. In graph theory, partitioning sparse graphs with isolated nodes yields mathematically negative Newman-Girvan Modularity ($Q < 0$).", body_style))

    # ------------------------------------------------------------------
    # PART 6 — DEEP LEARNING ARCHITECTURES COMPARISON
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 6 — DEEP LEARNING MODELS COMPARISON", part_style))

    dl_table_data = [
        [Paragraph("<b>Model Name</b>", tbl_header_style), Paragraph("<b>Key Concept & Architecture</b>", tbl_header_style), Paragraph("<b>Mathematical Equation</b>", tbl_header_style), Paragraph("<b>Primary Strength</b>", tbl_header_style), Paragraph("<b>Primary Limitation</b>", tbl_header_style)],
        [Paragraph("<b>GCN</b><br/>(<code>gcn_model.py</code>)", tbl_cell_style), Paragraph("2-layer spectral graph convolution (6->16->8). Aggregates 1-hop spatial neighbors.", tbl_cell_style), Paragraph("$\mathbf{H}^{(l+1)} = \sigma(\tilde{\mathbf{D}}^{-\frac{1}{2}}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-\frac{1}{2}}\mathbf{H}^{(l)}\mathbf{W}^{(l)})$", tbl_cell_style), Paragraph("High physical graph modularity ($Q=0.6697$).", tbl_cell_style), Paragraph("Ignores velocity and direction; low Silhouette ($S=0.2700$).", tbl_cell_style)],
        [Paragraph("<b>MixHop-GCN</b><br/>(<code>mixhop_model.py</code>)", tbl_cell_style), Paragraph("Mixes 0-hop, 1-hop, 2-hop powers $[\mathbf{A}^0\mathbf{X}, \mathbf{A}^1\mathbf{X}, \mathbf{A}^2\mathbf{X}]$ in 1 layer.", tbl_cell_style), Paragraph("$\mathbf{H}^{(l+1)} = \sigma\left(\|_{j \in \{0,1,2\}} \hat{\mathbf{A}}^j \mathbf{H}^{(l)} \mathbf{W}_j\right)$", tbl_cell_style), Paragraph("Captures multi-scale spatial topology without oversmoothing.", tbl_cell_style), Paragraph("Higher parameter count; low Silhouette ($S=0.2280$).", tbl_cell_style)],
        [Paragraph("<b>VAST-GCN</b><br/>(<code>vast_gcn_model.py</code>)", tbl_cell_style), Paragraph("3-branch model: Spatial GCN + Temporal Self-Attn ($T=5$) + Channel Attn ($F=6$).", tbl_cell_style), Paragraph("$\mathbf{Z} = \text{Linear}([\mathbf{Z}_{\text{sp}} \| \mathbf{Z}_{\text{temp}} \| \mathbf{Z}_{\text{chan}}])$", tbl_cell_style), Paragraph("Captures multi-step temporal speed trends.", tbl_cell_style), Paragraph("Relies on Degree CH; low Silhouette ($S=0.2622$).", tbl_cell_style)],
        [Paragraph("<b>DANMF+Attn</b><br/>(<code>danmf_model.py</code>)", tbl_cell_style), Paragraph("Deep Non-Negative Matrix Factorization (64->32->8) + Kinematic Target Matrix $S_{ij}$.", tbl_cell_style), Paragraph("$S_{ij} = A_{ij} \exp(-\alpha|v_i-v_j| - \beta(1-\cos\Delta\theta))$", tbl_cell_style), Paragraph("<b>Peak Silhouette Score ($S=0.5983$) and lowest DB ($0.4817$).</b>", tbl_cell_style), Paragraph("Slightly lower modularity $Q$ due to velocity prioritization.", tbl_cell_style)]
    ]
    t_dl = Table(dl_table_data, colWidths=[85, 140, 155, 80, 80])
    t_dl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_dl)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # PART 7 — DANMF + ATTENTION DEEP DIVE
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 7 — DANMF + ATTENTION DEEP DIVE", part_style))
    story.append(Paragraph("<b>DANMF Full Form:</b> Deep Autoencoder Non-Negative Matrix Factorization with Kinematic Pairwise Attention.", body_style))
    story.append(Paragraph("<b>Concept & Non-Negativity ($\mathbf{H} \ge 0$):</b> Standard GCNs output signed embeddings (positive and negative numbers) that lack community membership interpretation. DANMF decomposes graph adjacency into non-negative factors ($\mathbf{A} \approx \mathbf{V}_1 \mathbf{V}_2 \dots \mathbf{H}_U$), where $\mathbf{H} \ge 0$ represents soft community membership probabilities.", body_style))
    story.append(Paragraph("<b>Kinematic Attention Target Matrix ($S_{ij}$):</b> Instead of reconstructing raw binary adjacency $\mathbf{A}$, DANMF+Attention reconstructs a kinematic-weighted target matrix $\mathbf{S} \in \mathbb{R}^{N \times N}$:<br/>"
                           "$$S_{ij} = A_{ij} \cdot \exp \left( -\alpha |v_i - v_j| - \beta \big(1 - \cos(\theta_i - \theta_j)\big) \right)$$<br/>"
                           "• $|v_i - v_j|$: Absolute speed difference in m/s (penalizes fast/slow vehicle pairs).<br/>"
                           "• $(1 - \cos(\theta_i - \theta_j))$: Directional alignment penalty (penalizes vehicles moving in opposite directions).<br/>"
                           "This forces latent embeddings of velocity-aligned vehicles to cluster tightly, yielding $S = 0.5983$ (a $2.5\times$ improvement over GCN).", body_style))

    # ------------------------------------------------------------------
    # PART 8 — K-MEANS CLUSTERING
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 8 — SPATIAL K-MEANS CLUSTERING", part_style))
    story.append(Paragraph("K-Means partitions continuous 8-dimensional latent node embeddings $\mathbf{Z} \in \mathbb{R}^{N \times 8}$ into $K=4$ clusters by minimizing WCSS:<br/>"
                           "$$\arg\min_{\mathbf{S}} \sum_{k=1}^K \sum_{\mathbf{z}_i \in S_k} \|\mathbf{z}_i - \boldsymbol{\mu}_k\|^2$$<br/>"
                           "Standard benchmark is fixed at $K=4$ clusters across all scenarios in `compare_clustering.py`.", body_style))

    # ------------------------------------------------------------------
    # PART 9 & 10 — CLUSTER HEAD SELECTION & PROPOSED MAL-ACH
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 9 & 10 — BASELINE CH SELECTION & PROPOSED MAL-ACH", part_style))
    story.append(Paragraph("<b>Proposed MAL-ACH Composite Scoring Formula (`mobility_ch_selection.py`):</b><br/>"
                           "$$\text{Score}_i = 0.35 \cdot \text{LET}_i + 0.25 \cdot \text{Conn}_i + 0.20 \cdot \text{DANMF}_i + 0.10 \cdot \text{Cent}_i + 0.10 \cdot \text{Life}_i$$", body_style))

    story.append(Paragraph("<b>1. 2D Kinematic Link Expiration Time (LET):</b> Predicts duration (in seconds) vehicles $i$ and $j$ stay within $R_c=100\text{m}$:<br/>"
                           "$$\text{LET}_{ij} = \frac{-(ab + cd) + \sqrt{(a^2 + c^2)R_c^2 - (ad - bc)^2}}{a^2 + c^2}$$<br/>"
                           "where $a = v_i \cos\theta_i - v_j \cos\theta_j$, $b = x_i - x_j$, $c = v_i \sin\theta_i - v_j \sin\theta_j$, $d = y_i - y_j$.", body_style))

    story.append(Paragraph("<b>2. Adaptive Hysteresis & Safety Protocol:</b> Challenger node $h_{\text{new}}$ is elected ONLY if $\text{Score}(h_{\text{new}}) > \text{Score}(h_{\text{prev}}) + \Delta_h$ ($\Delta_h = 0.18$). Candidate CH must maintain direct or multi-hop reachability to at least <b>80% of cluster members</b>.", body_style))

    # ------------------------------------------------------------------
    # PART 11 — TRAINING AND CODEBASE IMPLEMENTATION MAP
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 11 — REPOSITORY IMPLEMENTATION MAP", part_style))
    
    code_table_data = [
        [Paragraph("<b>Python Script</b>", tbl_header_style), Paragraph("<b>Pipeline Position & Purpose</b>", tbl_header_style), Paragraph("<b>Input Artifacts</b>", tbl_header_style), Paragraph("<b>Output Artifacts</b>", tbl_header_style)],
        [Paragraph("<code>main.py</code>", tbl_cell_style), Paragraph("1. Master orchestrator", tbl_cell_style), Paragraph("CLI args (`--stage`, `--scenario`)", tbl_cell_style), Paragraph("Executes full pipeline & packs results", tbl_cell_style)],
        [Paragraph("<code>create_adjacency.py</code>", tbl_cell_style), Paragraph("2. Adjacency builder", tbl_cell_style), Paragraph("`dataset/<scenario>.csv`", tbl_cell_style), Paragraph("`dataset/adjacency_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>create_features.py</code>", tbl_cell_style), Paragraph("3. Feature matrix builder", tbl_cell_style), Paragraph("`dataset/<scenario>.csv`", tbl_cell_style), Paragraph("`dataset/features_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>dataset_temporal.py</code>", tbl_cell_style), Paragraph("4. Sequence tensor loader", tbl_cell_style), Paragraph("Scenario CSV", tbl_cell_style), Paragraph("Tensor [N, T=5, F=6], adjacency, PyG data", tbl_cell_style)],
        [Paragraph("<code>train_models.py</code>", tbl_cell_style), Paragraph("5. Model trainer (GCN/MixHop/VAST)", tbl_cell_style), Paragraph("PyG graph & sequence data", tbl_cell_style), Paragraph("Checkpoints `gcn_*.pth`, `vast_*.pth`", tbl_cell_style)],
        [Paragraph("<code>train_danmf.py</code>", tbl_cell_style), Paragraph("6. DANMF trainer", tbl_cell_style), Paragraph("Sequence data & Adjacency", tbl_cell_style), Paragraph("Checkpoints `danmf_*.pth`", tbl_cell_style)],
        [Paragraph("<code>generate_embeddings_all.py</code>", tbl_cell_style), Paragraph("7. Embedding generator", tbl_cell_style), Paragraph("Checkpoints & Input graphs", tbl_cell_style), Paragraph("`embeddings_*_<scenario>.csv` (8D vectors)", tbl_cell_style)],
        [Paragraph("<code>compare_clustering.py</code>", tbl_cell_style), Paragraph("8. Spatial K-Means clustering", tbl_cell_style), Paragraph("8D Latent Embeddings", tbl_cell_style), Paragraph("`all_models_clustering_comparison.csv`", tbl_cell_style)],
        [Paragraph("<code>mobility_ch_selection.py</code>", tbl_cell_style), Paragraph("9. Proposed MAL-ACH election", tbl_cell_style), Paragraph("Clusters, Features, Adjacency", tbl_cell_style), Paragraph("`cluster_heads_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>temporal_ch_evaluation.py</code>", tbl_cell_style), Paragraph("10. Multi-timestep evaluation", tbl_cell_style), Paragraph("Embeddings & Dynamic FCD", tbl_cell_style), Paragraph("`temporal_ch_stability_<scenario>.csv`", tbl_cell_style)],
        [Paragraph("<code>run_ablation.py</code>", tbl_cell_style), Paragraph("11. Multi-seed ablation suite", tbl_cell_style), Paragraph("5 seeds (42, 123, 456, 789, 1024)", tbl_cell_style), Paragraph("`dataset/ablation/*_ablation_*.csv`", tbl_cell_style)],
        [Paragraph("<code>traditional_baselines.py</code>", tbl_cell_style), Paragraph("12. Non-ML baselines benchmark", tbl_cell_style), Paragraph("Dynamic SUMO FCD traces", tbl_cell_style), Paragraph("`dataset/baselines/traditional_*.csv`", tbl_cell_style)],
        [Paragraph("<code>generate_plots.py</code>", tbl_cell_style), Paragraph("13. Figure & plot renderer", tbl_cell_style), Paragraph("Metric CSVs", tbl_cell_style), Paragraph("7 PNG plots in `results/<scenario>/plots/`", tbl_cell_style)]
    ]
    t_code_m = Table(code_table_data, colWidths=[110, 150, 135, 145])
    t_code_m.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_code_m)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # PART 12 & 13 — EVALUATION METRICS & VERIFIED RESULTS TABLES
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 12 & 13 — EVALUATION METRICS & VERIFIED RESULTS", part_style))

    story.append(Paragraph("<b>Table 1: Verified Static Clustering Metrics ($k=4$)</b>", h2_style))
    tbl_v1 = [
        [Paragraph("<b>Scenario</b>", tbl_header_style), Paragraph("<b>Model</b>", tbl_header_style), Paragraph("<b>Modularity (Q)</b>", tbl_header_style), Paragraph("<b>Silhouette (S)</b>", tbl_header_style), Paragraph("<b>Davies-Bouldin (DB)</b>", tbl_header_style), Paragraph("<b>Density (D)</b>", tbl_header_style)]
    ]
    if not df_all.empty:
        df_k4 = df_all[df_all['Category'] == 'Static Clustering (k=4)']
        for _, r in df_k4.iterrows():
            tbl_v1.append([
                Paragraph(str(r['Scenario']), tbl_cell_center),
                Paragraph(str(r['Model_Or_Method']), tbl_cell_style),
                Paragraph(f"{r['Modularity_Q']:.4f}", tbl_cell_center),
                Paragraph(f"{r['Silhouette_S']:.4f}", tbl_cell_center),
                Paragraph(f"{r['Davies_Bouldin_DB']:.4f}", tbl_cell_center),
                Paragraph(f"{r['Cluster_Density_D']:.4f}", tbl_cell_center)
            ])
    tv1 = Table(tbl_v1, colWidths=[70, 110, 90, 90, 90, 90])
    tv1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(tv1)
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Table 2: Verified Temporal CH Evaluation Metrics</b>", h2_style))
    tbl_v2 = [
        [Paragraph("<b>Scenario</b>", tbl_header_style), Paragraph("<b>Model / Scheme</b>", tbl_header_style), Paragraph("<b>CHCR (step<sup>-1</sup>)</b>", tbl_header_style), Paragraph("<b>Lifetime (s)</b>", tbl_header_style), Paragraph("<b>Delay (&mu;s)</b>", tbl_header_style), Paragraph("<b>Throughput (Kbps)</b>", tbl_header_style)]
    ]
    if not df_all.empty:
        df_temp = df_all[df_all['Category'] == 'Multi-Timestep Temporal CH Evaluation']
        for _, r in df_temp.iterrows():
            tbl_v2.append([
                Paragraph(str(r['Scenario']), tbl_cell_center),
                Paragraph(str(r['Model_Or_Method']), tbl_cell_style),
                Paragraph(f"{r['CHCR']:.4f}", tbl_cell_center),
                Paragraph(f"{r['CH_Lifetime_s']:.2f}s", tbl_cell_center),
                Paragraph(f"{r['Comm_Delay_us']:.2f} &mu;s", tbl_cell_center),
                Paragraph(f"{r['Throughput_Kbps']:.2f} Kbps", tbl_cell_center)
            ])
    tv2 = Table(tbl_v2, colWidths=[70, 140, 85, 80, 80, 85])
    tv2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(tv2)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # PART 14, 15 & 16 — SCIENTIFIC INTERPRETATION, ABLATION & LIMITATIONS
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 14, 15 & 16 — RESULT INTERPRETATION, ABLATION & LIMITATIONS", part_style))
    story.append(Paragraph("<b>Scientifically Honest Result Analysis:</b><br/>"
                           "• <i>DANMF+Attention Strength:</i> Dominates Silhouette score ($S=0.5983$ vs GCN $0.2700$) and Davies-Bouldin index ($DB=0.4817$ vs GCN $1.2406$).<br/>"
                           "• <i>GCN / VAST-GCN Strength:</i> Achieves higher modularity ($Q=0.6697$ in `500_10`) due to pure graph topology convolution.<br/>"
                           "• <i>MAL-ACH Delay Reduction:</i> Achieves lowest end-to-end V2V delay across all scenarios (min <b>$49.92 \mu s$</b> in `500_10`).<br/>"
                           "• <i>High Mobility Trade-off (`100_25`):</i> At $25\text{ m/s}$, MAL-ACH forces re-elections ($\text{CHCR}=3.21$) to maintain low delay when predicted LET decays.<br/>"
                           "• <i>Negative Modularity in `1000_10`:</i> Caused by sparse active window (34 active nodes, 20 isolated degree-0 nodes).", body_style))
    story.append(Paragraph("<b>What We Would Improve in Next Research Phase:</b><br/>"
                           "1. Implement dynamic $K$ selection based on density.<br/>"
                           "2. Incorporate 3D elevation and ray-tracing radio propagation channels.<br/>"
                           "3. Deploy online real-time stream clustering.", body_style))

    # ------------------------------------------------------------------
    # PART 17 & 18 — COMPLETE PROJECT STORY & PRESENTATION SCRIPTS
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 17 & 18 — COMPLETE PROJECT STORY & SPOKEN SCRIPTS", part_style))
    
    script_10min = """
    <b>10-Minute Spoken Defense Script:</b><br/>
    "Respected Examiners, I present our major project 'Graph Neural Network-Based Clustering and Mobility-Aware Cluster Head Selection in VANETs'.<br/><br/>
    <b>1. Problem:</b> Vehicles traveling up to 90 km/h experience frequent link disconnections. Flat broadcast routing creates broadcast storms. Conventional clustering schemes use static Degree Centrality for CH election, choosing hub nodes at intersections that rapidly separate ($\text{CHCR} > 2.0$, CH lifetime $< 2.5\text{s}$).<br/><br/>
    <b>2. Methodology:</b> We executed a 9-stage pipeline across 4 SUMO scenarios. We extract 6 physical features ($x, y, v, \theta, a, \Delta N$) and build 100m adjacency graphs. We propose DANMF+Attention, which reconstructs a kinematic attention target matrix $S_{ij} = A_{ij} \exp(-\alpha|v_i-v_j| - \beta(1-\cos\Delta\theta))$, and pair it with MAL-ACH CH selection.<br/><br/>
    <b>3. MAL-ACH CH Selection:</b> MAL-ACH evaluates a 5-factor composite score combining predicted 2D kinematic Link Expiration Time (LET), intra-cluster connectivity, DANMF centrality, global degree, and lifetime memory, backed by adaptive hysteresis ($\Delta_h=0.18$) and an 80% reachability constraint.<br/><br/>
    <b>4. Key Results:</b> DANMF+Attention achieves a Silhouette score of 0.5983 ($2.5\times$ over GCN). MAL-ACH extends CH lifetime to 8.57s and reduces V2V delay to 49.92 microseconds.<br/><br/>
    <b>5. Honest Insights:</b> GCN preserves higher physical modularity ($Q=0.6697$). At 25 m/s, MAL-ACH trades election frequency for link retention. In 1000_10, graph sparsity (20 isolated nodes) yields negative modularity.<br/>
    Thank you."
    """
    story.append(Paragraph(script_10min, callout_style))
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # PART 19 — PHASE-2 PPT SLIDE-BY-SLIDE BREAKDOWN
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 19 — PHASE-2 PPT SLIDE-BY-SLIDE BREAKDOWN", part_style))

    ppt_slides_data = [
        [Paragraph("<b>Slide # & Title</b>", tbl_header_style), Paragraph("<b>What Is Shown & Meaning</b>", tbl_header_style), Paragraph("<b>What You Should Say</b>", tbl_header_style), Paragraph("<b>Key Viva Question From Slide</b>", tbl_header_style)],
        [Paragraph("<b>Slide 1</b><br/>Title Slide", tbl_cell_style), Paragraph("Title, Team Members (Sarvesh, Mamatha, Vasantharani), Guide & Institution.", tbl_cell_style), Paragraph("'Good morning examiners, presenting Major Project Phase-2 on GNN-based VANET clustering.'", tbl_cell_style), Paragraph("What is the core objective of your project?", tbl_cell_center)],
        [Paragraph("<b>Slide 2</b><br/>Modifications Done", tbl_cell_style), Paragraph("Phase-1 planned VAST-GCN; Phase-2 implemented GCN, MixHop, VAST, DANMF+Attn & SUMO FCD traces.", tbl_cell_style), Paragraph("'Based on Phase-1 feedback, we implemented 4 deep GNN architectures and extracted real SUMO traces.'", tbl_cell_style), Paragraph("Why did you add DANMF+Attention to your benchmark?", tbl_cell_center)],
        [Paragraph("<b>Slide 3</b><br/>Proposed System", tbl_cell_style), Paragraph("Data-to-decision pipeline diagram (SUMO -> Mobility -> Graph -> Embeddings -> Models).", tbl_cell_style), Paragraph("'Our system converts raw SUMO FCD mobility traces into dynamic graphs and 8D latent embeddings.'", tbl_cell_style), Paragraph("What is the communication range $R_c$ used?", tbl_cell_center)],
        [Paragraph("<b>Slide 4</b><br/>Proposed Architecture", tbl_cell_style), Paragraph("Separation of feature representation learning, K-Means clustering, and MAL-ACH decision making.", tbl_cell_style), Paragraph("'The architecture decouples node representation learning from cluster head election.'", tbl_cell_style), Paragraph("Why decouple clustering from CH selection?", tbl_cell_center)],
        [Paragraph("<b>Slide 5</b><br/>Methodology", tbl_cell_style), Paragraph("Numbered steps: 01 Mobility generation, 02 Graph construction, 03 Deep model training.", tbl_cell_style), Paragraph("'We build proximity adjacency graphs at 100m range and train deep models for 300 epochs.'", tbl_cell_style), Paragraph("What features are used in the node matrix?", tbl_cell_center)],
        [Paragraph("<b>Slide 6</b><br/>Implementation", tbl_cell_style), Paragraph("Summary of core pipeline components and PyTorch Geometric artifacts.", tbl_cell_style), Paragraph("'Our codebase contains 22 reproducible Python scripts spanning preprocessing, models, and evaluation.'", tbl_cell_style), Paragraph("What loss function is used to train DANMF?", tbl_cell_center)],
        [Paragraph("<b>Slide 7</b><br/>Results", tbl_cell_style), Paragraph("Key empirical metrics: 83.79% stability, 0.60 Silhouette score, trade-off between modularity & separation.", tbl_cell_style), Paragraph("'DANMF+Attention achieves peak Silhouette score of 0.60, while GCN preserves graph modularity.'", tbl_cell_style), Paragraph("Why does GCN achieve higher modularity than DANMF?", tbl_cell_center)],
        [Paragraph("<b>Slide 8</b><br/>Testing & Validation", tbl_cell_style), Paragraph("Validation checks: 5-seed aggregates, component ablations, mobility sensitivity, zero-shot transfer.", tbl_cell_style), Paragraph("'We validated model quality using 5-seed aggregates, structural ablations, and zero-shot transfer.'", tbl_cell_style), Paragraph("What is zero-shot cross-scenario evaluation?", tbl_cell_center)],
        [Paragraph("<b>Slide 9</b><br/>Comparison with Baselines", tbl_cell_style), Paragraph("Comparison of CHCR, lifetime, delay, and throughput against Lowest-ID, MOBIC, and WCA.", tbl_cell_style), Paragraph("'MAL-ACH extends CH lifetime up to 8.57 seconds, outperforming traditional baselines by 3x.'", tbl_cell_style), Paragraph("Why does Lowest-ID show artificially long lifetime?", tbl_cell_center)],
        [Paragraph("<b>Slide 10</b><br/>Advantages & Limitations", tbl_cell_style), Paragraph("List of project strengths (dynamic mobility, modular pipeline) and limitations (100m range, 2D planar).", tbl_cell_style), Paragraph("'Our system handles dynamic mobility, but assumes 2D planar kinematics and fixed 100m range.'", tbl_cell_style), Paragraph("What are the main limitations of your work?", tbl_cell_center)],
        [Paragraph("<b>Slide 11</b><br/>Conclusions", tbl_cell_style), Paragraph("Summary of contributions: full execution pipeline, empirical validation, and trade-off insights.", tbl_cell_style), Paragraph("'In conclusion, DANMF+Attention delivers peak feature separation, while MAL-ACH minimizes latency.'", tbl_cell_style), Paragraph("What is the single main contribution of your research?", tbl_cell_center)],
        [Paragraph("<b>Slide 12</b><br/>References", tbl_cell_style), Paragraph("Citations of VAST-GCN (IJNDC 2025), MixHop (ICML 2019), SUMO, PyG, and repository artifacts.", tbl_cell_style), Paragraph("'These are the primary research literature references supporting our major project.'", tbl_cell_style), Paragraph("Who published the VAST-GCN reference paper?", tbl_cell_center)]
    ]
    t_ppt = Table(ppt_slides_data, colWidths=[80, 160, 150, 140])
    t_ppt.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), c_primary),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_ppt)
    story.append(Spacer(1, 10))

    # ------------------------------------------------------------------
    # PART 20 — FRIEND-LEVEL EXPLANATION (ANALOGY VERSION)
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 20 — FRIEND-LEVEL EXPLANATION", part_style))
    story.append(Paragraph("<b>Simple Analogy Version:</b><br/>"
                           "• <b>Vehicles = People walking in a crowded mall:</b> Everyone is walking at different speeds in different directions.<br/>"
                           "• <b>Graph = Friendship Connections:</b> Two people get a line drawn between them if they are within 100 feet of each other.<br/>"
                           "• <b>Cluster = Group of Friends:</b> People walking together to the same store are grouped into a team ($K=4$).<br/>"
                           "• <b>Cluster Head (CH) = Group Leader:</b> The leader holds the map and makes decisions for the team.<br/>"
                           "• <b>Degree Centrality Failure = Picking the person at the food court center:</b> They might have the most high-fives right now, but they're walking away in 2 seconds!<br/>"
                           "• <b>MAL-ACH = Picking the leader who is walking in the exact same direction as the team and won't leave:</b> MAL-ACH calculates Link Expiration Time (LET) to pick a leader who stays close for 8.5 seconds.", body_style))

    # ------------------------------------------------------------------
    # PART 21 — COMPREHENSIVE VIVA DEFENSE MANUAL (50 QUESTIONS & ANSWERS)
    # ------------------------------------------------------------------
    story.append(Paragraph("PART 21 — COMPREHENSIVE VIVA DEFENSE MANUAL (50 QUESTIONS)", part_style))

    viva_50 = [
        # Basic (1-10)
        ("Q1: What is VANET?", "Vehicular Ad-Hoc Network — a wireless network formed dynamically between moving vehicles (V2V) and roadside units (V2I)."),
        ("Q2: What is an OBU?", "On-Board Unit — electronic computer/radio inside each vehicle transmitting basic safety messages at 5.9 GHz."),
        ("Q3: What is an RSU?", "Road-Side Unit — stationary roadside infrastructure acting as internet/traffic gateways."),
        ("Q4: What is communication range R_c?", "Maximum distance (100 meters) over which two vehicle transceivers can communicate directly."),
        ("Q5: Why is clustering needed?", "To divide vehicles into local groups managed by Cluster Heads, preventing wireless broadcast storms."),
        ("Q6: What is a Cluster Head (CH)?", "The elected leader node of a cluster responsible for intra-cluster coordination and routing."),
        ("Q7: What is DSRC / C-V2X?", "Dedicated Short Range Communications / Cellular V2X — standard 5.9 GHz wireless vehicle protocols."),
        ("Q8: What simulator was used?", "SUMO (Simulation of Urban MObility) for generating floating car mobility traces."),
        ("Q9: What deep learning library was used?", "PyTorch and PyTorch Geometric (PyG) in Python 3.13."),
        ("Q10: What are the 4 scenarios tested?", "100_10 (urban), 100_25 (highway speed), 500_10 (dense corridor), 1000_10 (sparse highway)."),

        # Intermediate (11-20)
        ("Q11: What features are extracted per vehicle?", "6 physical features: [x, y, speed, angle, acceleration, neighbor_change_rate]."),
        ("Q12: How is the adjacency matrix A constructed?", "A_ij = 1 if Euclidean distance sqrt((x_i-x_j)^2 + (y_i-y_j)^2) <= 100m, else 0."),
        ("Q13: What is GCN?", "Graph Convolutional Network — aggregates feature representations from 1-hop spatial graph neighbors."),
        ("Q14: What is MixHop-GCN?", "Concatenates 0-hop, 1-hop, and 2-hop adjacency powers [A^0X, A^1X, A^2X] in a single layer."),
        ("Q15: What is VAST-GCN?", "Reference model (IJNDC 2025) combining Spatial GCN, Temporal Self-Attention (T=5), and Channel Attention."),
        ("Q16: Why does Degree Centrality fail for CH election?", "It elects central intersection hub nodes that rapidly separate at high speeds, causing frequent CH failure."),
        ("Q17: What is Lowest-ID (LBC)?", "Elects node with minimum integer vehicle ID in 1-hop neighborhood. Ignores mobility completely."),
        ("Q18: What is MOBIC?", "Elects node with minimum relative speed variance M_i. Ignores 2D spatial distance and trajectory decay."),
        ("Q19: What is WCA?", "Weighted Clustering Algorithm — static weighted sum of degree diff, distance sum, and speed diff."),
        ("Q20: What is K-Means clustering?", "Spatial partitioning algorithm minimizing Within-Cluster Sum of Squares (WCSS) over 8D latent embeddings."),

        # Advanced (21-30)
        ("Q21: What is DANMF+Attention?", "Our improved baseline combining Deep Autoencoder Non-Negative Matrix Factorization with Kinematic Pairwise Attention."),
        ("Q22: What is non-negative matrix factorization (NMF)?", "Decomposes adjacency matrix into non-negative factor matrices (H >= 0), representing soft community membership probabilities."),
        ("Q23: What is the Kinematic Attention target matrix formula S_ij?", "S_ij = A_ij * exp(-\alpha|v_i-v_j| - \beta(1-\cos\Delta\theta)). It penalizes speed differences and heading divergence."),
        ("Q24: Why does DANMF+Attention achieve higher Silhouette score?", "Kinematic pairwise attention forces velocity-aligned vehicles into tight latent clusters (S=0.5983 vs GCN 0.2700)."),
        ("Q25: What is MAL-ACH?", "Mobility-Aware Link-Stability Adaptive Cluster Head Selection algorithm."),
        ("Q26: What are the 5 components of MAL-ACH scoring?", "Score = 0.35*LET + 0.25*Conn + 0.20*DANMF + 0.10*Cent + 0.10*Life."),
        ("Q27: What is Link Expiration Time (LET)?", "Exact 2D kinematic prediction (in seconds) of how long two vehicles stay within R_c=100m."),
        ("Q28: What is adaptive hysteresis in MAL-ACH?", "Requires challenger score to exceed incumbent by Delta_h=0.18 during stable mobility or Delta_h=0.08 during high speed variance."),
        ("Q29: What safety constraint is enforced in MAL-ACH?", "Candidate CH must maintain direct or multi-hop path reachability to at least 80% of cluster members."),
        ("Q30: What is the latent embedding dimension?", "8-dimensional continuous vector per vehicle node (N x 8)."),

        # Project & Algorithm Specific (31-40)
        ("Q31: What loss function is used for DANMF?", "L = ||S - S'||_F^2 + \lambda ||H||_1 (MSE matrix reconstruction + L1 regularization)."),
        ("Q32: How many training epochs were run?", "300 training epochs per scenario using Adam optimizer (lr=0.01)."),
        ("Q33: What is Silhouette Score (S)?", "Measures cluster separation S = (b-a)/max(a,b) in [-1, 1]. Higher is better."),
        ("Q34: What is Davies-Bouldin Index (DB)?", "Measures cluster compactness vs separation. Lower is better (DANMF achieves 0.4817)."),
        ("Q35: What is Newman-Girvan Modularity (Q)?", "Measures graph community partition quality relative to a random graph. Higher is better (GCN achieves 0.6697)."),
        ("Q36: What is CH Change Rate (CHCR)?", "Average CH re-elections per cluster per timestep. Lower is better (MAL-ACH achieves 0.0536)."),
        ("Q37: What is average CH lifetime?", "Mean continuous duration in seconds a vehicle retains CH status (MAL-ACH achieves 8.57s)."),
        ("Q38: What physical packet transmission delay is used?", "85.33 microseconds for a 512-bit DSRC safety packet at 6 Mbps."),
        ("Q39: What end-to-end V2V delay was achieved?", "49.92 microseconds in dense 500-vehicle traffic."),
        ("Q40: What effective throughput was achieved?", "7.17 Kbps nominal delivery rate per vehicle flow."),

        # Research-Level (41-50)
        ("Q41: Why is Modularity negative in scenario 1000_10?", "The peak snapshot has 34 active vehicles with 20 isolated nodes (degree 0). Partitioning sparse graphs with isolated nodes yields Q < 0."),
        ("Q42: Why does GCN achieve higher modularity than DANMF in dense traffic?", "GCN convolves purely over binary graph edges A, maximizing topological community cuts. DANMF trades modularity for velocity homogeneity."),
        ("Q43: Why does MAL-ACH experience higher CHCR in scenario 100_25?", "At 25 m/s (90 km/h), vehicle positions change rapidly. MAL-ACH actively replaces CHs whose LET decays to prevent packet drops, sacrificing election frequency for low delay."),
        ("Q44: What random seeds were used for ablation studies?", "5 random seeds: 42, 123, 456, 789, 1024."),
        ("Q45: What is zero-shot cross-scenario evaluation?", "Models trained on source domain 100_10 were evaluated without fine-tuning on target domains 100_25 (speed) and 500_10 (density)."),
        ("Q46: Why is Lowest-ID's low CHCR misleading?", "Vehicle IDs in SUMO simulations are static integers assigned at creation that never change. Lowest-ID's stability is a static ID artifact."),
        ("Q47: What are the primary implementation limitations?", "Omnidirectional 100m range without multipath fading modeling, 2D planar kinematics, fixed K=4 clustering."),
        ("Q48: What is the novelty of your work?", "Combining Deep Non-Negative Matrix Factorization with Kinematic Pairwise Self-Attention (DANMF+Attn) and formulating MAL-ACH with exact kinematic LET and adaptive hysteresis."),
        ("Q49: What would you do in a future research phase?", "Implement dynamic density-based K selection, 3D ray-tracing radio channels, and online real-time stream clustering."),
        ("Q50: Single sentence conclusion of your major project?", "DANMF+Attention delivers superior feature separability (S=0.5983), while MAL-ACH maximizes leader lifetime (8.57s) and minimizes V2V latency (49.92 us).")
    ]

    for q, a in viva_50:
        story.append(Paragraph(f"<b>{q}</b>", h3_style))
        story.append(Paragraph(a, body_style))

    # ------------------------------------------------------------------
    # PART 22 — FINAL ONE-PAGE REVISION SHEET
    # ------------------------------------------------------------------
    story.append(Spacer(1, 10))
    story.append(Paragraph("PART 22 — FINAL ONE-PAGE REVISION SHEET", part_style))

    rev_master = """
    <b>MASTER REVISION CHEAT SHEET:</b><br/>
    • <b>Title:</b> Graph Neural Network-Based Clustering & Adaptive Cluster Head Selection in VANETs<br/>
    • <b>Problem:</b> High CH instability (CHCR > 2.0, lifetime < 2.5s) caused by static degree selection of intersection hub nodes.<br/>
    • <b>Reference Paper:</b> VAST-GCN (IJNDC 2025) — 3-branch spatial-temporal GCN with Degree Centrality.<br/>
    • <b>Improved Baseline:</b> DANMF+Attention — Reconstructs kinematic target matrix $S_{ij} = A_{ij} \exp(-\alpha|v_i-v_j| - \beta(1-\cos\Delta\theta))$.<br/>
    • <b>Proposed Enhancement:</b> MAL-ACH — Composite scoring ($\text{Score} = 0.35\text{LET} + 0.25\text{Conn} + 0.20\text{DANMF} + 0.10\text{Cent} + 0.10\text{Life}$) + Adaptive Hysteresis ($\Delta_h=0.18$) + 80% Reachability constraint.<br/>
    • <b>Key Results:</b><br/>
      - <i>Silhouette Score (S):</i> DANMF+Attn = <b>0.5983</b> vs GCN = 0.2700 vs VAST-GCN = 0.2622 ($2.5\times$ Win!).<br/>
      - <i>Davies-Bouldin (DB):</i> DANMF+Attn = <b>0.4817</b> vs GCN = 1.2406 ($55\%$ Lower!).<br/>
      - <i>V2V Delay:</i> MAL-ACH = <b>49.92 &mu;s</b> in 500_10.<br/>
      - <i>CH Lifetime:</i> MAL-ACH = <b>8.57 seconds</b> (vs MOBIC 2.05s, WCA 2.40s).<br/>
      - <i>Dynamic Stability:</i> DANMF+Attn = <b>99.16%</b> co-clustering stability in 1000_10.<br/>
    • <b>Key Limitations:</b> Fixed 100m range, 2D planar kinematics, fixed K=4 clusters, sparse active window in 1000_10 (20 isolated nodes $\to Q < 0$).
    """
    story.append(Paragraph(rev_master, callout_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Master Study PDF built successfully: {pdf_filename}")

if __name__ == "__main__":
    build_master_guide_pdf()
