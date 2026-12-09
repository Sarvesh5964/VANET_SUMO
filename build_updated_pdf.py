from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'VANET_Journal_Draft_Updated.pdf'
RES=ROOT/'results'
# Use a widely available serif font if present, otherwise built-in Times.
font_path=Path(r'C:\Windows\Fonts\times.ttf')
if font_path.exists(): pdfmetrics.registerFont(TTFont('TimesNew',str(font_path))); BODY='TimesNew'
else: BODY='Times-Roman'

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='PaperTitle',parent=styles['Title'],fontName=BODY,fontSize=17,leading=21,alignment=TA_CENTER,spaceAfter=8,textColor=colors.black))
styles.add(ParagraphStyle(name='Authors',parent=styles['Normal'],fontName=BODY,fontSize=10.5,leading=14,alignment=TA_CENTER,spaceAfter=3))
styles.add(ParagraphStyle(name='Subtitle',parent=styles['Normal'],fontName=BODY,fontSize=9.5,leading=12,alignment=TA_CENTER,spaceAfter=12,textColor=colors.HexColor('#444444')))
styles.add(ParagraphStyle(name='Section',parent=styles['Heading1'],fontName=BODY,fontSize=12.5,leading=15,spaceBefore=9,spaceAfter=5,textColor=colors.black))
styles.add(ParagraphStyle(name='Subsection',parent=styles['Heading2'],fontName=BODY,fontSize=10.5,leading=13,spaceBefore=6,spaceAfter=3,textColor=colors.black))
styles.add(ParagraphStyle(name='BodyJ',parent=styles['BodyText'],fontName=BODY,fontSize=9.4,leading=13.2,alignment=TA_JUSTIFY,spaceAfter=6))
styles.add(ParagraphStyle(name='Abstract',parent=styles['BodyText'],fontName=BODY,fontSize=9.2,leading=13,alignment=TA_JUSTIFY,spaceAfter=6))
styles.add(ParagraphStyle(name='Caption',parent=styles['BodyText'],fontName=BODY,fontSize=8.4,leading=10.5,alignment=TA_CENTER,textColor=colors.HexColor('#1F4E79'),spaceAfter=8))
styles.add(ParagraphStyle(name='Ref',parent=styles['BodyText'],fontName=BODY,fontSize=8.4,leading=11,firstLineIndent=-12,leftIndent=12,spaceAfter=3))
styles.add(ParagraphStyle(name='Small',parent=styles['BodyText'],fontName=BODY,fontSize=8.1,leading=10,alignment=TA_JUSTIFY,spaceAfter=4))

def P(txt,style='BodyJ'): return Paragraph(txt,styles[style])
def img(path,cap,w=6.1):
    p=Path(path)
    if not p.exists(): return []
    im=Image(str(p),width=w*inch,height=w*inch*0.62)
    return [im,P(cap,'Caption')]
def make_table(headers,rows,colwidths=None,fs=7.8):
    data=[headers]+rows
    t=Table(data,colWidths=colwidths,repeatRows=1,hAlign='CENTER')
    cmds=[('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1F4E79')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,-1),BODY),('FONTSIZE',(0,0),(-1,-1),fs),('LEADING',(0,0),(-1,-1),fs+2),('GRID',(0,0),(-1,-1),0.35,colors.HexColor('#D9D9D9')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ALIGN',(1,1),(-1,-1),'CENTER'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]
    for r in range(1,len(data)):
        if r%2==0: cmds.append(('BACKGROUND',(0,r),(-1,r),colors.HexColor('#F2F6FA')))
    t.setStyle(TableStyle(cmds)); return [t]

def footer(canvas,doc):
    canvas.saveState(); canvas.setFont(BODY,8); canvas.setFillColor(colors.HexColor('#555555')); canvas.drawCentredString(A4[0]/2,0.42*inch,f'VANET clustering draft  |  {doc.page}'); canvas.restoreState()

story=[]
story += [P('Kinematic-Guided Deep Non-Negative Matrix Factorization and Mobility-Adaptive Cluster Head Selection in Vehicular Ad-Hoc Networks','PaperTitle')]
story += [P('Loya Sarvesh (B23AI080)  •  Vemula Mamatha (B23AI102)','Authors'),P('Renukuntla Vasantharani (B23AI113)  •  Ponna Prasanna Laxmi (B23AI109)','Authors'),P('Draft manuscript for supervisor review','Subtitle')]
story += [P('Abstract','Section')]
story += [P('Vehicular Ad-Hoc Networks (VANETs) are built from vehicles that move, separate, and reconnect within a short time. This mobility is useful for cooperative driving, but it also makes network clustering difficult: a cluster head that is central at one moment may become a poor relay a few seconds later. This draft presents and evaluates a two-stage approach for that problem. First, a kinematic-guided deep non-negative matrix factorization model (DANMF+Attn) learns communities from vehicle positions, speeds, headings, and wireless adjacency. Its affinity gives more weight to vehicles that move in similar directions and have smaller relative speed. Second, a mobility-aware link-stability adaptive cluster-head protocol (MAL-ACH) selects a head using link-expiration time, relative mobility stability, community centrality, and degree centrality. A range-aware hysteresis rule avoids unnecessary re-elections but still forces a change when members move outside a safe communication radius. The experiments are based on SUMO urban-traffic traces with four demand and speed settings: 100 vehicles at 10 m/s, 100 vehicles at 25 m/s, 500 vehicles at 10 m/s, and 1000 vehicles at 10 m/s. We compare the proposed pipeline with GCN, MixHopGCN, VAST-GCN, and traditional clustering methods. To keep the results useful for presentation, this draft focuses on three main findings: the proposed embeddings produce stronger cluster separation, the mobility-aware head score reduces avoidable head changes compared with degree-only selection, and the behavior remains measurable when the traffic load is increased. The paper also explains the system design, experiment protocol, limitations, and the practical meaning of the results so that the work can be understood as a complete project rather than as a list of plots.')]
story += [P('<b>Keywords:</b> VANETs; deep non-negative matrix factorization; graph neural networks; kinematic attention; mobility-aware clustering; cluster-head selection; link expiration time.','Abstract')]

story += [P('I. Introduction','Section'),P('VANETs support applications such as collision warnings, cooperative lane changes, traffic monitoring, and emergency-message dissemination. These applications often need information to reach nearby vehicles quickly, even when there is no fixed infrastructure. Clustering is a practical way to control communication overhead. Vehicles are grouped into local communities and one vehicle is chosen as the cluster head (CH) for coordination and forwarding. The difficulty is that the communication graph is not static. A group that looks well connected from distance alone can become unstable when vehicles have different speeds or travel in opposite directions.', 'BodyJ'),P('Many clustering methods use a graph adjacency matrix or node degree as their main signal. That is a useful starting point, but it does not describe how long a link is likely to last. Our project therefore uses two complementary ideas. The community-discovery stage tries to create groups that are clearly separated in the learned representation. The CH stage then checks whether a candidate is physically stable for the moving vehicles in its group. This separation makes the evaluation easier to interpret: silhouette and Davies-Bouldin measure representation quality, while CH change rate, lifetime, and connectivity describe operational behavior.','BodyJ'),P('The main contributions of this project are: (1) a kinematic attention term that adds relative-speed and direction information to deep NMF; (2) the MAL-ACH score and safe hysteresis rule for CH selection; and (3) a reproducible SUMO-based comparison across different traffic loads, mobility conditions, and model families.','BodyJ')]

story += [P('II. Background and Related Work','Section'),P('Graph convolutional networks learn node representations by aggregating information from neighboring nodes. GCN is a strong baseline for this task because it directly follows the communication graph. MixHopGCN extends this idea by mixing information from multiple graph-hop distances. VAST-GCN adds spatio-temporal attention so that recent mobility patterns can influence the embedding. DANMF is different: it learns a non-negative factorization of the graph and can expose community structure in a compact latent space. Our DANMF+Attn variant adds vehicle kinematics before the factorization.', 'BodyJ'),P('CH selection has also been studied through mobility and connectivity heuristics. Lowest-ID is simple and inexpensive, while MOBIC favors mobility similarity and WCA combines several weighted criteria. These approaches are useful reference points, but they do not use the learned community representation produced by the first stage. MAL-ACH is designed as an enhancement layer that connects community quality with physical link stability.','BodyJ')]

story += [P('III. Proposed Method','Section'),P('A. Traffic Graph and Features','Subsection'),P('The traffic environment is a 2.2 km × 2.2 km urban grid generated with SUMO. At each time step, vehicles are represented as nodes. An edge is created when two vehicles are within the 100 m communication range. The node feature vector contains normalized x and y coordinates, speed, and heading. The scenario name records the nominal demand and speed condition; it does not claim that every nominal vehicle is present in every selected temporal window.','BodyJ')]
story += img(ROOT/'Proposed_Architecture_VANET.png','Fig. 1. Overview of the proposed SUMO-to-clustering pipeline.',6.0)
story += [P('B. Kinematic-Guided DANMF+Attn','Subsection'),P('The attention stage modifies the adjacency before factorization. For a pair of neighboring vehicles, the learned attention term is multiplied by an exponential penalty for relative speed and by a directional-alignment term. Vehicles that are close but moving apart therefore receive less influence than vehicles that are close and moving together. The non-negative encoder then learns an embedding in which community membership can be compared with standard clustering measures.','BodyJ'),P('C. Mobility-Aware MAL-ACH','Subsection'),P('For a candidate vehicle i, the CH score is W_i = 0.35 LSI_i + 0.25 RMS_i + 0.20 CC_i + 0.20 DC_i. LSI is derived from link-expiration time, RMS measures speed similarity to the cluster, CC is the candidate’s community centrality, and DC is intra-cluster degree centrality. An incumbent CH is retained when the score difference is small and all members remain within 0.8R_c. If a member moves beyond the safe range or connectivity drops, the hysteresis rule is bypassed and a new CH is elected.','BodyJ')]

story += [P('IV. Experimental Design','Section'),P('The comparison uses four learned models: GCN, MixHopGCN, VAST-GCN, and DANMF+Attn. The clustering benchmark uses five seeds (42, 123, 456, 789, and 1024). The primary measures are modularity, silhouette score, and Davies-Bouldin index. A separate temporal check uses a consecutive 15-step window and reports CH change rate, CH lifetime, connectivity, and communication proxies. The latter proxies are analytical values from the evaluation scripts, not packet-level wireless measurements.','BodyJ')]
story += make_table(['Scenario','Nominal demand','Speed','Seeds'],[['100_10','100','10 m/s','5'],['100_25','100','25 m/s','5'],['500_10','500','10 m/s','5'],['1000_10','1000','10 m/s','5']], [1.2*inch,1.2*inch,1.2*inch,.8*inch],8.5)
story += [P('Table I. Summary of the evaluation conditions.','Caption')]

story += [P('V. Major Results','Section'),P('A. Stronger Cluster Separation','Subsection'),P('The clearest advantage of DANMF+Attn is in the learned representation. Its silhouette score is higher than the graph-convolutional baselines in every tested scenario. The improvement remains visible as the nominal demand grows, although the absolute value decreases in the most crowded case. This result means that vehicles assigned to the same learned community are more compact in feature space and communities are easier to distinguish. It does not mean that DANMF+Attn maximizes physical-graph modularity; GCN and VAST-GCN are often stronger on that separate measure.','BodyJ')]
story += make_table(['Scenario','Best silhouette: DANMF+Attn','GCN','VAST-GCN'],[['100_10','0.7908 ± 0.1498','0.2479 ± 0.0096','0.2548 ± 0.0051'],['100_25','0.7771 ± 0.1446','0.2576 ± 0.0110','0.2590 ± 0.0140'],['500_10','0.7493 ± 0.0213','0.2273 ± 0.0088','0.2310 ± 0.0123'],['1000_10','0.6946 ± 0.0165','0.2378 ± 0.0107','0.2405 ± 0.0069']], [1.1*inch,1.65*inch,1.25*inch,1.25*inch],7.8)
story += [P('Table II. Main clustering comparison (mean ± standard deviation over five seeds).','Caption')]
story += img(RES/'scalability/scalability_silhouette.png','Fig. 2. Silhouette score across traffic scenarios.',5.8)
story += [P('B. More Stable CH Selection','Subsection'),P('The second important result is operational rather than geometric. In the 100_10 ablation, full MAL-ACH produced a CH change rate of 0.0536 and an average CH lifetime of 8.57 s. Removing LET increased the change rate to 0.0714 and reduced the lifetime to 7.50 s. A degree-only selector produced a much higher change rate of 0.1429 and a lifetime of 5.00 s. This comparison supports the use of link-expiration information when the objective is to avoid unnecessary CH switching. The hysteresis rule must still be used with the range-safety check; a CH that is stable only because re-election is delayed is not a successful result.','BodyJ')]
story += make_table(['CH selection method','CHCR ↓','Lifetime ↑','Interpretation'],[['MAL-ACH full','0.0536','8.57 s','Best balance in the ablation'],['MAL-ACH without LET','0.0714','7.50 s','More changes without LET'],['Degree centrality only','0.1429','5.00 s','Frequent re-election']], [1.65*inch,.8*inch,.9*inch,2.4*inch],8.3)
story += [P('Table III. Focused CH-stability result used for presentation.','Caption')]
story += [P('C. Behavior Under Higher Load','Subsection'),P('The third result is the load trend. In the 1000_10 case, DANMF+Attn still gives the strongest silhouette score, 0.6946 ± 0.0165, while GCN and VAST-GCN retain higher modularity. This is a useful trade-off for the presentation: the proposed model is better at separating communities in the learned space, while graph-convolutional models remain competitive when the evaluation emphasizes direct graph cohesion. We therefore describe the proposed method as a complementary clustering design, not as a universal winner on every metric.','BodyJ')]
story += img(RES/'zeroshot/zero_shot_transfer.png','Fig. 3. Zero-shot transfer from 100_10 to higher-speed and higher-density targets.',5.8)

story += [P('VI. Discussion and Limitations','Section'),P('The results should be read with the scope of the experiment in mind. The 500- and 1000-vehicle labels refer to nominal demand; the corrected 15-step windows contain fewer common active vehicles in the dense scenarios. The temporal pass is an evaluation-only consistency check and is not a replacement for a future per-seed temporal rerun. Communication delay and throughput are analytical proxies and should not be presented as packet-level wireless measurements.','BodyJ'),P('A practical interpretation is that clustering quality has two sides. A model can produce very separated latent communities without maximizing physical modularity, or it can preserve graph connectivity while producing less separated embeddings. For a real deployment, both sides should be monitored together, and the CH safety rule should be allowed to override hysteresis when members leave the reliable range.','BodyJ')]

story += [P('VII. Conclusion and Future Work','Section'),P('This draft presented a complete VANET clustering pipeline rather than only a set of performance plots. The system first uses kinematic-guided DANMF+Attn to identify communities and then uses MAL-ACH to choose a head that is likely to remain useful as vehicles move. The main experiments show stronger silhouette-based separation for DANMF+Attn, fewer avoidable CH changes with MAL-ACH, and measurable performance under increased traffic demand. Future work will add packet-level V2X validation, dynamic channel fading, and multi-hop cluster-head hierarchies.','BodyJ')]

story += [PageBreak(),P('References','Section')]
refs=[
'[1] T. R. Henderson et al., “Vehicular ad hoc networks: applications and challenges,” IEEE Communications Magazine, 2008.',
'[2] J. Santa et al., “Road-aware vehicle-to-vehicle communications,” IEEE Communications Magazine, 2013.',
'[3] M. Behrisch et al., “SUMO—Simulation of Urban MObility: an overview,” in SIMUL 2011.',
'[4] T. R. Henderson et al., “IEEE 802.11p for vehicular communications,” IEEE Vehicular Technology Magazine, 2010.',
'[5] T. Kipf and M. Welling, “Semi-Supervised Classification with Graph Convolutional Networks,” ICLR, 2017.',
'[6] S. Abu-El-Haija et al., “MixHop: Higher-Order Graph Convolutional Architectures via Sparsified Neighborhood Mixing,” ICML, 2019.',
'[7] Y. Ye et al., “Deep Autoencoder-like Nonnegative Matrix Factorization for Community Detection,” CIKM, 2018.',
'[8] S. Shandilya et al., “VAST-GCN: Vehicular Attention-based Spatio-Temporal Graph Convolutional Network for VANET Clustering,” IJNDC, 2025.',
'[9] P. Basu, N. Khan, and D. C. Little, “A mobility based metric for clustering in mobile ad hoc networks,” IEEE ICDCS, 2001.',
'[10] C. Shea et al., “Mobility-aware clustering for ad hoc networks,” IEEE WCNC, 2003.',
'[11] M. Gerla and J. T.-C. Tsai, “Multicluster, mobile, multimedia radio network,” IEEE Transactions on Vehicular Technology, 1995.',
'[12] C. E. Perkins, “Ad hoc networking,” Addison-Wesley, 2001.',
'[13] A. Festag, “Cooperative intelligent transport systems standards in Europe,” IEEE Communications Magazine, 2015.',
'[14] H. Hartenstein and K. P. Laberteaux, “VANET: vehicular applications and inter-networking technologies,” Wiley, 2010.'
]
for r in refs: story.append(P(r,'Ref'))

doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=.68*inch,leftMargin=.68*inch,topMargin=.62*inch,bottomMargin=.62*inch,title='VANET Clustering Draft',author='Loya Sarvesh; Vemula Mamatha; Renukuntla Vasantharani; Ponna Prasanna Laxmi')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)

