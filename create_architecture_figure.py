from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'Proposed_Architecture_VANET.png'
W, H = 2400, 1350
BG = '#F8FAFC'
NAVY = '#17324D'
TEAL = '#1F6B6A'
BLUE = '#2F6B9A'
ORANGE = '#E66A2C'
INK = '#1D2939'
MUTED = '#526173'
LIGHT = '#EAF0F6'
LIGHT_ORANGE = '#FFF0E8'
WHITE = '#FFFFFF'

font_dir = Path('C:/Windows/Fonts')
def font(size, bold=False):
    name = 'arialbd.ttf' if bold else 'arial.ttf'
    return ImageFont.truetype(str(font_dir / name), size)

img = Image.new('RGB', (W, H), BG)
d = ImageDraw.Draw(img)

d.text((90, 58), 'Proposed Architecture', font=font(58, True), fill=NAVY)
d.line((90, 145, W-90, 145), fill='#C9D5E2', width=3)
d.text((90, 178), 'SUMO mobility  ->  kinematic graph learning  ->  clustering  ->  mobility-aware cluster-head evaluation', font=font(27), fill=MUTED)

steps = [
    ('1', 'SUMO mobility', ['FCD snapshots', 'x, y, speed, angle', '5-step temporal window'], TEAL, LIGHT),
    ('2', 'Graph features', ['distance <= 100 m', 'binary adjacency A', 'acceleration + neighbor changes'], BLUE, LIGHT),
    ('3', 'Embedding models', ['GCN', 'MixHopGCN', 'VAST-GCN / DANMF+Attn'], TEAL, LIGHT),
    ('4', 'Clustering metrics', ['embeddings in R^(N x 8)', 'K-Means k = 2...6', 'Q, silhouette, DB, density'], BLUE, LIGHT),
    ('5', 'Cluster heads', ['degree baselines', 'MAL-ACH proposed path', 'LET + connectivity + community'], ORANGE, LIGHT_ORANGE),
    ('6', 'Temporal metrics', ['CHCR and CH lifetime', 'connectivity', 'delay / throughput proxies'], ORANGE, LIGHT_ORANGE),
]

left, top, bw, bh, gap = 90, 300, 330, 310, 55
for i, (num, title, lines, head, body) in enumerate(steps):
    x = left + i * (bw + gap)
    d.rounded_rectangle((x, top, x+bw, top+bh), radius=22, fill=body, outline='#C8D4E0', width=3)
    d.rounded_rectangle((x, top, x+bw, top+78), radius=22, fill=head)
    d.rectangle((x, top+50, x+bw, top+78), fill=head)
    d.ellipse((x+22, top+18, x+66, top+62), fill=WHITE)
    d.text((x+44, top+40), num, font=font(24, True), fill=head, anchor='mm')
    d.text((x+86, top+20), title, font=font(27, True), fill=WHITE)
    y = top + 112
    for line in lines:
        d.ellipse((x+28, y+10, x+40, y+22), fill=head)
        d.text((x+58, y), line, font=font(22), fill=INK)
        y += 56
    if i < len(steps)-1:
        ax = x + bw + 8
        ay = top + bh//2
        d.line((ax, ay, ax+gap-20, ay), fill='#9AACBD', width=6)
        d.polygon([(ax+gap-20, ay-12), (ax+gap, ay), (ax+gap-20, ay+12)], fill='#9AACBD')

box = (90, 720, W-90, 1005)
d.rounded_rectangle(box, radius=24, fill='#EEF4F8', outline='#C8D4E0', width=3)
d.text((130, 765), 'MAL-ACH score used by the implementation', font=font(31, True), fill=NAVY)
d.text((130, 828), '0.35 LET  +  0.25 connectivity  +  0.20 DANMF community  +  0.10 centrality  +  0.10 lifetime', font=font(27, True), fill=TEAL)
d.text((130, 888), 'Adaptive safeguard: retain the incumbent only when reachability is at least 80% and the score margin is within the local hysteresis threshold.', font=font(23), fill=INK)
d.text((130, 932), 'The 15-step ablation evaluator applies the same mobility model to compare CHCR, lifetime, delay, and throughput proxies.', font=font(23), fill=MUTED)

d.line((90, 1110, W-90, 1110), fill='#C9D5E2', width=3)
d.text((90, 1150), 'Implementation-aligned architecture | Communication range Rc = 100 m | Five-seed clustering artifacts: 42, 123, 456, 789, 1024', font=font(22), fill=MUTED)
d.text((90, 1200), 'Proposed path: kinematic DANMF+Attn embeddings -> K-Means communities -> MAL-ACH cluster heads -> temporal stability metrics', font=font(22, True), fill=NAVY)

img.save(OUT, dpi=(300, 300))
print(OUT)
