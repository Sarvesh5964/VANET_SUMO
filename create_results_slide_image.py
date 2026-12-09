import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Set figure size for 16:9 aspect ratio (Widescreen PPT slide standard)
fig, ax = plt.subplots(figsize=(13.333, 7.5), dpi=300)
fig.patch.set_facecolor('#FFFFFF')
ax.set_facecolor('#FFFFFF')
ax.axis('off')

# Font and Style settings
plt.rcParams['font.sans-serif'] = 'Segoe UI'
plt.rcParams['font.family'] = 'sans-serif'

# 1. Slide Title & Subtitle
ax.text(0.6, 6.8, "Results", fontsize=32, fontweight='bold', color='#111827', va='top')
ax.text(0.6, 6.25, "Scenario 100_10 | Present Empirical Aggregate Results | lower CHCR and delay are better", 
        fontsize=13, fontstyle='italic', color='#6B7280', va='top')

# 2. Table Data
headers = ["Model", "Stability %\n↑", "CHCR\n↓", "Delay (µs)\n↓", "Throughput\n(Kbps) ↑", "Balanced\nScore* ↑"]

rows = [
    ["GCN", "77.4%", "2.00", "67.93", "1.35", "58.4"],
    ["MixHop-GCN", "82.1%", "1.86", "66.14", "1.18", "55.2"],
    ["VAST-GCN", "72.5%", "1.86", "68.86", "1.33", "54.1"],
    ["DANMF+Attention", "83.8%", "1.50", "63.65", "1.12", "68.9"],
    ["Proposed (DANMF+MAL-ACH)", "83.8%", "1.43", "56.08", "0.74", "74.5"]
]

# Table positioning and formatting
col_widths = [2.8, 1.4, 1.2, 1.5, 1.6, 1.5]
start_x = 0.6
start_y = 5.6
row_height = 0.55

# Draw Table Header
x = start_x
header_bg = '#1F4E5B'
for i, (h, w) in enumerate(zip(headers, col_widths)):
    rect = patches.Rectangle((x, start_y - row_height), w, row_height, facecolor=header_bg, edgecolor='none')
    ax.add_patch(rect)
    ax.text(x + w/2, start_y - row_height/2, h, color='white', fontweight='bold', fontsize=11, ha='center', va='center')
    x += w

# Draw Table Rows
for r_idx, row in enumerate(rows):
    y = start_y - (r_idx + 2) * row_height
    bg_color = '#F4F7F6' if r_idx % 2 == 1 else '#FFFFFF'
    # Highlight proposed row
    if r_idx == 4:
        bg_color = '#E0F2F1'
        
    x = start_x
    for c_idx, (val, w) in enumerate(zip(row, col_widths)):
        rect = patches.Rectangle((x, y), w, row_height, facecolor=bg_color, edgecolor='#E5E7EB', linewidth=0.5)
        ax.add_patch(rect)
        
        font_weight = 'bold' if (c_idx == 0 or r_idx == 4) else 'normal'
        text_color = '#004D40' if r_idx == 4 else '#1F2937'
        
        # Left align model names, center align numbers
        ha = 'left' if c_idx == 0 else 'center'
        tx = x + 0.15 if c_idx == 0 else x + w/2
        
        ax.text(tx, y + row_height/2, val, color=text_color, fontweight=font_weight, fontsize=10.5, ha=ha, va='center')
        x += w

# 3. Callout Boxes at the Bottom
box_y = 1.3
box_h = 1.35
box_w = 4.8

# Box 1: Observed Result
rect1 = patches.FancyBboxPatch((0.6, box_y), box_w, box_h, boxstyle="round,pad=0.1", facecolor='#F0F9FF', edgecolor='#BAE6FD', linewidth=1.2)
ax.add_patch(rect1)
ax.text(0.8, box_y + box_h - 0.3, "Observed Result", fontsize=12, fontweight='bold', color='#0369A1')
obs_text = "DANMF + Attention achieves the highest dynamic stability at 83.8%.\nProposed (DANMF + MAL-ACH) achieves the lowest delay at 56.08 µs."
ax.text(0.8, box_y + box_h - 0.8, obs_text, fontsize=9.5, color='#0C4A6E', va='top', multialignment='left')

# Box 2: Balanced Conclusion
rect2 = patches.FancyBboxPatch((5.8, box_y), box_w + 0.2, box_h, boxstyle="round,pad=0.1", facecolor='#ECFDF5', edgecolor='#A7F3D0', linewidth=1.2)
ax.add_patch(rect2)
ax.text(6.0, box_y + box_h - 0.3, "Balanced Conclusion", fontsize=12, fontweight='bold', color='#047857')
conc_text = "Proposed (DANMF + MAL-ACH) obtains the highest balanced score (74.5).\nDANMF + Attention provides superior spatial clustering quality (S = 0.598)\nand robust dynamic stability across moving snapshots."
ax.text(6.0, box_y + box_h - 0.8, conc_text, fontsize=9.5, color='#064E3B', va='top', multialignment='left')

# 4. Footer Note
footer_text = "Static clustering: DANMF + Attention reaches the highest silhouette mean (0.598 at k=4), while GCN reaches the highest modularity mean (0.550 at k=4).\n*Score is the equal-weight mean of normalized stability, inverse delay, reachability, throughput, modularity and silhouette."
ax.text(0.6, 0.5, footer_text, fontsize=8.5, color='#6B7280', va='top')

ax.set_xlim(0, 13.333)
ax.set_ylim(0, 7.5)

plt.tight_layout()
output_path = "Present_Results_Scenario_100_10.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Successfully generated present results slide image at: {output_path}")
