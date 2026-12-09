# Manuscript Content Audit

## Deliverables

- `VANET_Complete_Project_Draft.docx`
- `VANET_Complete_Project_Draft.pdf`
- `Experimental_Results_Validation.md`
- `Manuscript_Content_Audit.md`

## Coverage checklist

| Requirement | Status | Evidence in manuscript |
|---|---|---|
| Project title and four authors | Complete | Front matter |
| Abstract and keywords | Complete | Front matter |
| Table of contents | Complete | Front matter |
| Lists of figures, tables, abbreviations | Complete | Front matter |
| Chapters 1--9 | Complete | Numbered chapter headings |
| VANET background and clustering motivation | Complete | Chapter 1 |
| Literature review and model comparison | Complete | Chapter 2 |
| Proposed architecture and workflow | Complete | Chapter 3 |
| SUMO, preprocessing, graph construction, and scripts | Complete | Chapter 4 |
| GCN, MixHopGCN, VAST-GCN, DANMF+Attn | Complete | Chapter 5 |
| Training and loss functions | Complete | Chapter 5 |
| Testing protocol and metrics | Complete | Chapter 6 |
| Multi-seed, ablation, temporal, and zero-shot evidence | Complete | Chapters 6--7 |
| Silhouette, modularity, DB, CHCR, lifetime, connectivity | Complete | Chapters 6--7 |
| Limitations and future scope | Complete | Chapter 8 |
| Conclusion | Complete | Chapter 9 |
| At least 12 references | Complete | 15 references |
| Numbered equations and algorithm description | Complete | Chapter 3 |
| Architecture and result figures | Complete | 10 numbered figures |
| Descriptive tables | Complete | 8 listed table groups |

## Page and rendering audit

- Final PDF page count: 24 pages.
- PDF pages were rasterized with Poppler and visually inspected for clipping, overlap, unreadable figures, and footer placement.
- Figures are embedded from the project repository; no decorative stock images were added. The results section is intentionally limited to three high-value comparisons: silhouette separation, MAL-ACH CH stability, and zero-shot transfer.
- The DOCX contains the same chapter content, tables, equations, and figures as the PDF source build.

## Accuracy audit

- Code-verified MAL-ACH weights are used instead of the earlier four-term shorthand.
- Analytical communication proxies are labelled as proxies.
- Nominal demand is distinguished from common active vehicles.
- The corrected temporal pass is identified as evaluation-only.
- No unsupported packet-level, hardware, or universal-performance claim is included.
