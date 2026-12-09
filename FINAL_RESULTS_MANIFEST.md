# Final Results Manifest

Computational results are frozen for manuscript writing. No retraining or architecture changes are part of this
manifest.

## Included evidence

- Five-seed clustering, ablation, and zero-shot artifacts already present in `results/` and `simulation/dataset/`.
- Corrected evaluation-only temporal CSVs in `simulation/dataset/evaluation_only_corrected_15step/`.
- Scenario-labeled combined temporal CSV: `simulation/dataset/evaluation_only_corrected_15step/temporal_15step_all_scenarios_labeled.csv`.
- Corrected temporal figures in `results/<scenario>/plots_evaluation_only_15step/`.
- Paper draft: `PAPER_DRAFT.md`.
- Pre-edit paper backup: `PAPER_DRAFT_before_evidence_fix.md`.

## Corrected temporal windows

| Scenario | Window | Common active vehicles | Rows |
|---|---:|---:|---:|
| 100_10 | 5--19 | 100 | 5 |
| 100_25 | 3--17 | 100 | 5 |
| 500_10 | 378--392 | 166 | 5 |
| 1000_10 | 19--33 | 995 | 5 |

The corrected temporal pass reused saved embeddings, used seed 42 as the exported checkpoint identifier, and did not
rerun model training. Dynamic temporal results are not represented as corrected evidence in the paper.
