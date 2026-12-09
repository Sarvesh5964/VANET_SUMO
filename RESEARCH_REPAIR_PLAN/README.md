# Research Evidence Repair Plan

This folder explains the issues found during the project audit and the exact order to resolve them before final paper writing. It is a tracking guide only: it does not replace or modify the existing source code, datasets, checkpoints, results, figures, or manuscript.

## Current status

**Final paper verdict: hold paper writing until the protocol and evidence issues below are resolved or explicitly narrowed in the paper.** Existing results are useful and should be preserved. The corrected 15-step evaluation is also useful, but it is a saved-checkpoint evaluation-only result, not a five-seed temporal study.

## Issues to resolve

### 1. `500_10` and `1000_10` are not controlled 10 m/s scenarios

The current exported traces reach approximately 18.33 m/s (`500_10`) and 18.31 m/s (`1000_10`). Their route inputs do not set a 10 m/s vehicle speed limit. Therefore, those scenario names cannot support a claim that the experiments were conducted at 10 m/s.

Evidence:

- [`simulation/routes500.rou.xml`](../simulation/routes500.rou.xml)
- [`simulation/routes1000_concurrent.rou.xml`](../simulation/routes1000_concurrent.rou.xml)
- [`simulation/dataset/500_10.csv`](../simulation/dataset/500_10.csv)
- [`simulation/dataset/1000_10.csv`](../simulation/dataset/1000_10.csv)

Fix: set and verify an explicit vehicle type speed limit of 10 m/s, regenerate the affected SUMO routes/traces and CSVs, then rerun every result that depends on those traces. Record the actual observed speed range in the final manifest. If those scenarios are not regenerated, exclude them from claims describing 10 m/s conditions or relabel them truthfully using their actual protocol.

### 2. Manuscript feature description says four inputs; implementation uses six

The implemented input vector is `[x, y, speed, angle, acceleration, neighbor_changes]`. The current manuscript describes only `[x, y, speed, angle]` in its method section. Current model training derives the graph-model input dimension from the six-feature temporal dataset; DANMF explicitly uses six inputs.

Evidence:

- [`simulation/dataset_temporal.py`](../simulation/dataset_temporal.py) constructs six features.
- [`simulation/train_models.py`](../simulation/train_models.py) derives model input size from the dataset.
- [`simulation/train_danmf.py`](../simulation/train_danmf.py) configures DANMF with six features.
- [`PAPER_DRAFT.md`](../PAPER_DRAFT.md) describes four features in the method section.

Fix: retain the six-feature implementation and update the manuscript and project README wherever feature inputs are described, including equations, model descriptions, figures/captions, and reproducibility notes. Do not describe the existing six-feature results as four-feature results. A four-feature study would be a separate experiment requiring retraining and regenerating all dependent evidence.

### 3. MAL-ACH ablation repeats one embedding across nominal seeds

The MAL-ACH ablation iterates through seed values while reusing the cached DANMF embedding/labels from the first seed. The saved MAL-ACH ablation CSV therefore reports zero standard deviation, which is not evidence of independent five-seed variation.

Evidence:

- [`simulation/run_ablation.py`](../simulation/run_ablation.py), MAL-ACH ablation loop.
- [`simulation/dataset/ablation/mal_ach_ablation_100_10.csv`](../simulation/dataset/ablation/mal_ach_ablation_100_10.csv).

Fix: evaluate each MAL-ACH ablation variant using the DANMF embedding and labels produced by that same seed. Save per-seed measurements, then compute mean and standard deviation from those distinct measurements. Update the manuscript's seed/ablation claims from the corrected outputs.

### 4. Existing project README is stale and inconsistent

The project-level [`README.md`](../README.md) includes older result tables and descriptions that conflict with the four-scenario, multi-seed manuscript and corrected temporal evidence. Its methodology also describes four input features.

Fix: after the results are finalized, update the project README to identify the authoritative result set, accurately describe all scenarios and six input features, explain the temporal evidence scope, and provide commands/configuration that reproduce the final outputs. Keep a dated copy if the old README needs to be retained for history.

### 5. One saved GCN checkpoint is a legacy architecture

The saved `simulation/models/gcn_100_10.pth` checkpoint expects four input features; the current pipeline uses six. The other inspected scenario GCN checkpoints expect six. Do not treat this single checkpoint as belonging to the current six-feature architecture without verifying/regenerating it.

Evidence:

- [`simulation/models/gcn_100_10.pth`](../simulation/models/gcn_100_10.pth)
- [`simulation/train_models.py`](../simulation/train_models.py)

Fix: label the incompatible checkpoint as legacy in the final inventory or regenerate it through the six-feature pipeline. Record checkpoint provenance (scenario, seed, feature count, source run) so it cannot be confused with current models.

## Preserve and classify the corrected 15-step evaluation

The files in [`simulation/dataset/evaluation_only_corrected_15step/`](../simulation/dataset/evaluation_only_corrected_15step/) and the corresponding `results/<scenario>/plots_evaluation_only_15step/` figures are useful evidence. They evaluate saved embeddings/checkpoints with checkpoint identifier 42 over a selected consecutive 15-timestep window. They are **not five-seed temporal estimates** and do not repair the mobility-speed issue for `500_10`/`1000_10`.

Keep these artifacts and their accompanying manuscript/manifest revision. In the final paper, describe them explicitly as evaluation-only saved-checkpoint temporal consistency results. Regenerate the affected scenarios' temporal evidence after changing their SUMO protocol.

## Exact next-step order

1. Preserve the existing project outputs and this audit record. Do not overwrite the archived or corrected temporal evidence.
2. Decide the final scenario scope. Recommended: keep all four scenarios and correct the two speed-controlled scenarios.
3. Add explicit 10 m/s vehicle types to the 500- and 1000-demand SUMO route/configuration generation workflow. Regenerate those traces and confirm measured speeds respect the configured limit before any ML run.
4. Fix MAL-ACH ablation so each seed uses its own seed-specific DANMF embedding and labels. Write per-seed raw results and compute aggregates from them.
5. Rerun evidence affected by the repaired traces: five-seed training/embedding/clustering for `500_10` and `1000_10`; their temporal/dynamic evaluations, plots, and any zero-shot result that uses those scenarios. Rerun the corrected MAL-ACH ablation for every scenario claimed in the paper.
6. Save new outputs into a clearly named final-run location rather than overwriting existing evidence. Keep seed-specific checkpoints and raw per-seed CSVs alongside aggregates.
7. Update `PAPER_DRAFT.md`, the project `README.md`, and `FINAL_RESULTS_MANIFEST.md` from the finalized CSVs. Document the six features, actual mobility protocol, seed scope, checkpoint provenance, and that delay/throughput are analytical proxies rather than packet-level wireless simulation.
8. Cross-check every manuscript table/claim against its source CSV and every figure against the same finalized run. Only then begin final paper writing.

## Evidence status at the last audit

- Python files compiled successfully; core ML/data packages imported; SUMO executable was present.
- The five-seed clustering aggregate files had the expected row structure and no missing values. Manuscript Table I values matched their aggregate CSVs.
- Corrected temporal CSVs contain one summary row per model and report a 15-step window. Their `Checkpoint_Seed=42` field identifies the saved-checkpoint evaluation; it does not establish five temporal seeds.
- These checks establish internal consistency for the items checked. They do not substitute for rerunning results affected by a corrected scenario protocol or ablation implementation.
