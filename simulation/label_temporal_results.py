"""Create a scenario-labeled copy of corrected evaluation-only temporal results."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dataset" / "evaluation_only_corrected_15step"
scenarios = ["100_10", "100_25", "500_10", "1000_10"]
frames = []
for scenario in scenarios:
    path = OUT / f"temporal_15step_{scenario}.csv"
    frame = pd.read_csv(path)
    frame.insert(0, "Scenario", scenario)
    frames.append(frame)

combined = pd.concat(frames, ignore_index=True)
combined.to_csv(OUT / "temporal_15step_all_scenarios_labeled.csv", index=False)
print(f"Saved {len(combined)} rows to {OUT / 'temporal_15step_all_scenarios_labeled.csv'}")
print(combined.groupby("Scenario")["Eval_Vehicles"].first().to_string())
