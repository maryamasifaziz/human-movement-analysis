
import pandas as pd
from pathlib import Path

# Load expanded feature dataset.
df = pd.read_csv(
    "data/processed/expanded_arm_abduction_features.csv"
)

# Features to investigate.
features = [
    "maximum_angle_degrees",
    "range_of_motion_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2"
]

# Calculate mean and median for each participant and class.
summary = (
    df.groupby(["person_id", "correctness"])[features]
    .agg(["mean", "median"])
    .round(2)
)

print("\nPARTICIPANT-LEVEL CORRECTNESS SUMMARY")
print("=" * 100)
print(summary.to_string())

# Calculate correct-minus-incorrect mean differences.
means = (
    df.groupby(["person_id", "correctness"])[features]
    .mean()
    .unstack("correctness")
)

differences = means.xs(1, axis=1, level=1) - means.xs(
    0, axis=1, level=1
)

differences.columns = [
    f"{feature}_correct_minus_incorrect"
    for feature in differences.columns
]

print("\nCORRECT MINUS INCORRECT MEAN DIFFERENCES")
print("=" * 100)
print(differences.round(2).to_string())

# Save results.
output_path = Path(
    "data/processed/participant_correctness_summary.csv"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

differences.to_csv(output_path)

print(f"\nSaved differences to: {output_path}")
