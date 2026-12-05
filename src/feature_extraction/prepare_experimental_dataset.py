
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. Load the expanded feature dataset
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/expanded_arm_abduction_features.csv"
)

OUTPUT_PATH = Path(
    "data/processed/experimental_features.csv"
)

df = pd.read_csv(INPUT_PATH)

# --------------------------------------------------
# 2. Define identifiers, model features and target
# --------------------------------------------------

IDENTIFIERS = [
    "video_id",
    "repetition_number"
]

FEATURES = [
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2",
]

TARGET = "correctness"
GROUP = "person_id"

# --------------------------------------------------
# 3. Keep only the required columns
# --------------------------------------------------

REQUIRED_COLUMNS = (
    IDENTIFIERS + [GROUP, TARGET] + FEATURES
)

experimental_df = df[REQUIRED_COLUMNS].copy()

# --------------------------------------------------
# 4. Validate the dataset
# --------------------------------------------------

print("\nEXPERIMENTAL DATASET VALIDATION")
print("=" * 65)

print(f"Total repetitions: {len(experimental_df)}")

print(
    f"Unique participants: "
    f"{experimental_df[GROUP].nunique()}"
)

print(f"Unique features: {len(FEATURES)}")

print("\nDataset dimensions:")
print(experimental_df.shape)

# --------------------------------------------------
# 5. Check missing values
# --------------------------------------------------

print("\nMissing values:")
print(experimental_df.isnull().sum().to_string())

# --------------------------------------------------
# 6. Check correctness distribution
# --------------------------------------------------

print("\nCorrectness distribution:")

print(
    experimental_df[TARGET]
    .value_counts()
    .rename(index={
        0: "Incorrect",
        1: "Correct"
    })
    .to_string()
)

# --------------------------------------------------
# 7. Check participant-level class distribution
# --------------------------------------------------

print("\nParticipant-level class distribution:")

print(
    pd.crosstab(
        experimental_df[GROUP],
        experimental_df[TARGET]
    )
    .rename(columns={
        0: "Incorrect",
        1: "Correct"
    })
    .to_string()
)

# --------------------------------------------------
# 8. Check duplicate repetitions
# --------------------------------------------------

print("\nDuplicate repetitions:")

duplicate_count = experimental_df.duplicated(
    subset=["video_id", "repetition_number"]
).sum()

print(duplicate_count)

# --------------------------------------------------
# 9. Check infinite values
# --------------------------------------------------

print("\nInfinite values:")

infinite_count = np.isinf(
    experimental_df[FEATURES].to_numpy()
).sum()

print(infinite_count)

# --------------------------------------------------
# 10. Perform validation assertions
# --------------------------------------------------

assert len(experimental_df) == 73, (
    "Expected 73 repetitions."
)

assert experimental_df[GROUP].nunique() == 8, (
    "Expected 8 participants."
)

assert len(FEATURES) == 8, (
    "Expected 8 model features."
)

assert experimental_df[TARGET].value_counts().to_dict() == {
    1: 43,
    0: 30
}, "Unexpected correctness distribution."

assert experimental_df.isnull().sum().sum() == 0, (
    "Missing values detected."
)

assert duplicate_count == 0, (
    "Duplicate repetitions detected."
)

assert infinite_count == 0, (
    "Infinite values detected."
)

# --------------------------------------------------
# 11. Save experimental dataset
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

experimental_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved experimental dataset to:")
print(OUTPUT_PATH)

print("\nFinal dataset shape:")
print(experimental_df.shape)

print("\nALL VALIDATION CHECKS PASSED.")
