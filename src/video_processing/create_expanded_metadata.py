
import pandas as pd
from pathlib import Path

# Original dataset metadata.
INPUT_PATH = Path("data/metadata/Segmentation.csv")

# New expanded metadata output.
OUTPUT_PATH = Path(
    "data/processed/expanded_arm_abduction_repetitions.csv"
)

# Seven participants selected for arm abduction.
SELECTED_PARTICIPANTS = [2, 3, 4, 5, 7, 8, 9]

# Load the original semicolon-separated metadata.
df = pd.read_csv(INPUT_PATH, sep=";")

# Select arm-abduction repetitions.
expanded = df[
    (df["exercise_id"] == 1)
    & (df["person_id"].isin(SELECTED_PARTICIPANTS))
    & (df["cam17_orientation"] == "front")
    & (df["mocap_erroneous"] == 0)
    & (df["extra_person_in_cam17"] == 0)
].copy()

# Keep the original metadata columns and values.
expanded = expanded.sort_values(
    ["person_id", "video_id", "repetition_number"]
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

expanded.to_csv(OUTPUT_PATH, index=False)

# Report the selection.
print("EXPANDED ARM-ABDUCTION METADATA")
print("=" * 55)

print(f"Participants: {expanded['person_id'].nunique()}")
print(f"Repetitions: {len(expanded)}")

print("\nRepetitions per participant:")
print(
    expanded.groupby("person_id")
    .agg(
        video_id=("video_id", "first"),
        repetitions=("repetition_number", "count"),
        correct=("correctness", "sum")
    )
    .to_string()
)

print("\nCorrectness distribution:")
print(expanded["correctness"].value_counts().sort_index())

print(f"\nSaved to: {OUTPUT_PATH}")
