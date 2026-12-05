import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = Path("data/processed")

original_metadata = BASE_DIR / "expanded_arm_abduction_repetitions.csv"
new_metadata = BASE_DIR / "participant1_candidate_repetitions.csv"

original_landmarks = BASE_DIR / "expanded_arm_abduction_landmarks.csv"
new_landmarks = BASE_DIR / "participant1_candidate_landmarks.csv"

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

metadata_old = pd.read_csv(original_metadata)
metadata_new = pd.read_csv(new_metadata)

landmarks_old = pd.read_csv(original_landmarks)
landmarks_new = pd.read_csv(new_landmarks)

# --------------------------------------------------
# 3. Check column compatibility
# --------------------------------------------------

assert list(metadata_old.columns) == list(metadata_new.columns), \
    "Metadata columns do not match."

assert list(landmarks_old.columns) == list(landmarks_new.columns), \
    "Landmark columns do not match."

# --------------------------------------------------
# 4. Combine metadata
# --------------------------------------------------

metadata_combined = pd.concat(
    [metadata_old, metadata_new],
    ignore_index=True
)

# --------------------------------------------------
# 5. Combine landmark records
# --------------------------------------------------

landmarks_combined = pd.concat(
    [landmarks_old, landmarks_new],
    ignore_index=True
)

# --------------------------------------------------
# 6. Validate combined datasets
# --------------------------------------------------

assert len(metadata_combined) == 73
assert metadata_combined["person_id"].nunique() == 8

assert not metadata_combined.duplicated(
    subset=["video_id", "repetition_number"]
).any(), "Duplicate repetitions found."

assert len(landmarks_combined) == 387717

# --------------------------------------------------
# 7. Save combined datasets
# --------------------------------------------------

metadata_combined.to_csv(
    BASE_DIR / "expanded_arm_abduction_repetitions.csv",
    index=False
)

landmarks_combined.to_csv(
    BASE_DIR / "expanded_arm_abduction_landmarks.csv",
    index=False
)

# --------------------------------------------------
# 8. Print summary
# --------------------------------------------------

print("\nCOMBINED DATASET SUMMARY")
print("=" * 50)

print("Repetitions:", len(metadata_combined))
print("Participants:", metadata_combined["person_id"].nunique())

print("\nCorrectness distribution:")
print(metadata_combined["correctness"].value_counts().sort_index())

print("\nParticipant distribution:")
print(metadata_combined.groupby("person_id").size())

print("\nLandmark records:", len(landmarks_combined))

print("\nMerge completed successfully.")
