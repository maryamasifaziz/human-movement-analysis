
import pandas as pd
import numpy as np

from pathlib import Path

# --------------------------------------------------
# 1. Load experimental dataset
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/experimental_features.csv"
)

OUTPUT_DIR = Path("data/processed")

df = pd.read_csv(INPUT_PATH)

# --------------------------------------------------
# 2. Define movement features
# --------------------------------------------------

FEATURES = [
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2"
]

# --------------------------------------------------
# 3. Validate dataset
# --------------------------------------------------

assert len(df) == 73
assert df["person_id"].nunique() == 8
assert df["correctness"].nunique() == 2

assert df[FEATURES].notna().all().all()
assert np.isfinite(df[FEATURES].to_numpy()).all()

print("\nDATASET OVERVIEW")
print("=" * 75)

print(f"Total repetitions: {len(df)}")
print(f"Participants: {df['person_id'].nunique()}")

print("\nCorrectness distribution:")
print(df["correctness"].value_counts().sort_index())

# --------------------------------------------------
# 4. Compare features within each participant
# --------------------------------------------------

participant_results = []

participants = sorted(df["person_id"].unique())

print("\nWITHIN-PARTICIPANT FEATURE COMPARISON")
print("=" * 75)

for participant in participants:

    participant_data = df[
        df["person_id"] == participant
    ]

    correct = participant_data[
        participant_data["correctness"] == 1
    ]

    incorrect = participant_data[
        participant_data["correctness"] == 0
    ]

    print(f"\nParticipant {participant}")
    print(
        f"Correct repetitions: {len(correct)}, "
        f"Incorrect repetitions: {len(incorrect)}"
    )

    for feature in FEATURES:

        correct_mean = correct[feature].mean()
        incorrect_mean = incorrect[feature].mean()

        correct_median = correct[feature].median()
        incorrect_median = incorrect[feature].median()

        difference = correct_mean - incorrect_mean

        if difference > 0:
            direction = "Higher in correct"
        elif difference < 0:
            direction = "Higher in incorrect"
        else:
            direction = "Equal"

        participant_results.append({
            "person_id": participant,
            "feature": feature,
            "correct_count": len(correct),
            "incorrect_count": len(incorrect),
            "correct_mean": correct_mean,
            "incorrect_mean": incorrect_mean,
            "correct_median": correct_median,
            "incorrect_median": incorrect_median,
            "mean_difference": difference,
            "direction": direction
        })

        print(
            f"{feature}: "
            f"Correct={correct_mean:.3f}, "
            f"Incorrect={incorrect_mean:.3f}, "
            f"Difference={difference:.3f}, "
            f"{direction}"
        )

# --------------------------------------------------
# 5. Create detailed comparison dataframe
# --------------------------------------------------

participant_results_df = pd.DataFrame(
    participant_results
)

# --------------------------------------------------
# 6. Summarize direction consistency
# --------------------------------------------------

summary_results = []

for feature in FEATURES:

    feature_data = participant_results_df[
        participant_results_df["feature"] == feature
    ]

    higher_correct = (
        feature_data["direction"] == "Higher in correct"
    ).sum()

    higher_incorrect = (
        feature_data["direction"] == "Higher in incorrect"
    ).sum()

    equal = (
        feature_data["direction"] == "Equal"
    ).sum()

    summary_results.append({
        "feature": feature,
        "participants_higher_in_correct": higher_correct,
        "participants_higher_in_incorrect": higher_incorrect,
        "participants_equal": equal,
        "participants_compared": len(feature_data)
    })

summary_df = pd.DataFrame(summary_results)

# --------------------------------------------------
# 7. Display summary
# --------------------------------------------------

print("\nFEATURE DIRECTION CONSISTENCY")
print("=" * 75)

print(
    summary_df.to_string(index=False)
)

# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

participant_results_df.to_csv(
    OUTPUT_DIR / "within_participant_feature_comparison.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "feature_direction_consistency.csv",
    index=False
)

print("\nSaved:")
print(
    "- data/processed/within_participant_feature_comparison.csv"
)
print(
    "- data/processed/feature_direction_consistency.csv"
)

print("\nALL FEATURE COMPARISON CHECKS PASSED.")

