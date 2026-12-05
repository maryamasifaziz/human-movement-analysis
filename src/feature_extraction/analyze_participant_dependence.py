
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PREDICTIONS_PATH = Path(
    "data/processed/model_comparison_predictions.csv"
)

FEATURES_PATH = Path(
    "data/processed/experimental_features.csv"
)

OUTPUT_DIR = Path("data/processed")

TARGET_MODEL = "Logistic_Regression_Reduced_2_features"

SELECTED_FEATURES = [
    "raising_duration_seconds",
    "minimum_angle_degrees",
]


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

predictions = pd.read_csv(PREDICTIONS_PATH)
features = pd.read_csv(FEATURES_PATH)

model_df = predictions[
    predictions["experiment"] == TARGET_MODEL
].copy()

if len(model_df) != 73:
    raise ValueError(
        f"Expected 73 predictions, found {len(model_df)}"
    )


# --------------------------------------------------
# 3. Merge predictions and movement features
# --------------------------------------------------

feature_columns = [
    "video_id",
    "repetition_number",
    "person_id",
    "correctness",
] + SELECTED_FEATURES

df = model_df.merge(
    features[feature_columns],
    on=["video_id", "repetition_number"],
    how="left",
    validate="one_to_one"
)

if df[SELECTED_FEATURES].isnull().any().any():
    raise ValueError("Missing movement feature values.")

if not (df["participant_id"] == df["person_id"]).all():
    raise ValueError("Participant identifiers do not match.")

if not (
    df["actual_correctness"] == df["correctness"]
).all():
    raise ValueError("Actual labels do not match feature dataset.")


# --------------------------------------------------
# 4. Participant prediction behaviour
# --------------------------------------------------

df["prediction_correct"] = (
    df["actual_correctness"] ==
    df["predicted_correctness"]
)

participant_summary = df.groupby(
    "participant_id"
).agg(
    total_repetitions=("actual_correctness", "size"),
    actual_correct=("actual_correctness", "sum"),
    actual_incorrect=(
        "actual_correctness",
        lambda x: (x == 0).sum()
    ),
    predicted_correct=(
        "predicted_correctness",
        lambda x: (x == 1).sum()
    ),
    predicted_incorrect=(
        "predicted_correctness",
        lambda x: (x == 0).sum()
    ),
    correct_predictions=("prediction_correct", "sum"),
).reset_index()

participant_summary["accuracy"] = (
    participant_summary["correct_predictions"] /
    participant_summary["total_repetitions"]
)

participant_summary["prediction_pattern"] = "Both classes"

participant_summary.loc[
    participant_summary["predicted_correct"] == 0,
    "prediction_pattern"
] = "All predicted incorrect"

participant_summary.loc[
    participant_summary["predicted_incorrect"] == 0,
    "prediction_pattern"
] = "All predicted correct"


# --------------------------------------------------
# 5. Feature distributions by participant
# --------------------------------------------------

participant_feature_summary = df.groupby(
    "participant_id"
)[SELECTED_FEATURES].agg(
    ["mean", "std", "min", "max"]
).round(3)

participant_feature_summary.columns = [
    f"{feature}_{statistic}"
    for feature, statistic in
    participant_feature_summary.columns
]

participant_feature_summary = (
    participant_feature_summary.reset_index()
)


# --------------------------------------------------
# 6. Feature values by participant and actual class
# --------------------------------------------------

class_feature_summary = df.groupby(
    ["participant_id", "actual_correctness"]
)[SELECTED_FEATURES].mean().round(3).reset_index()

class_feature_summary = class_feature_summary.rename(
    columns={
        "actual_correctness": "actual_class"
    }
)


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\nPARTICIPANT PREDICTION BEHAVIOUR")
print("=" * 85)

print(
    participant_summary.round(3).to_string(index=False)
)

print("\nFEATURE DISTRIBUTIONS BY PARTICIPANT")
print("=" * 85)

print(
    participant_feature_summary.to_string(index=False)
)

print("\nFEATURE MEANS BY PARTICIPANT AND ACTUAL CLASS")
print("=" * 85)

print(
    class_feature_summary.to_string(index=False)
)


# --------------------------------------------------
# 8. Save outputs
# --------------------------------------------------

participant_summary.to_csv(
    OUTPUT_DIR / "participant_prediction_behaviour.csv",
    index=False
)

participant_feature_summary.to_csv(
    OUTPUT_DIR / "participant_feature_distributions.csv",
    index=False
)

class_feature_summary.to_csv(
    OUTPUT_DIR / "participant_class_feature_means.csv",
    index=False
)


# --------------------------------------------------
# 9. Final validation
# --------------------------------------------------

print("\nVALIDATION")
print("=" * 85)

print("Total repetitions:", len(df))
print("Unique participants:", df["participant_id"].nunique())

print(
    "Participants with single-class predictions:",
    (participant_summary["prediction_pattern"] !=
     "Both classes").sum()
)

print("\nAll checks passed.")
