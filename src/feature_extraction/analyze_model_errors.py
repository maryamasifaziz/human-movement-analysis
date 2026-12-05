
import pandas as pd

from pathlib import Path
from sklearn.metrics import confusion_matrix


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PREDICTIONS_PATH = Path(
    "data/processed/model_comparison_predictions.csv"
)

FEATURES_PATH = Path(
    "data/processed/experimental_features.csv"
)

ERRORS_PATH = Path(
    "data/processed/two_feature_model_errors.csv"
)

PARTICIPANT_SUMMARY_PATH = Path(
    "data/processed/two_feature_error_by_participant.csv"
)

FEATURE_SUMMARY_PATH = Path(
    "data/processed/two_feature_error_feature_summary.csv"
)

TARGET_MODEL = "Logistic_Regression_Reduced_2_features"


# --------------------------------------------------
# 2. Load prediction and feature datasets
# --------------------------------------------------

predictions_df = pd.read_csv(PREDICTIONS_PATH)
features_df = pd.read_csv(FEATURES_PATH)

print("\nMODEL ERROR ANALYSIS")
print("=" * 75)


# --------------------------------------------------
# 3. Select the two-feature Logistic Regression model
# --------------------------------------------------

model_df = predictions_df[
    predictions_df["experiment"] == TARGET_MODEL
].copy()

if model_df.empty:
    raise ValueError(
        f"No predictions found for {TARGET_MODEL}"
    )

print(f"Model: {TARGET_MODEL}")
print(f"Total predictions: {len(model_df)}")


# --------------------------------------------------
# 4. Validate predictions
# --------------------------------------------------

required_prediction_columns = [
    "participant_id",
    "video_id",
    "repetition_number",
    "actual_correctness",
    "predicted_correctness",
]

missing_columns = [
    column for column in required_prediction_columns
    if column not in model_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing prediction columns: {missing_columns}"
    )

if model_df[required_prediction_columns].isnull().any().any():
    raise ValueError("Missing prediction values.")

if model_df.duplicated(
    subset=["video_id", "repetition_number"]
).any():
    raise ValueError("Duplicate repetition predictions detected.")

if len(model_df) != 73:
    raise ValueError(
        f"Expected 73 predictions, found {len(model_df)}"
    )


# --------------------------------------------------
# 5. Identify prediction outcomes
# --------------------------------------------------

model_df["prediction_outcome"] = "Correct prediction"

model_df.loc[
    (model_df["actual_correctness"] == 0) &
    (model_df["predicted_correctness"] == 1),
    "prediction_outcome"
] = "False positive"

model_df.loc[
    (model_df["actual_correctness"] == 1) &
    (model_df["predicted_correctness"] == 0),
    "prediction_outcome"
] = "False negative"


# --------------------------------------------------
# 6. Calculate confusion matrix
# --------------------------------------------------

actual = model_df["actual_correctness"]
predicted = model_df["predicted_correctness"]

tn, fp, fn, tp = confusion_matrix(
    actual,
    predicted,
    labels=[0, 1]
).ravel()

print("\nOVERALL CONFUSION MATRIX")
print("=" * 75)

print(f"True negatives:  {tn}")
print(f"False positives: {fp}")
print(f"False negatives: {fn}")
print(f"True positives:  {tp}")

print("\nPrediction summary:")
print(model_df["prediction_outcome"].value_counts())


# --------------------------------------------------
# 7. Extract incorrectly classified repetitions
# --------------------------------------------------

errors_df = model_df[
    model_df["actual_correctness"] !=
    model_df["predicted_correctness"]
].copy()

print("\nMISCLASSIFIED REPETITIONS")
print("=" * 75)

if errors_df.empty:
    print("No misclassified repetitions.")
else:
    print(
        errors_df[
            [
                "participant_id",
                "video_id",
                "repetition_number",
                "actual_correctness",
                "predicted_correctness",
                "prediction_outcome",
            ]
        ].to_string(index=False)
    )


# --------------------------------------------------
# 8. Analyze errors by participant
# --------------------------------------------------

participant_summary = model_df.groupby(
    "participant_id"
).agg(
    total_repetitions=("actual_correctness", "size"),
    correct_predictions=(
        "prediction_outcome",
        lambda x: (x == "Correct prediction").sum()
    ),
    false_positives=(
        "prediction_outcome",
        lambda x: (x == "False positive").sum()
    ),
    false_negatives=(
        "prediction_outcome",
        lambda x: (x == "False negative").sum()
    ),
).reset_index()

participant_summary["total_errors"] = (
    participant_summary["false_positives"] +
    participant_summary["false_negatives"]
)

participant_summary["error_rate"] = (
    participant_summary["total_errors"] /
    participant_summary["total_repetitions"]
)

print("\nERRORS BY PARTICIPANT")
print("=" * 75)

print(
    participant_summary.to_string(index=False)
)


# --------------------------------------------------
# 9. Join predictions with movement features
# --------------------------------------------------

feature_columns = [
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2",
]

merge_columns = [
    "video_id",
    "repetition_number",
    "person_id",
    "correctness",
] + feature_columns

merged_df = model_df.merge(
    features_df[merge_columns],
    left_on=["video_id", "repetition_number"],
    right_on=["video_id", "repetition_number"],
    how="left",
    validate="one_to_one"
)

if merged_df[feature_columns].isnull().any().any():
    raise ValueError(
        "Some predictions could not be matched with features."
    )


# --------------------------------------------------
# 10. Compare features across prediction outcomes
# --------------------------------------------------

print("\nFEATURE VALUES BY PREDICTION OUTCOME")
print("=" * 75)

feature_summary = merged_df.groupby(
    "prediction_outcome"
)[feature_columns].mean().round(3)

print(feature_summary.to_string())


# --------------------------------------------------
# 11. Display error-specific feature values
# --------------------------------------------------

error_details = merged_df[
    merged_df["prediction_outcome"] != "Correct prediction"
].copy()

print("\nFEATURE VALUES OF MISCLASSIFIED REPETITIONS")
print("=" * 75)

if error_details.empty:
    print("No misclassified repetitions.")
else:
    print(
        error_details[
            [
                "participant_id",
                "video_id",
                "repetition_number",
                "actual_correctness",
                "predicted_correctness",
                "prediction_outcome",
                "raising_duration_seconds",
                "minimum_angle_degrees",
            ]
        ].to_string(index=False)
    )


# --------------------------------------------------
# 12. Save analysis outputs
# --------------------------------------------------

errors_df.to_csv(
    ERRORS_PATH,
    index=False
)

participant_summary.to_csv(
    PARTICIPANT_SUMMARY_PATH,
    index=False
)

feature_summary.to_csv(
    FEATURE_SUMMARY_PATH
)


# --------------------------------------------------
# 13. Final validation
# --------------------------------------------------

if len(errors_df) != fp + fn:
    raise ValueError(
        "Error count does not match confusion matrix."
    )

if participant_summary["total_repetitions"].sum() != 73:
    raise ValueError(
        "Participant totals do not match dataset size."
    )

print("\nSaved:")
print(ERRORS_PATH)
print(PARTICIPANT_SUMMARY_PATH)
print(FEATURE_SUMMARY_PATH)

print("\nALL ERROR ANALYSIS CHECKS PASSED.")
