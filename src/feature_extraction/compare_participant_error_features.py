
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

OUTPUT_PATH = Path(
    "data/processed/participant4_5_error_feature_comparison.csv"
)

TARGET_MODEL = "Logistic_Regression_Reduced_2_features"


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

predictions = pd.read_csv(PREDICTIONS_PATH)
features = pd.read_csv(FEATURES_PATH)


# --------------------------------------------------
# 3. Select participants 4 and 5
# --------------------------------------------------

selected = predictions[
    (predictions["experiment"] == TARGET_MODEL) &
    (predictions["participant_id"].isin([4, 5]))
].copy()


# --------------------------------------------------
# 4. Merge with movement features
# --------------------------------------------------

columns = [
    "video_id",
    "repetition_number",
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
]

comparison = selected.merge(
    features[columns],
    on=["video_id", "repetition_number"],
    how="left",
    validate="one_to_one"
)


# --------------------------------------------------
# 5. Add prediction outcome
# --------------------------------------------------

comparison["prediction_outcome"] = (
    comparison["actual_correctness"] ==
    comparison["predicted_correctness"]
).map({
    True: "Correct prediction",
    False: "Misclassified"
})


# --------------------------------------------------
# 6. Organize columns
# --------------------------------------------------

comparison = comparison[
    [
        "participant_id",
        "video_id",
        "repetition_number",
        "actual_correctness",
        "predicted_correctness",
        "prediction_outcome",
        "maximum_angle_degrees",
        "minimum_angle_degrees",
        "raising_duration_seconds",
        "lowering_duration_seconds",
        "total_duration_seconds",
    ]
].sort_values(
    ["participant_id", "repetition_number"]
)


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\nPARTICIPANT 4 AND 5 FEATURE COMPARISON")
print("=" * 100)

print(comparison.round(3).to_string(index=False))


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

comparison.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved:", OUTPUT_PATH)
print("Total repetitions:", len(comparison))

print("\nCOMPARISON COMPLETED.")
