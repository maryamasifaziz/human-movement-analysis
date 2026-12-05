
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)


# --------------------------------------------------
# 1. Load predictions
# --------------------------------------------------

baseline = pd.read_csv(
    "data/processed/matched_baseline_predictions.csv"
)

calibrated = pd.read_csv(
    "data/processed/calibrated_unseen_predictions.csv"
)

KEYS = [
    "participant_id",
    "video_id",
    "repetition_number",
]

# --------------------------------------------------
# 2. Match predictions
# --------------------------------------------------

comparison = baseline.merge(
    calibrated,
    on=KEYS,
    suffixes=("_baseline", "_calibrated"),
    validate="one_to_one"
)

if len(comparison) != 49:
    raise ValueError("Expected exactly 49 matched repetitions.")

if not (
    comparison["actual_correctness_baseline"]
    == comparison["actual_correctness_calibrated"]
).all():
    raise ValueError("Actual labels do not match.")

print("MATCHED PREDICTIONS VERIFIED:", len(comparison))


# --------------------------------------------------
# 3. Calculate pooled metrics
# --------------------------------------------------

y_true = comparison["actual_correctness_baseline"]

baseline_pred = comparison["predicted_correctness_baseline"]

calibrated_pred = comparison["predicted_correctness_calibrated"]

for name, predictions in [
    ("Baseline", baseline_pred),
    ("Calibrated", calibrated_pred),
]:

    print(f"\n{name.upper()} POOLED RESULTS")

    print("Accuracy:", round(
        accuracy_score(y_true, predictions), 3
    ))

    print("Balanced accuracy:", round(
        balanced_accuracy_score(y_true, predictions), 3
    ))

    print("F1-score:", round(
        f1_score(y_true, predictions, zero_division=0), 3
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_true, predictions))


# --------------------------------------------------
# 4. Participant-wise comparison
# --------------------------------------------------

participant_results = []

for participant, group in comparison.groupby("participant_id"):

    actual = group["actual_correctness_baseline"]

    base_pred = group["predicted_correctness_baseline"]

    cal_pred = group["predicted_correctness_calibrated"]

    participant_results.append({
        "participant_id": participant,
        "test_repetitions": len(group),

        "baseline_balanced_accuracy":
            balanced_accuracy_score(actual, base_pred),

        "calibrated_balanced_accuracy":
            balanced_accuracy_score(actual, cal_pred),

        "baseline_f1":
            f1_score(actual, base_pred, zero_division=0),

        "calibrated_f1":
            f1_score(actual, cal_pred, zero_division=0),

        "changed_predictions":
            int((base_pred != cal_pred).sum()),
    })

results = pd.DataFrame(participant_results)

results["balanced_accuracy_change"] = (
    results["calibrated_balanced_accuracy"]
    - results["baseline_balanced_accuracy"]
)

print("\nPARTICIPANT-WISE COMPARISON")
print(results.round(3).to_string(index=False))


# --------------------------------------------------
# 5. Save comparison
# --------------------------------------------------

output_path = Path(
    "data/processed/calibration_comparison.csv"
)

results.to_csv(output_path, index=False)

print("\nSaved:", output_path)
