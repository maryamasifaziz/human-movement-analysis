"""
Read-only data access for the research demonstrator.

Every number the app shows comes through this module, straight from the
project's CSV files. Nothing here writes to disk, and nothing imports the
research scripts in src/ (they execute on import).
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
CLIP_DIRECTORY = PROJECT_ROOT / "app_data" / "clips"
IMPROVED_DIRECTORY = PROJECT_ROOT / "data" / "improved"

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

REDUCED_FEATURES = ["raising_duration_seconds", "minimum_angle_degrees"]

FEATURE_LABELS = {
    "maximum_angle_degrees": "Maximum angle (°)",
    "minimum_angle_degrees": "Minimum angle (°)",
    "total_duration_seconds": "Total duration (s)",
    "raising_duration_seconds": "Raising duration (s)",
    "lowering_duration_seconds": "Lowering duration (s)",
    "average_raising_speed_deg_per_sec": "Raising speed (°/s)",
    "average_lowering_speed_deg_per_sec": "Lowering speed (°/s)",
    "mean_absolute_angular_acceleration_deg_per_sec2":
        "Mean abs. angular acceleration (°/s²)",
}

CLASS_LABELS = {1: "Correct", 0: "Incorrect"}

EXPERIMENT_LABELS = {
    "Logistic_Regression_All_8_features": "Logistic Regression · 8 features",
    "Random_Forest_All_8_features": "Random Forest · 8 features",
    "SVM_All_8_features": "SVM (RBF) · 8 features",
    "Logistic_Regression_Reduced_2_features":
        "Logistic Regression · 2 features",
    "Random_Forest_Reduced_2_features": "Random Forest · 2 features",
    "SVM_Reduced_2_features": "SVM (RBF) · 2 features",
}

MAIN_EXPERIMENT = "Logistic_Regression_Reduced_2_features"

REP_KEY = ["video_id", "repetition_number"]

# file name -> columns the app relies on
SCHEMAS = {
    "experimental_features.csv":
        REP_KEY + ["person_id", "correctness"] + FEATURES,
    "expanded_arm_abduction_features.csv":
        REP_KEY + ["person_id", "correctness", "peak_frame", "start_frame",
                   "end_frame", "range_of_motion_degrees", "fps"],
    "expanded_arm_abduction_frame_angles.csv":
        REP_KEY + ["person_id", "correctness", "frame_number",
                   "timestamp_seconds", "arm_angle_degrees",
                   "smoothed_angle_degrees"],
    "expanded_arm_abduction_landmarks.csv":
        REP_KEY + ["frame_number", "landmark_id", "x", "y", "visibility"],
    "model_comparison_predictions.csv":
        REP_KEY + ["experiment", "participant_id", "actual_correctness",
                   "predicted_correctness"],
    "model_comparison_results.csv":
        ["experiment", "participant_id", "test_repetitions", "accuracy",
         "balanced_accuracy", "f1_score", "true_negative", "false_positive",
         "false_negative", "true_positive"],
    "permutation_feature_importance.csv":
        ["feature", "balanced_accuracy_importance", "importance_std"],
    "feature_direction_consistency.csv":
        ["feature", "participants_higher_in_correct",
         "participants_higher_in_incorrect", "participants_compared"],
    "feature_ablation_results.csv":
        ["experiment", "number_of_features", "accuracy",
         "balanced_accuracy", "f1_score"],
    "participant_prediction_behaviour.csv":
        ["participant_id", "predicted_correct", "predicted_incorrect",
         "accuracy", "prediction_pattern"],
    "calibration_comparison.csv":
        ["participant_id", "test_repetitions", "baseline_balanced_accuracy",
         "calibrated_balanced_accuracy", "changed_predictions"],
    "calibrated_unseen_predictions.csv":
        REP_KEY + ["participant_id", "actual_correctness",
                   "predicted_correctness"],
    "matched_baseline_predictions.csv":
        REP_KEY + ["participant_id", "actual_correctness",
                   "predicted_correctness"],
    "known_participant_predictions.csv":
        REP_KEY + ["person_id", "actual", "predicted"],
}


@st.cache_data(show_spinner=False)
def _read(name, usecols=None):
    return pd.read_csv(PROCESSED / name, usecols=usecols)


def load(name, usecols=None):
    """
    Load a processed CSV after checking that it exists and has the columns
    the app needs. On failure, show exactly which file or column is missing
    and stop the page instead of displaying wrong or partial data.
    """
    path = PROCESSED / name
    if not path.exists():
        st.error(
            f"Required data file is missing: `data/processed/{name}`. "
            "Re-run the research script that produces it; the app does not "
            "substitute placeholder data."
        )
        st.stop()

    frame = _read(name, usecols=usecols)
    required = SCHEMAS.get(name, [])
    if usecols is not None:
        required = [column for column in required if column in usecols]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        st.error(
            f"`data/processed/{name}` is missing expected columns: "
            f"{', '.join(missing)}."
        )
        st.stop()
    return frame.copy()


def features():
    return load("experimental_features.csv")


def expanded_features():
    return load("expanded_arm_abduction_features.csv")


def frame_angles():
    return load("expanded_arm_abduction_frame_angles.csv")


def landmarks():
    """Landmark positions only (the full file is ~54 MB)."""
    return load(
        "expanded_arm_abduction_landmarks.csv",
        usecols=SCHEMAS["expanded_arm_abduction_landmarks.csv"],
    )


def predictions():
    return load("model_comparison_predictions.csv")


def participant_results():
    return load("model_comparison_results.csv")


def clip_path(video_id, repetition_number):
    return CLIP_DIRECTORY / f"{video_id}_rep_{int(repetition_number):02d}.mp4"


def score(actual, predicted):
    """Metrics for one set of predictions. Positive class = Correct (1)."""
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def experiment_summary():
    """
    One row per baseline experiment.

    Pooled metrics are recomputed from the saved out-of-fold predictions.
    Macro metrics are the mean of the saved per-participant results.
    """
    saved_predictions = predictions()
    per_participant = participant_results()

    rows = []
    for experiment, group in saved_predictions.groupby("experiment"):
        row = {"experiment": experiment}
        row.update(score(group["actual_correctness"],
                         group["predicted_correctness"]))
        folds = per_participant[per_participant["experiment"] == experiment]
        row["macro_accuracy"] = folds["accuracy"].mean()
        row["macro_balanced_accuracy"] = folds["balanced_accuracy"].mean()
        row["macro_f1"] = folds["f1_score"].mean()
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary["label"] = summary["experiment"].map(EXPERIMENT_LABELS).fillna(
        summary["experiment"]
    )
    return summary.sort_values(
        "balanced_accuracy", ascending=False
    ).reset_index(drop=True)


def majority_class_accuracy():
    """Accuracy of always predicting the more common class."""
    share_correct = features()["correctness"].mean()
    return max(share_correct, 1 - share_correct)


def improved_result_files():
    """Result files from the improved research track, if any exist yet."""
    if not IMPROVED_DIRECTORY.exists():
        return []
    return sorted(IMPROVED_DIRECTORY.glob("*.csv"))
