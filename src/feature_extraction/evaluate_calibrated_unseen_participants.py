
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/experimental_features.csv"
)

OUTPUT_DIR = Path("data/processed")

PREDICTIONS_PATH = (
    OUTPUT_DIR / "calibrated_unseen_predictions.csv"
)

RESULTS_PATH = (
    OUTPUT_DIR / "calibrated_unseen_results.csv"
)

FEATURES = [
    "raising_duration_seconds",
    "minimum_angle_degrees",
]

CALIBRATION_REPETITIONS = 3

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

df = df.sort_values(
    ["person_id", "video_id", "repetition_number"]
).reset_index(drop=True)

if df[FEATURES].isnull().any().any():
    raise ValueError("Missing feature values.")

if df["correctness"].isnull().any():
    raise ValueError("Missing correctness labels.")

print("CALIBRATED UNSEEN-PARTICIPANT EXPERIMENT")
print("=" * 75)

print("Total repetitions:", len(df))
print("Participants:", df["person_id"].nunique())
print("Calibration repetitions:", CALIBRATION_REPETITIONS)


# --------------------------------------------------
# 3. Normalization function
# --------------------------------------------------

def normalize_by_participant(training_data, test_data=None):
    """
    Normalize each participant's features independently.

    Training participants:
        Use their own training repetitions.

    Unseen test participant:
        Use only the designated calibration repetitions.
    """

    normalized_training = training_data.copy()

    for participant_id, indices in (
        normalized_training.groupby("person_id").groups.items()
    ):

        participant_values = (
            normalized_training.loc[indices, FEATURES]
        )

        means = participant_values.mean()
        stds = participant_values.std(ddof=0)

        stds = stds.replace(0, 1.0)

        normalized_training.loc[indices, FEATURES] = (
            participant_values - means
        ) / stds

    if test_data is None:
        return normalized_training

    normalized_test = test_data.copy()

    calibration_values = normalized_test[
        normalized_test["is_calibration"]
    ][FEATURES]

    if len(calibration_values) < CALIBRATION_REPETITIONS:
        raise ValueError("Insufficient calibration repetitions.")

    calibration_means = calibration_values.mean()
    calibration_stds = calibration_values.std(ddof=0)

    calibration_stds = calibration_stds.replace(0, 1.0)

    normalized_test[FEATURES] = (
        normalized_test[FEATURES] - calibration_means
    ) / calibration_stds

    return normalized_training, normalized_test


# --------------------------------------------------
# 4. Prepare evaluation
# --------------------------------------------------

participants = sorted(df["person_id"].unique())

all_predictions = []
fold_results = []


# --------------------------------------------------
# 5. Leave-One-Participant-Out evaluation
# --------------------------------------------------

for held_out in participants:

    print(f"\nHeld-out participant: {held_out}")

    training_data = df[
        df["person_id"] != held_out
    ].copy()

    test_data = df[
        df["person_id"] == held_out
    ].copy()

    # Select calibration repetitions without labels
    test_data = test_data.sort_values(
        ["video_id", "repetition_number"]
    ).copy()

    test_data["is_calibration"] = False

    calibration_indices = test_data.index[
        :CALIBRATION_REPETITIONS
    ]

    test_data.loc[
        calibration_indices,
        "is_calibration"
    ] = True

    evaluation_data = test_data[
        ~test_data["is_calibration"]
    ].copy()

    # Training and calibration normalization
    normalized_training, normalized_test = (
        normalize_by_participant(
            training_data,
            test_data
        )
    )

    X_train = normalized_training[FEATURES]
    y_train = normalized_training["correctness"]

    X_test = normalized_test.loc[
        evaluation_data.index,
        FEATURES
    ]

    y_test = evaluation_data["correctness"]

    if y_train.nunique() != 2:
        raise ValueError(
            f"Training fold {held_out} lacks both classes."
        )

    # Model
    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    print("Calibration repetitions:", len(calibration_indices))
    print("Evaluation repetitions:", len(y_test))
    print("Accuracy:", round(accuracy, 3))
    print("Balanced accuracy:", round(balanced_accuracy, 3))
    print("F1-score:", round(f1, 3))

    fold_results.append({
        "participant_id": held_out,
        "training_repetitions": len(training_data),
        "calibration_repetitions": len(calibration_indices),
        "testing_repetitions": len(y_test),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "f1_score": f1,
    })

    for index, prediction in zip(
        evaluation_data.index,
        predictions
    ):

        row = df.loc[index]

        all_predictions.append({
            "participant_id": held_out,
            "video_id": row["video_id"],
            "repetition_number": row["repetition_number"],
            "actual_correctness": int(row["correctness"]),
            "predicted_correctness": int(prediction),
        })


# --------------------------------------------------
# 6. Aggregate results
# --------------------------------------------------

results_df = pd.DataFrame(fold_results)

predictions_df = pd.DataFrame(all_predictions)

print("\nAGGREGATE RESULTS")
print("=" * 75)

print(
    "Macro accuracy:",
    round(results_df["accuracy"].mean(), 3)
)

print(
    "Macro balanced accuracy:",
    round(results_df["balanced_accuracy"].mean(), 3)
)

print(
    "Macro F1:",
    round(results_df["f1_score"].mean(), 3)
)

print("\nTOTAL EVALUATION REPETITIONS:", len(predictions_df))

print("\nPARTICIPANT RESULTS")
print(results_df.round(3).to_string(index=False))


# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

print("\nSaved:")
print(RESULTS_PATH)
print(PREDICTIONS_PATH)

print("\nCALIBRATED EVALUATION COMPLETED.")
