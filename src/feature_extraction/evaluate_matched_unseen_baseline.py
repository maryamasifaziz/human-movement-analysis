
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

CALIBRATED_PREDICTIONS_PATH = Path(
    "data/processed/calibrated_unseen_predictions.csv"
)

RESULTS_PATH = Path(
    "data/processed/matched_baseline_results.csv"
)

PREDICTIONS_PATH = Path(
    "data/processed/matched_baseline_predictions.csv"
)

FEATURES = [
    "raising_duration_seconds",
    "minimum_angle_degrees",
]

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load dataset and calibrated test predictions
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

calibrated_predictions = pd.read_csv(
    CALIBRATED_PREDICTIONS_PATH
)

df = df.sort_values(
    ["person_id", "video_id", "repetition_number"]
).reset_index(drop=True)

print("MATCHED UNSEEN-PARTICIPANT BASELINE")
print("=" * 75)

print("Total repetitions:", len(df))
print("Participants:", df["person_id"].nunique())
print(
    "Matched evaluation repetitions:",
    len(calibrated_predictions)
)


# --------------------------------------------------
# 3. Prepare evaluation
# --------------------------------------------------

participants = sorted(df["person_id"].unique())

all_predictions = []
fold_results = []


# --------------------------------------------------
# 4. Leave-One-Participant-Out evaluation
# --------------------------------------------------

for held_out in participants:

    print(f"\nHeld-out participant: {held_out}")

    training_data = df[
        df["person_id"] != held_out
    ].copy()

    test_data = df[
        df["person_id"] == held_out
    ].copy()

    # Use exactly the test repetitions from
    # the calibrated experiment.
    matched_test = calibrated_predictions[
        calibrated_predictions["participant_id"] == held_out
    ]

    test_keys = set(
        zip(
            matched_test["video_id"],
            matched_test["repetition_number"]
        )
    )

    test_data = test_data[
        test_data.apply(
            lambda row: (
                row["video_id"],
                row["repetition_number"]
            ) in test_keys,
            axis=1
        )
    ].copy()

    test_data = test_data.sort_values(
        ["video_id", "repetition_number"]
    )

    # Verify that the matched test set is identical.
    if len(test_data) != len(matched_test):
        raise ValueError(
            f"Test-set mismatch for participant {held_out}."
        )

    X_train = training_data[FEATURES]
    y_train = training_data["correctness"]

    X_test = test_data[FEATURES]
    y_test = test_data["correctness"]

    if y_train.nunique() != 2:
        raise ValueError(
            f"Training fold {held_out} lacks both classes."
        )

    # Original two-feature Logistic Regression.
    # No participant-relative normalization.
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

    print("Training repetitions:", len(training_data))
    print("Testing repetitions:", len(test_data))
    print("Accuracy:", round(accuracy, 3))
    print("Balanced accuracy:", round(balanced_accuracy, 3))
    print("F1-score:", round(f1, 3))

    fold_results.append({
        "participant_id": held_out,
        "training_repetitions": len(training_data),
        "testing_repetitions": len(test_data),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "f1_score": f1,
    })

    for (_, row), prediction in zip(
        test_data.iterrows(),
        predictions
    ):

        all_predictions.append({
            "participant_id": held_out,
            "video_id": row["video_id"],
            "repetition_number": row["repetition_number"],
            "actual_correctness": int(row["correctness"]),
            "predicted_correctness": int(prediction),
        })


# --------------------------------------------------
# 5. Aggregate results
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
# 6. Save outputs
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

print("\nMATCHED BASELINE EVALUATION COMPLETED.")
