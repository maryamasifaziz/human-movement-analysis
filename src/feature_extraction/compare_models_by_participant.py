
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/experimental_features.csv"
)

RESULTS_PATH = Path(
    "data/processed/participant_model_comparison.csv"
)

PREDICTIONS_PATH = Path(
    "data/processed/participant_model_predictions.csv"
)

TARGET = "correctness"
GROUP = "person_id"

ALL_FEATURES = [
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2",
]

MODELS = {
    "A_All_8_features": ALL_FEATURES,

    "B_Without_raising_speed": [
        feature for feature in ALL_FEATURES
        if feature != "average_raising_speed_deg_per_sec"
    ],

    "E_Two_features": [
        "raising_duration_seconds",
        "minimum_angle_degrees",
    ],
}


# --------------------------------------------------
# 2. Load and validate dataset
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

required_columns = ALL_FEATURES + [TARGET, GROUP]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values detected.")

if not np.isfinite(
    df[ALL_FEATURES].to_numpy(dtype=float)
).all():
    raise ValueError("Infinite values detected.")

if df[TARGET].nunique() != 2:
    raise ValueError("Expected two target classes.")

print("\nPARTICIPANT-WISE MODEL COMPARISON")
print("=" * 75)

print(f"Total repetitions: {len(df)}")
print(f"Participants: {df[GROUP].nunique()}")
print(f"Models: {len(MODELS)}")


# --------------------------------------------------
# 3. Prepare target and participant groups
# --------------------------------------------------

y = df[TARGET].astype(int).to_numpy()
groups = df[GROUP].to_numpy()

logo = LeaveOneGroupOut()

results = []
prediction_records = []


# --------------------------------------------------
# 4. Evaluate each model using LOPO
# --------------------------------------------------

for model_name, selected_features in MODELS.items():

    print("\n" + "=" * 75)
    print(f"MODEL: {model_name}")
    print(f"Number of features: {len(selected_features)}")
    print("=" * 75)

    fold_predictions = np.full(len(df), -1, dtype=int)

    for fold_number, (train_index, test_index) in enumerate(
        logo.split(df[selected_features], y, groups),
        start=1
    ):

        X_train = df.iloc[train_index][selected_features]
        X_test = df.iloc[test_index][selected_features]

        y_train = y[train_index]
        y_test = y[test_index]

        model = Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42
                )
            )
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        fold_predictions[test_index] = predictions

        participant_id = groups[test_index][0]

        accuracy = accuracy_score(y_test, predictions)

        balanced_accuracy = balanced_accuracy_score(
            y_test, predictions
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        results.append({
            "model": model_name,
            "participant_id": participant_id,
            "test_repetitions": len(test_index),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "f1_score": f1,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        })

        for position, actual, predicted in zip(
            test_index, y_test, predictions
        ):
            prediction_records.append({
                "model": model_name,
                "participant_id": participant_id,
                "video_id": df.iloc[position]["video_id"],
                "repetition_number": df.iloc[position][
                    "repetition_number"
                ],
                "actual_correctness": actual,
                "predicted_correctness": predicted,
            })

        print(
            f"Participant {participant_id}: "
            f"Accuracy={accuracy:.3f}, "
            f"Balanced accuracy={balanced_accuracy:.3f}, "
            f"F1={f1:.3f}"
        )

    if np.any(fold_predictions == -1):
        raise ValueError(
            f"Some repetitions were not evaluated: {model_name}"
        )

    # Overall pooled out-of-fold metrics
    pooled_accuracy = accuracy_score(y, fold_predictions)

    pooled_balanced_accuracy = balanced_accuracy_score(
        y, fold_predictions
    )

    pooled_f1 = f1_score(
        y, fold_predictions, zero_division=0
    )

    print("\nOverall pooled performance:")
    print(f"Accuracy: {pooled_accuracy:.3f}")
    print(f"Balanced accuracy: {pooled_balanced_accuracy:.3f}")
    print(f"F1-score: {pooled_f1:.3f}")


# --------------------------------------------------
# 5. Save participant-wise results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(RESULTS_PATH, index=False)

predictions_df = pd.DataFrame(prediction_records)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# --------------------------------------------------
# 6. Display participant-wise comparison
# --------------------------------------------------

print("\n\nPARTICIPANT-WISE BALANCED ACCURACY")
print("=" * 85)

balanced_table = results_df.pivot(
    index="participant_id",
    columns="model",
    values="balanced_accuracy"
)

print(balanced_table.to_string())


print("\n\nPARTICIPANT-WISE F1-SCORE")
print("=" * 85)

f1_table = results_df.pivot(
    index="participant_id",
    columns="model",
    values="f1_score"
)

print(f1_table.to_string())


# --------------------------------------------------
# 7. Calculate macro averages across participants
# --------------------------------------------------

macro_summary = results_df.groupby("model").agg(
    macro_accuracy=("accuracy", "mean"),
    macro_balanced_accuracy=("balanced_accuracy", "mean"),
    macro_f1=("f1_score", "mean"),
).reset_index()

print("\n\nMACRO AVERAGE ACROSS PARTICIPANTS")
print("=" * 85)

print(macro_summary.to_string(index=False))


# --------------------------------------------------
# 8. Final validation
# --------------------------------------------------

expected_predictions = len(df) * len(MODELS)

if len(predictions_df) != expected_predictions:
    raise ValueError(
        "Prediction count does not match expected total."
    )

if predictions_df.duplicated(
    subset=[
        "model",
        "video_id",
        "repetition_number"
    ]
).any():
    raise ValueError("Duplicate predictions detected.")

print("\nSaved:")
print(RESULTS_PATH)
print(PREDICTIONS_PATH)

print("\nALL PARTICIPANT-WISE COMPARISON CHECKS PASSED.")
