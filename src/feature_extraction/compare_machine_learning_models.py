
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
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
from sklearn.svm import SVC


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/experimental_features.csv"
)

RESULTS_PATH = Path(
    "data/processed/model_comparison_results.csv"
)

PREDICTIONS_PATH = Path(
    "data/processed/model_comparison_predictions.csv"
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

REDUCED_FEATURES = [
    "raising_duration_seconds",
    "minimum_angle_degrees",
]


# --------------------------------------------------
# 2. Define feature configurations
# --------------------------------------------------

FEATURE_CONFIGURATIONS = {
    "All_8_features": ALL_FEATURES,
    "Reduced_2_features": REDUCED_FEATURES,
}


# --------------------------------------------------
# 3. Define model creation function
# --------------------------------------------------

def create_model(model_name):

    if model_name == "Logistic_Regression":

        return Pipeline([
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

    elif model_name == "Random_Forest":

        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "SVM":

        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    C=1.0,
                    gamma="scale",
                    random_state=42
                )
            )
        ])

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )


# --------------------------------------------------
# 4. Load and validate dataset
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

if df[GROUP].nunique() < 2:
    raise ValueError("At least two participants are required.")

if df[TARGET].nunique() != 2:
    raise ValueError("Expected two target classes.")

print("\nMACHINE LEARNING MODEL COMPARISON")
print("=" * 75)

print(f"Total repetitions: {len(df)}")
print(f"Participants: {df[GROUP].nunique()}")
print(f"Available features: {len(ALL_FEATURES)}")
print("Algorithms: 3")
print("Feature configurations: 2")
print("Total experiments: 6")


# --------------------------------------------------
# 5. Prepare target and participant groups
# --------------------------------------------------

y = df[TARGET].astype(int).to_numpy()
groups = df[GROUP].to_numpy()

logo = LeaveOneGroupOut()

model_names = [
    "Logistic_Regression",
    "Random_Forest",
    "SVM",
]

results = []
prediction_records = []


# --------------------------------------------------
# 6. Run all model experiments
# --------------------------------------------------

for feature_config_name, selected_features in (
    FEATURE_CONFIGURATIONS.items()
):

    for model_name in model_names:

        experiment_name = (
            f"{model_name}_{feature_config_name}"
        )

        print("\n" + "=" * 75)
        print(f"EXPERIMENT: {experiment_name}")
        print(f"Number of features: {len(selected_features)}")
        print("=" * 75)

        fold_predictions = np.full(
            len(df), -1, dtype=int
        )

        for fold_number, (train_index, test_index) in enumerate(
            logo.split(
                df[selected_features],
                y,
                groups
            ),
            start=1
        ):

            X_train = df.iloc[train_index][selected_features]
            X_test = df.iloc[test_index][selected_features]

            y_train = y[train_index]
            y_test = y[test_index]

            model = create_model(model_name)

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            fold_predictions[test_index] = predictions

            participant_id = groups[test_index][0]

            participant_accuracy = accuracy_score(
                y_test, predictions
            )

            participant_balanced_accuracy = (
                balanced_accuracy_score(
                    y_test, predictions
                )
            )

            participant_f1 = f1_score(
                y_test,
                predictions,
                zero_division=0
            )

            print(
                f"Participant {participant_id}: "
                f"Accuracy={participant_accuracy:.3f}, "
                f"Balanced accuracy="
                f"{participant_balanced_accuracy:.3f}, "
                f"F1={participant_f1:.3f}"
            )

            tn, fp, fn, tp = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            ).ravel()

            results.append({
                "experiment": experiment_name,
                "model": model_name,
                "feature_configuration": feature_config_name,
                "participant_id": participant_id,
                "test_repetitions": len(test_index),
                "accuracy": participant_accuracy,
                "balanced_accuracy": (
                    participant_balanced_accuracy
                ),
                "f1_score": participant_f1,
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
            })

            for position, actual, predicted in zip(
                test_index, y_test, predictions
            ):

                prediction_records.append({
                    "experiment": experiment_name,
                    "model": model_name,
                    "feature_configuration": (
                        feature_config_name
                    ),
                    "participant_id": participant_id,
                    "video_id": df.iloc[position]["video_id"],
                    "repetition_number": df.iloc[position][
                        "repetition_number"
                    ],
                    "actual_correctness": actual,
                    "predicted_correctness": predicted,
                })

        if np.any(fold_predictions == -1):
            raise ValueError(
                f"Missing predictions in {experiment_name}"
            )

        # Overall pooled out-of-fold performance

        pooled_accuracy = accuracy_score(
            y, fold_predictions
        )

        pooled_balanced_accuracy = (
            balanced_accuracy_score(
                y, fold_predictions
            )
        )

        pooled_f1 = f1_score(
            y,
            fold_predictions,
            zero_division=0
        )

        print("\nOverall pooled performance:")
        print(f"Accuracy: {pooled_accuracy:.3f}")
        print(
            f"Balanced accuracy: "
            f"{pooled_balanced_accuracy:.3f}"
        )
        print(f"F1-score: {pooled_f1:.3f}")


# --------------------------------------------------
# 7. Save detailed results
# --------------------------------------------------

results_df = pd.DataFrame(results)

predictions_df = pd.DataFrame(
    prediction_records
)

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# --------------------------------------------------
# 8. Calculate macro averages by experiment
# --------------------------------------------------

macro_summary = results_df.groupby(
    "experiment"
).agg(
    macro_accuracy=("accuracy", "mean"),
    macro_balanced_accuracy=(
        "balanced_accuracy", "mean"
    ),
    macro_f1=("f1_score", "mean"),
).reset_index()


# --------------------------------------------------
# 9. Calculate pooled metrics from saved predictions
# --------------------------------------------------

pooled_records = []

for experiment_name, experiment_predictions in (
    predictions_df.groupby("experiment")
):

    actual = experiment_predictions[
        "actual_correctness"
    ]

    predicted = experiment_predictions[
        "predicted_correctness"
    ]

    pooled_records.append({
        "experiment": experiment_name,
        "pooled_accuracy": accuracy_score(
            actual, predicted
        ),
        "pooled_balanced_accuracy": (
            balanced_accuracy_score(
                actual, predicted
            )
        ),
        "pooled_f1": f1_score(
            actual,
            predicted,
            zero_division=0
        ),
    })

pooled_summary = pd.DataFrame(
    pooled_records
)

final_summary = macro_summary.merge(
    pooled_summary,
    on="experiment"
)


# --------------------------------------------------
# 10. Display final comparison
# --------------------------------------------------

final_summary = final_summary.sort_values(
    by="pooled_balanced_accuracy",
    ascending=False
).reset_index(drop=True)

print("\n\nFINAL MODEL COMPARISON")
print("=" * 110)

print(final_summary.to_string(index=False))


# --------------------------------------------------
# 11. Validation
# --------------------------------------------------

expected_predictions = (
    len(df) * len(model_names) *
    len(FEATURE_CONFIGURATIONS)
)

if len(predictions_df) != expected_predictions:
    raise ValueError(
        "Unexpected number of predictions."
    )

if predictions_df.duplicated(
    subset=[
        "experiment",
        "video_id",
        "repetition_number"
    ]
).any():
    raise ValueError(
        "Duplicate predictions detected."
    )

if len(results_df) != (
    df[GROUP].nunique() *
    len(model_names) *
    len(FEATURE_CONFIGURATIONS)
):
    raise ValueError(
        "Unexpected number of participant results."
    )

print("\nSaved:")
print(RESULTS_PATH)
print(PREDICTIONS_PATH)

print("\nALL MODEL COMPARISON CHECKS PASSED.")
