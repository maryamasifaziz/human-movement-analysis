
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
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

OUTPUT_PATH = Path(
    "data/processed/feature_ablation_results.csv"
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


# --------------------------------------------------
# 2. Define feature ablation experiments
# --------------------------------------------------

EXPERIMENTS = {
    "A_All_features": ALL_FEATURES,

    "B_Without_raising_speed": [
        feature for feature in ALL_FEATURES
        if feature != "average_raising_speed_deg_per_sec"
    ],

    "C_Without_angular_acceleration": [
        feature for feature in ALL_FEATURES
        if feature != "mean_absolute_angular_acceleration_deg_per_sec2"
    ],

    "D_Without_both_negative_features": [
        feature for feature in ALL_FEATURES
        if feature not in [
            "average_raising_speed_deg_per_sec",
            "mean_absolute_angular_acceleration_deg_per_sec2",
        ]
    ],

    "E_Two_positive_importance_features": [
        "raising_duration_seconds",
        "minimum_angle_degrees",
    ],
}


# --------------------------------------------------
# 3. Load and validate dataset
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

print("\nFEATURE ABLATION DATASET VALIDATION")
print("=" * 75)

required_columns = ALL_FEATURES + [TARGET, GROUP]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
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
    raise ValueError("The target must contain two classes.")

print(f"Total repetitions: {len(df)}")
print(f"Participants: {df[GROUP].nunique()}")
print(f"Available features: {len(ALL_FEATURES)}")
print(f"Experiments: {len(EXPERIMENTS)}")

print("\nCorrectness distribution:")
print(df[TARGET].value_counts().sort_index())


# --------------------------------------------------
# 4. Prepare target and participant groups
# --------------------------------------------------

y = df[TARGET].astype(int).to_numpy()
groups = df[GROUP].to_numpy()

logo = LeaveOneGroupOut()

results = []


# --------------------------------------------------
# 5. Run each feature ablation experiment
# --------------------------------------------------

for experiment_name, selected_features in EXPERIMENTS.items():

    print("\n" + "=" * 75)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 75)

    print(f"Number of features: {len(selected_features)}")

    fold_predictions = np.full(len(df), -1, dtype=int)

    for fold_number, (train_index, test_index) in enumerate(
        logo.split(df[selected_features], y, groups),
        start=1
    ):

        X_train = df.iloc[train_index][selected_features]
        X_test = df.iloc[test_index][selected_features]

        y_train = y[train_index]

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

        held_out_person = groups[test_index][0]

        print(
            f"Fold {fold_number}: "
            f"Participant {held_out_person}, "
            f"Test repetitions={len(test_index)}"
        )

    if np.any(fold_predictions == -1):
        raise ValueError(
            f"Some repetitions were not evaluated in {experiment_name}."
        )

    # --------------------------------------------------
    # 6. Calculate overall out-of-fold performance
    # --------------------------------------------------

    accuracy = accuracy_score(y, fold_predictions)

    balanced_accuracy = balanced_accuracy_score(
        y, fold_predictions
    )

    f1 = f1_score(
        y, fold_predictions, zero_division=0
    )

    results.append({
        "experiment": experiment_name,
        "number_of_features": len(selected_features),
        "features": "; ".join(selected_features),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "f1_score": f1,
    })

    print("\nPerformance:")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Balanced accuracy: {balanced_accuracy:.3f}")
    print(f"F1-score: {f1:.3f}")


# --------------------------------------------------
# 7. Save and display comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="balanced_accuracy",
    ascending=False
).reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\n\nFEATURE ABLATION COMPARISON")
print("=" * 100)

print(
    results_df[
        [
            "experiment",
            "number_of_features",
            "accuracy",
            "balanced_accuracy",
            "f1_score",
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(OUTPUT_PATH)

print("\nALL FEATURE ABLATION CHECKS PASSED.")
