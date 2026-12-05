
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/experimental_features.csv"
)

OUTPUT_PATH = Path(
    "data/processed/permutation_feature_importance.csv"
)

FEATURES = [
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2"
]

TARGET = "correctness"
GROUP = "person_id"

N_REPEATS = 30
RANDOM_STATE = 42

# --------------------------------------------------
# 2. Load and validate dataset
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

X = df[FEATURES]
y = df[TARGET]
groups = df[GROUP]

assert len(df) == 73
assert groups.nunique() == 8
assert y.nunique() == 2
assert X.notna().all().all()
assert np.isfinite(X.to_numpy()).all()

print("\nPERMUTATION IMPORTANCE DATASET VALIDATION")
print("=" * 75)

print(f"Total repetitions: {len(df)}")
print(f"Participants: {groups.nunique()}")
print(f"Features: {len(FEATURES)}")
print(f"Permutation repetitions: {N_REPEATS}")

# --------------------------------------------------
# 3. Define model
# --------------------------------------------------

def create_model():

    return Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

# --------------------------------------------------
# 4. Generate leave-one-participant-out folds
# --------------------------------------------------

logo = LeaveOneGroupOut()

fold_models = []

baseline_predictions = np.empty(
    len(df),
    dtype=int
)

print("\nTRAINING LEAVE-ONE-PARTICIPANT-OUT MODELS")
print("=" * 75)

for fold_number, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]

    train_participants = set(
        groups.iloc[train_idx]
    )

    test_participants = set(
        groups.iloc[test_idx]
    )

    assert len(test_participants) == 1
    assert train_participants.isdisjoint(
        test_participants
    )

    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    baseline_predictions[test_idx] = predictions

    fold_models.append({
        "model": model,
        "test_indices": test_idx,
        "X_test": X_test.copy()
    })

    held_out = list(test_participants)[0]

    print(
        f"Fold {fold_number}: "
        f"Held-out participant {held_out}, "
        f"test repetitions={len(test_idx)}"
    )

# --------------------------------------------------
# 5. Calculate baseline performance
# --------------------------------------------------

baseline_accuracy = accuracy_score(
    y,
    baseline_predictions
)

baseline_balanced_accuracy = balanced_accuracy_score(
    y,
    baseline_predictions
)

baseline_f1 = f1_score(
    y,
    baseline_predictions,
    zero_division=0
)

print("\nBASELINE UNSEEN-PARTICIPANT PERFORMANCE")
print("=" * 75)

print(f"Accuracy: {baseline_accuracy:.3f}")
print(
    f"Balanced accuracy: "
    f"{baseline_balanced_accuracy:.3f}"
)
print(f"F1-score: {baseline_f1:.3f}")

# --------------------------------------------------
# 6. Calculate permutation importance
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

importance_results = []

print("\nCALCULATING PERMUTATION IMPORTANCE")
print("=" * 75)

for feature in FEATURES:

    balanced_accuracy_scores = []
    f1_scores = []
    accuracy_scores = []

    for repeat in range(N_REPEATS):

        permuted_predictions = np.empty(
            len(df),
            dtype=int
        )

        for fold in fold_models:

            model = fold["model"]
            test_idx = fold["test_indices"]

            X_test_permuted = fold["X_test"].copy()

            shuffled_values = rng.permutation(
                X_test_permuted[feature].to_numpy()
            )

            X_test_permuted.loc[
                :, feature
            ] = shuffled_values

            predictions = model.predict(
                X_test_permuted
            )

            permuted_predictions[test_idx] = predictions

        accuracy_scores.append(
            accuracy_score(
                y,
                permuted_predictions
            )
        )

        balanced_accuracy_scores.append(
            balanced_accuracy_score(
                y,
                permuted_predictions
            )
        )

        f1_scores.append(
            f1_score(
                y,
                permuted_predictions,
                zero_division=0
            )
        )

    # --------------------------------------------------
    # Importance = baseline - permuted performance
    # --------------------------------------------------

    mean_permuted_balanced_accuracy = np.mean(
        balanced_accuracy_scores
    )

    mean_permuted_f1 = np.mean(f1_scores)

    mean_permuted_accuracy = np.mean(
        accuracy_scores
    )

    importance_results.append({

        "feature": feature,

        "baseline_balanced_accuracy":
            baseline_balanced_accuracy,

        "mean_permuted_balanced_accuracy":
            mean_permuted_balanced_accuracy,

        "balanced_accuracy_importance":
            baseline_balanced_accuracy
            - mean_permuted_balanced_accuracy,

        "importance_std":
            np.std(balanced_accuracy_scores),

        "baseline_f1": baseline_f1,

        "mean_permuted_f1":
            mean_permuted_f1,

        "f1_importance":
            baseline_f1 - mean_permuted_f1,

        "baseline_accuracy":
            baseline_accuracy,

        "mean_permuted_accuracy":
            mean_permuted_accuracy,

        "accuracy_importance":
            baseline_accuracy - mean_permuted_accuracy

    })

    print(
        f"{feature}: "
        f"Balanced accuracy importance="
        f"{baseline_balanced_accuracy - mean_permuted_balanced_accuracy:.4f}"
    )

# --------------------------------------------------
# 7. Sort and display results
# --------------------------------------------------

importance_df = pd.DataFrame(
    importance_results
)

importance_df = importance_df.sort_values(
    by="balanced_accuracy_importance",
    ascending=False
).reset_index(drop=True)

print("\nPERMUTATION FEATURE IMPORTANCE")
print("=" * 75)

print(
    importance_df.round(4).to_string(index=False)
)

# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

importance_df.to_csv(
    OUTPUT_PATH,
    index=False
)

assert len(importance_df) == len(FEATURES)
assert importance_df["feature"].nunique() == len(FEATURES)

print("\nSaved:")
print(OUTPUT_PATH)

print("\nALL PERMUTATION IMPORTANCE CHECKS PASSED.")
