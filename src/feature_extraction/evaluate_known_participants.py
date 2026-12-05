
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. Load experimental dataset and split manifest
# --------------------------------------------------

DATA_PATH = Path(
    "data/processed/experimental_features.csv"
)

MANIFEST_PATH = Path(
    "data/processed/experimental_split_manifest.csv"
)

OUTPUT_DIR = Path("data/processed")

df = pd.read_csv(DATA_PATH).reset_index(drop=True)

manifest = pd.read_csv(MANIFEST_PATH)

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

# --------------------------------------------------
# 2. Validate inputs
# --------------------------------------------------

print("\nKNOWN-PARTICIPANT DATASET VALIDATION")
print("=" * 75)

print(f"Total repetitions: {len(df)}")
print(f"Participants: {df[GROUP].nunique()}")

known_manifest = manifest[
    manifest["experiment"] == "known_participants"
].copy()

print(f"Known-participant split entries: {len(known_manifest)}")

assert len(df) == 73
assert df[GROUP].nunique() == 8
assert len(known_manifest) == 146 - 73

assert known_manifest["row_id"].between(
    0, len(df) - 1
).all()

assert set(known_manifest["split"]) == {
    "train", "test"
}

assert np.isfinite(
    df[FEATURES].to_numpy()
).all()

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
# 4. Known-participant evaluation
# --------------------------------------------------

results = []
all_predictions = []

participants = sorted(df[GROUP].unique())

print("\nKNOWN-PARTICIPANT EVALUATION")
print("=" * 75)

for participant in participants:

    participant_manifest = known_manifest[
        known_manifest["fold"] == participant
    ]

    train_ids = participant_manifest.loc[
        participant_manifest["split"] == "train",
        "row_id"
    ].astype(int).tolist()

    test_ids = participant_manifest.loc[
        participant_manifest["split"] == "test",
        "row_id"
    ].astype(int).tolist()

    train_data = df.loc[train_ids].copy()
    test_data = df.loc[test_ids].copy()

    # --------------------------------------------------
    # Verify split integrity
    # --------------------------------------------------

    assert set(train_ids).isdisjoint(set(test_ids))

    assert set(train_data[GROUP]) == {participant}
    assert set(test_data[GROUP]) == {participant}

    assert len(train_data) + len(test_data) == len(
        df[df[GROUP] == participant]
    )

    assert set(train_data[TARGET]) == {0, 1}
    assert set(test_data[TARGET]) == {0, 1}

    # --------------------------------------------------
    # Prepare training and testing data
    # --------------------------------------------------

    X_train = train_data[FEATURES]
    y_train = train_data[TARGET]

    X_test = test_data[FEATURES]
    y_test = test_data[TARGET]

    # Create a separate personalized model.
    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------

    accuracy = accuracy_score(
        y_test, predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    # --------------------------------------------------
    # Store participant-level results
    # --------------------------------------------------

    results.append({
        "person_id": participant,
        "training_repetitions": len(train_data),
        "test_repetitions": len(test_data),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    })

    # --------------------------------------------------
    # Store individual predictions
    # --------------------------------------------------

    for (_, row), prediction in zip(
        test_data.iterrows(),
        predictions
    ):

        all_predictions.append({
            "video_id": row["video_id"],
            "repetition_number": row["repetition_number"],
            "person_id": row[GROUP],
            "actual": int(row[TARGET]),
            "predicted": int(prediction)
        })

    # --------------------------------------------------
    # Display participant results
    # --------------------------------------------------

    print(f"\nParticipant: {participant}")
    print(f"Training repetitions: {len(train_data)}")
    print(f"Testing repetitions: {len(test_data)}")

    print(f"Accuracy: {accuracy:.3f}")
    print(f"Balanced accuracy: {balanced_accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-score: {f1:.3f}")

    print("Confusion matrix:")
    print(matrix)

# --------------------------------------------------
# 5. Aggregate results
# --------------------------------------------------

results_df = pd.DataFrame(results)

predictions_df = pd.DataFrame(
    all_predictions
)

# Every participant must have one result.
assert len(results_df) == 8

# Every known-participant test repetition must
# receive exactly one prediction.
assert len(predictions_df) == 20

assert not predictions_df.duplicated(
    subset=["video_id", "repetition_number"]
).any()

# --------------------------------------------------
# 6. Macro average across participants
# --------------------------------------------------

print("\nPER-PARTICIPANT RESULTS")
print("=" * 75)

print(
    results_df.round(3).to_string(index=False)
)

metric_columns = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score"
]

print("\nMACRO AVERAGE ACROSS PARTICIPANTS")
print("=" * 75)

print(
    results_df[metric_columns]
    .mean()
    .round(3)
    .to_string()
)

# --------------------------------------------------
# 7. Overall results
# --------------------------------------------------

print("\nOVERALL KNOWN-PARTICIPANT RESULTS")
print("=" * 75)

print(
    "Accuracy:",
    round(
        accuracy_score(
            predictions_df["actual"],
            predictions_df["predicted"]
        ), 3
    )
)

print(
    "Balanced accuracy:",
    round(
        balanced_accuracy_score(
            predictions_df["actual"],
            predictions_df["predicted"]
        ), 3
    )
)

print(
    "F1-score:",
    round(
        f1_score(
            predictions_df["actual"],
            predictions_df["predicted"],
            zero_division=0
        ), 3
    )
)

print("\nOverall confusion matrix:")

print(
    confusion_matrix(
        predictions_df["actual"],
        predictions_df["predicted"],
        labels=[0, 1]
    )
)

# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_DIR / "known_participant_results.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "known_participant_predictions.csv",
    index=False
)

print("\nSaved:")
print("- data/processed/known_participant_results.csv")
print("- data/processed/known_participant_predictions.csv")

print("\nALL KNOWN-PARTICIPANT EVALUATION CHECKS PASSED.")
