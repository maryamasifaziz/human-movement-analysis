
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
# 1. Load experimental dataset
# --------------------------------------------------

DATA_PATH = Path(
    "data/processed/experimental_features.csv"
)

df = pd.read_csv(DATA_PATH).reset_index(drop=True)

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

IDENTIFIERS = [
    "video_id",
    "repetition_number"
]

# --------------------------------------------------
# 2. Initial dataset validation
# --------------------------------------------------

print("\nUNSEEN-PARTICIPANT DATASET VALIDATION")
print("=" * 75)

print(f"Total repetitions: {len(df)}")
print(f"Participants: {df[GROUP].nunique()}")
print(f"Model features: {len(FEATURES)}")

assert len(df) == 73
assert df[GROUP].nunique() == 8
assert df[TARGET].isin([0, 1]).all()

assert df[FEATURES].notnull().all().all()

assert np.isfinite(
    df[FEATURES].to_numpy()
).all()

assert not df.duplicated(
    subset=["video_id", "repetition_number"]
).any()

# Every participant must have both classes.
for participant in sorted(df[GROUP].unique()):

    labels = set(
        df.loc[df[GROUP] == participant, TARGET]
    )

    assert labels == {0, 1}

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
# 4. Leave-One-Participant-Out evaluation
# --------------------------------------------------

results = []
all_predictions = []

participants = sorted(df[GROUP].unique())

print("\nUNSEEN-PARTICIPANT EVALUATION")
print("=" * 75)

for participant in participants:

    # Hold out one complete participant.
    train_data = df[
        df[GROUP] != participant
    ].copy()

    test_data = df[
        df[GROUP] == participant
    ].copy()

    # --------------------------------------------------
    # Verify participant separation
    # --------------------------------------------------

    train_participants = set(train_data[GROUP])
    test_participants = set(test_data[GROUP])

    assert train_participants.isdisjoint(
        test_participants
    )

    assert test_participants == {participant}

    assert len(train_participants) == 7

    assert set(train_data[TARGET]) == {0, 1}
    assert set(test_data[TARGET]) == {0, 1}

    # --------------------------------------------------
    # Prepare training and testing data
    # --------------------------------------------------

    X_train = train_data[FEATURES]
    y_train = train_data[TARGET]

    X_test = test_data[FEATURES]
    y_test = test_data[TARGET]

    # Create a fresh model for every fold.
    model = create_model()

    # Fit scaler and classifier using seven participants.
    model.fit(X_train, y_train)

    # Predict the completely unseen participant.
    predictions = model.predict(X_test)

    # --------------------------------------------------
    # Calculate evaluation metrics
    # --------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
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
    # Display fold results
    # --------------------------------------------------

    print(f"\nHeld-out participant: {participant}")

    print(f"Training repetitions: {len(train_data)}")
    print(f"Testing repetitions: {len(test_data)}")

    print(f"Training participants: {len(train_participants)}")
    print(f"Testing participants: {len(test_participants)}")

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

# Verify every repetition was tested exactly once.
assert len(predictions_df) == 73

assert not predictions_df.duplicated(
    subset=["video_id", "repetition_number"]
).any()

assert set(
    zip(
        predictions_df["video_id"],
        predictions_df["repetition_number"]
    )
) == set(
    zip(
        df["video_id"],
        df["repetition_number"]
    )
)

assert len(results_df) == 8

# --------------------------------------------------
# 6. Participant-level results
# --------------------------------------------------

print("\nPER-PARTICIPANT RESULTS")
print("=" * 75)

print(
    results_df.round(3).to_string(index=False)
)

# --------------------------------------------------
# 7. Macro average across participants
# --------------------------------------------------

print("\nMACRO AVERAGE ACROSS PARTICIPANTS")
print("=" * 75)

metric_columns = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score"
]

macro_results = results_df[
    metric_columns
].mean()

print(
    macro_results.round(3).to_string()
)

# --------------------------------------------------
# 8. Overall out-of-fold results
# --------------------------------------------------

print("\nOVERALL OUT-OF-FOLD RESULTS")
print("=" * 75)

overall_accuracy = accuracy_score(
    predictions_df["actual"],
    predictions_df["predicted"]
)

overall_balanced_accuracy = balanced_accuracy_score(
    predictions_df["actual"],
    predictions_df["predicted"]
)

overall_precision = precision_score(
    predictions_df["actual"],
    predictions_df["predicted"],
    zero_division=0
)

overall_recall = recall_score(
    predictions_df["actual"],
    predictions_df["predicted"],
    zero_division=0
)

overall_f1 = f1_score(
    predictions_df["actual"],
    predictions_df["predicted"],
    zero_division=0
)

print(f"Accuracy: {overall_accuracy:.3f}")
print(f"Balanced accuracy: {overall_balanced_accuracy:.3f}")
print(f"Precision: {overall_precision:.3f}")
print(f"Recall: {overall_recall:.3f}")
print(f"F1-score: {overall_f1:.3f}")

print("\nOverall confusion matrix:")

overall_matrix = confusion_matrix(
    predictions_df["actual"],
    predictions_df["predicted"],
    labels=[0, 1]
)

print(overall_matrix)

# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_DIR / "unseen_participant_results.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "unseen_participant_predictions.csv",
    index=False
)

print("\nSaved evaluation files:")

print(
    "- data/processed/unseen_participant_results.csv"
)

print(
    "- data/processed/unseen_participant_predictions.csv"
)

print("\nALL UNSEEN-PARTICIPANT EVALUATION CHECKS PASSED.")
