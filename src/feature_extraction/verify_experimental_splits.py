
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. Load experimental dataset
# --------------------------------------------------

DATA_PATH = Path(
    "data/processed/experimental_features.csv"
)

OUTPUT_PATH = Path(
    "data/processed/experimental_split_manifest.csv"
)

df = pd.read_csv(DATA_PATH).reset_index(drop=True)

# Assign a unique identifier to every experimental row.
df["row_id"] = df.index

TARGET = "correctness"
GROUP = "person_id"

IDENTIFIERS = [
    "video_id",
    "repetition_number"
]

manifest = []

# --------------------------------------------------
# 2. Initial dataset validation
# --------------------------------------------------

print("\nEXPERIMENTAL DATASET")
print("=" * 75)

print(f"Total repetitions: {len(df)}")
print(f"Participants: {df[GROUP].nunique()}")

assert len(df) == 73
assert df[GROUP].nunique() == 8

assert not df.duplicated(
    subset=["video_id", "repetition_number"]
).any()

assert df[TARGET].isin([0, 1]).all()

# Every participant must have both correctness classes.
for participant in sorted(df[GROUP].unique()):

    participant_labels = set(
        df.loc[df[GROUP] == participant, TARGET]
    )

    assert participant_labels == {0, 1}, (
        f"Participant {participant} does not have both classes."
    )

# --------------------------------------------------
# 3. Experiment 1: Known participants
# --------------------------------------------------

print("\nEXPERIMENT 1: KNOWN-PARTICIPANT SPLITS")
print("=" * 75)

for participant in sorted(df[GROUP].unique()):

    participant_data = df[
        df[GROUP] == participant
    ]

    train_data, test_data = train_test_split(
        participant_data,
        test_size=0.25,
        random_state=42,
        stratify=participant_data[TARGET]
    )

    # Store training rows.
    for _, row in train_data.iterrows():

        manifest.append({
            "experiment": "known_participants",
            "fold": participant,
            "row_id": row["row_id"],
            "video_id": row["video_id"],
            "repetition_number": row["repetition_number"],
            "person_id": row[GROUP],
            "correctness": row[TARGET],
            "split": "train"
        })

    # Store testing rows.
    for _, row in test_data.iterrows():

        manifest.append({
            "experiment": "known_participants",
            "fold": participant,
            "row_id": row["row_id"],
            "video_id": row["video_id"],
            "repetition_number": row["repetition_number"],
            "person_id": row[GROUP],
            "correctness": row[TARGET],
            "split": "test"
        })

    # Personal baseline uses correct training repetitions only.
    baseline_data = train_data[
        train_data[TARGET] == 1
    ]

    print(
        f"Participant {participant}: "
        f"Train={len(train_data)}, "
        f"Test={len(test_data)}, "
        f"Training correct repetitions={len(baseline_data)}, "
        f"Training incorrect repetitions="
        f"{(train_data[TARGET] == 0).sum()}"
    )

    # Verify no row appears in both sets.
    assert set(train_data["row_id"]).isdisjoint(
        set(test_data["row_id"])
    )

    # Verify both classes are present.
    assert set(train_data[TARGET]) == {0, 1}
    assert set(test_data[TARGET]) == {0, 1}

    # Verify the participant is the same in both sets.
    assert set(train_data[GROUP]) == {participant}
    assert set(test_data[GROUP]) == {participant}

    # Verify complete coverage.
    assert len(train_data) + len(test_data) == len(
        participant_data
    )

# --------------------------------------------------
# 4. Experiment 2: Unseen participants
# --------------------------------------------------

print("\nEXPERIMENT 2: LEAVE-ONE-PARTICIPANT-OUT")
print("=" * 75)

for participant in sorted(df[GROUP].unique()):

    train_data = df[
        df[GROUP] != participant
    ]

    test_data = df[
        df[GROUP] == participant
    ]

    fold = participant

    # Store training rows.
    for _, row in train_data.iterrows():

        manifest.append({
            "experiment": "unseen_participants",
            "fold": fold,
            "row_id": row["row_id"],
            "video_id": row["video_id"],
            "repetition_number": row["repetition_number"],
            "person_id": row[GROUP],
            "correctness": row[TARGET],
            "split": "train"
        })

    # Store testing rows.
    for _, row in test_data.iterrows():

        manifest.append({
            "experiment": "unseen_participants",
            "fold": fold,
            "row_id": row["row_id"],
            "video_id": row["video_id"],
            "repetition_number": row["repetition_number"],
            "person_id": row[GROUP],
            "correctness": row[TARGET],
            "split": "test"
        })

    train_participants = set(train_data[GROUP])
    test_participants = set(test_data[GROUP])

    # Verify that no participant appears in both sets.
    assert train_participants.isdisjoint(
        test_participants
    )

    assert test_participants == {participant}

    # Verify both classes are present.
    assert set(train_data[TARGET]) == {0, 1}
    assert set(test_data[TARGET]) == {0, 1}

    # Verify complete repetition coverage.
    assert len(train_data) + len(test_data) == len(df)

    print(
        f"Held-out participant {participant}: "
        f"Train={len(train_data)}, "
        f"Test={len(test_data)}, "
        f"Training participants={len(train_participants)}, "
        f"Test participants={len(test_participants)}"
    )

# --------------------------------------------------
# 5. Create split manifest
# --------------------------------------------------

manifest_df = pd.DataFrame(manifest)

# --------------------------------------------------
# 6. Final verification
# --------------------------------------------------

print("\nFINAL SPLIT VERIFICATION")
print("=" * 75)

# Expected number of entries:
# Known participants: 73 training + 73 testing.
# Unseen participants: 8 folds, each with 73 entries.

assert len(manifest_df) == 73 + (73 * 8)

# Every experiment/fold must contain each repetition exactly once.
for (experiment, fold), fold_data in manifest_df.groupby(
    ["experiment", "fold"]
):

    assert len(fold_data) == 73 if (
        experiment == "unseen_participants"
    ) else len(fold_data) == len(
        df[df[GROUP] == fold]
    )

    assert fold_data["row_id"].nunique() == (
        73 if experiment == "unseen_participants"
        else len(fold_data)
    ) if experiment == "unseen_participants" else True

# Verify every repetition appears exactly once in each
# known-participant fold belonging to its participant.
known_manifest = manifest_df[
    manifest_df["experiment"] == "known_participants"
]

for participant in sorted(df[GROUP].unique()):

    participant_manifest = known_manifest[
        known_manifest["fold"] == participant
    ]

    assert participant_manifest["row_id"].nunique() == len(
        df[df[GROUP] == participant]
    )

    assert set(participant_manifest["split"]) == {
        "train",
        "test"
    }

# Verify each repetition is tested exactly once across LOPO folds.
unseen_manifest = manifest_df[
    manifest_df["experiment"] == "unseen_participants"
]

unseen_test = unseen_manifest[
    unseen_manifest["split"] == "test"
]

assert len(unseen_test) == 73
assert unseen_test["row_id"].nunique() == 73

# Verify no duplicate row assignments within an experiment/fold.
assert not manifest_df.duplicated(
    subset=["experiment", "fold", "row_id"]
).any()

print("\nEntries by experiment and split:")

print(
    manifest_df.groupby(
        ["experiment", "split"]
    ).size().to_string()
)

print("\nSplit manifest shape:")
print(manifest_df.shape)

# --------------------------------------------------
# 7. Save split manifest
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

manifest_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print(f"\nSaved to: {OUTPUT_PATH}")

print("\nALL SPLIT VERIFICATION CHECKS PASSED.")

