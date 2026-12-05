
import pandas as pd

LANDMARKS_PATH = (
    "data/processed/expanded_arm_abduction_landmarks.csv"
)

df = pd.read_csv(LANDMARKS_PATH)

print("\n----- DATASET STRUCTURE -----")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

print(
    "Unique participants:",
    df["person_id"].nunique()
)

print(
    "Unique repetitions:",
    df[["video_id", "repetition_number"]]
    .drop_duplicates()
    .shape[0]
)

print(
    "Unique frames:",
    df[["video_id", "frame_number"]]
    .drop_duplicates()
    .shape[0]
)

print("\n----- PARTICIPANT DISTRIBUTION -----")

print(
    df[["person_id", "video_id"]]
    .drop_duplicates()
    .sort_values("person_id")
    .to_string(index=False)
)

print("\n----- LANDMARK COMPLETENESS -----")

landmark_counts = (
    df.groupby(
        ["video_id", "repetition_number", "frame_number"]
    )
    .size()
)

print(
    "Frames with exactly 33 landmarks:",
    (landmark_counts == 33).sum()
)

print(
    "Frames with unexpected landmark count:",
    (landmark_counts != 33).sum()
)

print("\nMissing coordinate values:")

print(df[["x", "y", "z"]].isna().sum())

print("\n----- POSE DETECTION -----")

print(df["pose_detected"].value_counts())

print("\n----- VISIBILITY -----")

print(df["visibility"].describe())

print("\n----- VISIBILITY OF IMPORTANT LANDMARKS -----")

important_landmarks = [
    "RIGHT_SHOULDER",
    "RIGHT_ELBOW",
    "RIGHT_WRIST",
    "RIGHT_HIP"
]

important_visibility = df[
    df["landmark_name"].isin(important_landmarks)
]

print(
    important_visibility.groupby("landmark_name")[
        "visibility"
    ].agg(["mean", "min", "std"]).round(4)
)

print("\n----- CORRECTNESS COUNTS -----")

print(
    df[["video_id", "repetition_number", "correctness"]]
    .drop_duplicates()["correctness"]
    .value_counts()
    .sort_index()
)

print("\n----- CORRECTNESS BY PARTICIPANT -----")

print(
    df[
        ["person_id", "video_id", "repetition_number", "correctness"]
    ]
    .drop_duplicates()
    .groupby(["person_id", "correctness"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={0: "Incorrect", 1: "Correct"})
)

print("\n----- VALIDATION COMPLETE -----")
