
import cv2
import numpy as np
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

METADATA_PATH = Path(
    "data/processed/expanded_arm_abduction_repetitions.csv"
)

LANDMARKS_PATH = Path(
    "data/processed/expanded_arm_abduction_landmarks.csv"
)

FRAME_OUTPUT_PATH = Path(
    "data/processed/expanded_arm_abduction_frame_angles.csv"
)

FEATURE_OUTPUT_PATH = Path(
    "data/processed/expanded_arm_abduction_features.csv"
)

VIDEO_DIRECTORY = Path("data/raw/selected_videos")

VIDEO_FILES = {
    "PM_012": Path("data/raw/selected_videos/PM_012-Camera17-30fps.mp4"),
    "PM_023": Path("data/raw/selected_videos/PM_023-Camera17-30fps.mp4"),
    "PM_032": Path("data/raw/selected_videos/PM_032-Camera17-30fps.mp4"),
    "PM_039": Path("data/raw/selected_videos/PM_039-Camera17-30fps.mp4"),
    "PM_109": Path("data/raw/selected_videos/PM_109-Camera17-30fps.mp4"),
    "PM_114": Path("data/raw/selected_videos/PM_114-Camera17-30fps.mp4"),
    "PM_122": Path("data/raw/selected_videos/PM_122-Camera17-30fps.mp4"),
    "PM_000": Path("data/raw/participant1_review/PM_000-Camera17-30fps.mp4"),
    "PM_001": Path("data/raw/participant1_review/PM_001-Camera17-30fps.mp4"),
}


SMOOTHING_WINDOW = 5
VISIBILITY_THRESHOLD = 0.5

REQUIRED_LANDMARKS = [
    "RIGHT_SHOULDER",
    "RIGHT_ELBOW",
    "RIGHT_HIP",
]


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def get_video_properties(video_id):
    """Read the resolution and FPS of a video."""

    video_path = video_path = VIDEO_FILES[video_id]

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    cap.release()

    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError(f"Invalid video properties: {video_path}")

    return width, height, fps


def calculate_angle(shoulder, elbow, hip):
    """
    Calculate the 2D angle between:
    - Shoulder-to-elbow vector (upper arm)
    - Shoulder-to-hip vector (torso)

    Coordinates are in pixels.
    """

    upper_arm = elbow - shoulder
    torso = hip - shoulder

    upper_arm_length = np.linalg.norm(upper_arm)
    torso_length = np.linalg.norm(torso)

    if upper_arm_length == 0 or torso_length == 0:
        return np.nan

    dot_product = np.dot(upper_arm, torso)

    cosine = dot_product / (
        upper_arm_length * torso_length
    )

    # Avoid numerical errors outside the valid arccos range.
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def calculate_repetition_features(rep_angles, fps):
    """Calculate summary features for one repetition."""

    rep_angles = rep_angles.sort_values("frame_number").copy()

    angles = rep_angles["arm_angle_degrees"].reset_index(drop=True)
    frames = rep_angles["frame_number"].reset_index(drop=True)

    # Smooth small frame-to-frame fluctuations.
    smoothed = angles.rolling(
        window=SMOOTHING_WINDOW,
        center=True,
        min_periods=1
    ).mean()

    rep_angles["smoothed_angle_degrees"] = smoothed

    # Identify the maximum point in the smoothed movement.
    peak_position = int(np.nanargmax(smoothed.to_numpy()))

    first_frame = int(frames.iloc[0])
    last_frame = int(frames.iloc[-1])
    peak_frame = int(frames.iloc[peak_position])

    start_angle = float(smoothed.iloc[0])
    end_angle = float(smoothed.iloc[-1])
    peak_angle = float(smoothed.iloc[peak_position])
    minimum_angle = float(smoothed.min())

    # Use elapsed time between frame timestamps.
    total_duration = (last_frame - first_frame) / fps

    raising_duration = (peak_frame - first_frame) / fps
    lowering_duration = (last_frame - peak_frame) / fps

    raising_speed = (
        (peak_angle - start_angle) / raising_duration
        if raising_duration > 0 else np.nan
    )

    lowering_speed = (
        (peak_angle - end_angle) / lowering_duration
        if lowering_duration > 0 else np.nan
    )

    # Angular velocity and acceleration from the smoothed angles.
    angle_values = smoothed.to_numpy(dtype=float)

    angular_velocity = np.gradient(angle_values, 1 / fps)
    angular_acceleration = np.gradient(
        angular_velocity, 1 / fps
    )

    mean_absolute_acceleration = float(
        np.mean(np.abs(angular_acceleration))
    )

    return {
        "start_frame": first_frame,
        "peak_frame": peak_frame,
        "end_frame": last_frame,
        "start_angle_degrees": start_angle,
        "end_angle_degrees": end_angle,
        "maximum_angle_degrees": peak_angle,
        "minimum_angle_degrees": minimum_angle,
        "range_of_motion_degrees": peak_angle - minimum_angle,
        "total_duration_seconds": total_duration,
        "raising_duration_seconds": raising_duration,
        "lowering_duration_seconds": lowering_duration,
        "average_raising_speed_deg_per_sec": raising_speed,
        "average_lowering_speed_deg_per_sec": lowering_speed,
        "mean_absolute_angular_acceleration_deg_per_sec2":
            mean_absolute_acceleration,
    }, rep_angles


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

print("Loading metadata and landmark data...")

metadata = pd.read_csv(METADATA_PATH)
landmarks = pd.read_csv(LANDMARKS_PATH)

# Keep only arm-abduction repetitions.
metadata = metadata[metadata["exercise_id"] == 1].copy()

print(f"Arm-abduction repetitions: {len(metadata)}")
print(f"Landmark records: {len(landmarks)}")


# --------------------------------------------------
# 4. EXTRACT ANGLES FOR EACH REPETITION
# --------------------------------------------------

all_frame_angles = []
all_features = []

for _, rep in metadata.iterrows():

    video_id = rep["video_id"]
    person_id = rep["person_id"]
    repetition_number = int(rep["repetition_number"])

    correctness = int(rep["correctness"])

    print(
        f"\nProcessing {video_id}, "
        f"repetition {repetition_number}..."
    )

    width, height, fps = get_video_properties(video_id)

    # Select this repetition's landmarks.
    rep_landmarks = landmarks[
        (landmarks["video_id"] == video_id)
        & (landmarks["repetition_number"] == repetition_number)
    ].copy()

    if rep_landmarks.empty:
        print("WARNING: No landmark data found. Skipping.")
        continue

    # Select the landmarks needed for the angle calculation.
    rep_landmarks = rep_landmarks[
        rep_landmarks["landmark_name"].isin(REQUIRED_LANDMARKS)
    ].copy()

    # Convert normalized coordinates into pixel coordinates.
    rep_landmarks["x_pixel"] = rep_landmarks["x"] * width
    rep_landmarks["y_pixel"] = rep_landmarks["y"] * height

    # Convert the long landmark table into one row per frame.
    coordinates = rep_landmarks.pivot(
        index="frame_number",
        columns="landmark_name",
        values=["x_pixel", "y_pixel", "visibility"]
    )

    coordinates.columns = [
        f"{attribute}_{landmark}"
        for attribute, landmark in coordinates.columns
    ]

    coordinates = coordinates.reset_index()

    # Calculate the angle for every frame.
    frame_records = []

    for _, row in coordinates.iterrows():

        shoulder = np.array([
            row["x_pixel_RIGHT_SHOULDER"],
            row["y_pixel_RIGHT_SHOULDER"]
        ])

        elbow = np.array([
            row["x_pixel_RIGHT_ELBOW"],
            row["y_pixel_RIGHT_ELBOW"]
        ])

        hip = np.array([
            row["x_pixel_RIGHT_HIP"],
            row["y_pixel_RIGHT_HIP"]
        ])

        angle = calculate_angle(shoulder, elbow, hip)

        frame_records.append({
            "video_id": video_id,
            "person_id": person_id,
            "repetition_number": repetition_number,
            "correctness": correctness,
            "frame_number": int(row["frame_number"]),
            "timestamp_seconds": row["frame_number"] / fps,
            "arm_angle_degrees": angle,
            "shoulder_visibility": row[
                "visibility_RIGHT_SHOULDER"
            ],
            "elbow_visibility": row[
                "visibility_RIGHT_ELBOW"
            ],
            "hip_visibility": row[
                "visibility_RIGHT_HIP"
            ],
        })

    rep_frame_angles = pd.DataFrame(frame_records)

    # Calculate repetition-level features.
    features, rep_frame_angles = calculate_repetition_features(
        rep_frame_angles,
        fps
    )

    # Add metadata and data-quality information.
    visibility_columns = [
        "shoulder_visibility",
        "elbow_visibility",
        "hip_visibility",
    ]

    all_visibility = rep_frame_angles[visibility_columns]

    features.update({
        "video_id": video_id,
        "person_id": person_id,
        "repetition_number": repetition_number,
        "exercise_id": int(rep["exercise_id"]),
        "exercise_subtype": rep["exercise_subtype"],
        "correctness": correctness,
        "fps": fps,
        "video_width": width,
        "video_height": height,
        "frames_processed": len(rep_frame_angles),
        "mean_visibility": float(all_visibility.mean().mean()),
        "minimum_visibility": float(all_visibility.min().min()),
        "low_visibility_frames": int(
            (all_visibility.min(axis=1) < VISIBILITY_THRESHOLD).sum()
        ),
        "quality_flag": (
            "CHECK" if
            (all_visibility.min(axis=1) < VISIBILITY_THRESHOLD).any()
            else "PASS"
        ),
    })

    all_features.append(features)
    all_frame_angles.append(rep_frame_angles)

    print(f"Frames analysed: {len(rep_frame_angles)}")
    print(f"Maximum angle: {features['maximum_angle_degrees']:.2f}°")
    print(f"Range of motion: {features['range_of_motion_degrees']:.2f}°")
    print(f"Correctness: {correctness}")
    print(f"Quality: {features['quality_flag']}")


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

if not all_features:
    raise RuntimeError("No repetition features were extracted.")

frame_angles_df = pd.concat(
    all_frame_angles,
    ignore_index=True
)

features_df = pd.DataFrame(all_features)

FRAME_OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

frame_angles_df.to_csv(FRAME_OUTPUT_PATH, index=False)
features_df.to_csv(FEATURE_OUTPUT_PATH, index=False)


# --------------------------------------------------
# 6. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 60)

print(f"Repetitions processed: {len(features_df)}")
print(f"Total frame-angle records: {len(frame_angles_df)}")

print("\nCorrectness distribution:")
print(features_df["correctness"].value_counts().sort_index())

print("\nQuality flags:")
print(features_df["quality_flag"].value_counts())

print("\nOutput files:")
print(FRAME_OUTPUT_PATH)
print(FEATURE_OUTPUT_PATH)

print("\nFeature preview:")
print(
    features_df[
        [
            "video_id",
            "repetition_number",
            "correctness",
            "maximum_angle_degrees",
            "range_of_motion_degrees",
            "raising_duration_seconds",
            "lowering_duration_seconds",
            "quality_flag",
        ]
    ].to_string(index=False)
)
