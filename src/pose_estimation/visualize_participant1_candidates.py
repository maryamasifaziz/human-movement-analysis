
import cv2
import mediapipe as mp
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

LANDMARKS_PATH = Path(
    "data/processed/participant1_candidate_landmarks.csv"
)

VIDEO_DIR = Path("data/raw/participant1_review")

OUTPUT_DIR = Path(
    "outputs/plots/participant1_pose_inspection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_FILES = {
    "PM_000": "PM_000-Camera17-30fps.mp4",
    "PM_001": "PM_001-Camera17-30fps.mp4",
}

# --------------------------------------------------
# 2. Load landmarks
# --------------------------------------------------

landmarks_df = pd.read_csv(LANDMARKS_PATH)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# --------------------------------------------------
# 3. Inspect midpoint of every repetition
# --------------------------------------------------

for (video_id, repetition_number), group in landmarks_df.groupby(
    ["video_id", "repetition_number"]
):

    group = group.sort_values("frame_number")

    # Select the middle frame.
    midpoint_index = len(group) // 2

    midpoint_frame = int(
        group.iloc[midpoint_index]["frame_number"]
    )

    frame_data = group[
        group["frame_number"] == midpoint_frame
    ].sort_values("landmark_id")

    video_path = VIDEO_DIR / VIDEO_FILES[video_id]

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, midpoint_frame)

    success, frame = cap.read()
    cap.release()

    if not success:
        print(
            f"Could not read {video_id}, "
            f"repetition {repetition_number}"
        )
        continue

    height, width = frame.shape[:2]

    # Draw landmark points.
    points = {}

    for _, row in frame_data.iterrows():

        if pd.isna(row["x"]) or pd.isna(row["y"]):
            continue

        landmark_id = int(row["landmark_id"])

        x = int(row["x"] * width)
        y = int(row["y"] * height)

        points[landmark_id] = (x, y)

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    # Draw skeleton connections.
    for start_id, end_id in mp_pose.POSE_CONNECTIONS:

        if start_id in points and end_id in points:

            cv2.line(
                frame,
                points[start_id],
                points[end_id],
                (255, 0, 0),
                2
            )

    label = (
        f"{video_id} | Rep {repetition_number} | "
        f"Frame {midpoint_frame}"
    )

    cv2.putText(
        frame,
        label,
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    output_path = (
        OUTPUT_DIR /
        f"{video_id}_rep_{repetition_number:02d}.jpg"
    )

    cv2.imwrite(str(output_path), frame)

    print(f"Saved: {output_path}")

print("\nParticipant 1 pose inspection complete.")

