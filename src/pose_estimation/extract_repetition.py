
import cv2
import mediapipe as mp
import pandas as pd

from pathlib import Path
from math import nan

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

VIDEO_ID = "PM_023"
VIDEO_PATH = Path(
    "data/raw/selected_videos/PM_023-Camera17-30fps.mp4"
)

FIRST_FRAME = 35
LAST_FRAME = 175

OUTPUT_PATH = Path(
    "data/processed/PM_023_rep_01_landmarks.csv"
)

# --------------------------------------------------
# 2. Open video
# --------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)

# Move to the first annotated frame.
cap.set(cv2.CAP_PROP_POS_FRAMES, FIRST_FRAME)

# --------------------------------------------------
# 3. Initialize MediaPipe Pose
# --------------------------------------------------

mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --------------------------------------------------
# 4. Process each frame
# --------------------------------------------------

all_landmarks = []

total_frames = 0
detected_frames = 0

current_frame = FIRST_FRAME

while current_frame <= LAST_FRAME:

    success, frame = cap.read()

    if not success:
        print(f"Could not read frame {current_frame}")
        break

    total_frames += 1

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = pose.process(rgb_frame)

    if results.pose_landmarks:
        detected_frames += 1

        for landmark_id, landmark in enumerate(
            results.pose_landmarks.landmark
        ):
            all_landmarks.append({
                "video_id": VIDEO_ID,
                "repetition_number": 1,
                "frame_number": current_frame,
                "timestamp_seconds": current_frame / fps,
                "landmark_id": landmark_id,
                "landmark_name": mp_pose.PoseLandmark(
                    landmark_id
                ).name,
                "x": landmark.x,
                "y": landmark.y,
                "z": landmark.z,
                "visibility": landmark.visibility,
                "pose_detected": True
            })

    else:
        # Preserve the frame even when pose detection fails.
        for landmark_id in range(33):
            all_landmarks.append({
                "video_id": VIDEO_ID,
                "repetition_number": 1,
                "frame_number": current_frame,
                "timestamp_seconds": current_frame / fps,
                "landmark_id": landmark_id,
                "landmark_name": mp_pose.PoseLandmark(
                    landmark_id
                ).name,
                "x": nan,
                "y": nan,
                "z": nan,
                "visibility": nan,
                "pose_detected": False
            })

    current_frame += 1

# --------------------------------------------------
# 5. Release resources
# --------------------------------------------------

pose.close()
cap.release()

# --------------------------------------------------
# 6. Save landmark data
# --------------------------------------------------

df = pd.DataFrame(all_landmarks)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 7. Report results
# --------------------------------------------------

print("\n" + "=" * 50)
print("POSE EXTRACTION RESULTS")
print("=" * 50)

print(f"Video: {VIDEO_ID}")
print(f"Annotated frame range: {FIRST_FRAME}-{LAST_FRAME}")
print(f"Frames processed: {total_frames}")
print(f"Frames with detected pose: {detected_frames}")

if total_frames > 0:
    detection_rate = detected_frames / total_frames * 100
    print(f"Pose detection rate: {detection_rate:.2f}%")

print(f"Total landmark records: {len(df)}")
print(f"Expected landmark records: {total_frames * 33}")
print(f"Output file: {OUTPUT_PATH}")
