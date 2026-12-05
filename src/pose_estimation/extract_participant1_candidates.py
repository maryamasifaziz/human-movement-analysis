
import cv2
import mediapipe as mp
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

METADATA_PATH = Path(
    "data/processed/participant1_candidate_repetitions.csv"
)

VIDEO_DIR = Path("data/raw/participant1_review")

OUTPUT_PATH = Path(
    "data/processed/participant1_candidate_landmarks.csv"
)

SUMMARY_PATH = Path(
    "data/processed/participant1_candidate_extraction_summary.csv"
)

VIDEO_FILES = {
    "PM_000": "PM_000-Camera17-30fps.mp4",
    "PM_001": "PM_001-Camera17-30fps.mp4",
}

# --------------------------------------------------
# 2. Load metadata
# --------------------------------------------------

metadata = pd.read_csv(METADATA_PATH)

print(f"Candidate repetitions found: {len(metadata)}")

all_landmarks = []
all_summaries = []

mp_pose = mp.solutions.pose

# --------------------------------------------------
# 3. Process each repetition
# --------------------------------------------------

for _, rep in metadata.iterrows():

    video_id = rep["video_id"]
    repetition_number = int(rep["repetition_number"])

    video_path = VIDEO_DIR / VIDEO_FILES[video_id]

    first_frame = int(rep["first_frame"])
    last_frame = int(rep["last_frame"])

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        continue

    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)

    fps = cap.get(cv2.CAP_PROP_FPS)

    detected_frames = 0
    total_frames = 0
    repetition_landmarks = []

    # Fresh Pose instance for every repetition.
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        for frame_number in range(first_frame, last_frame + 1):

            success, frame = cap.read()

            if not success:
                break

            total_frames += 1

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                detected_frames += 1
                landmarks = results.pose_landmarks.landmark
                pose_detected = True
            else:
                landmarks = [None] * 33
                pose_detected = False

            for landmark_id in range(33):

                landmark = landmarks[landmark_id]

                if landmark is not None:
                    x = landmark.x
                    y = landmark.y
                    z = landmark.z
                    visibility = landmark.visibility
                    landmark_name = (
                        mp_pose.PoseLandmark(landmark_id).name
                    )
                else:
                    x = None
                    y = None
                    z = None
                    visibility = None
                    landmark_name = (
                        mp_pose.PoseLandmark(landmark_id).name
                    )

                repetition_landmarks.append({
                    "video_id": video_id,
                    "person_id": int(rep["person_id"]),
                    "repetition_number": repetition_number,
                    "exercise_id": int(rep["exercise_id"]),
                    "exercise_subtype": rep["exercise_subtype"],
                    "correctness": int(rep["correctness"]),
                    "frame_number": frame_number,
                    "timestamp_seconds": frame_number / fps,
                    "landmark_id": landmark_id,
                    "landmark_name": landmark_name,
                    "x": x,
                    "y": y,
                    "z": z,
                    "visibility": visibility,
                    "pose_detected": pose_detected,
                })

    cap.release()

    all_landmarks.extend(repetition_landmarks)

    detection_rate = (
        detected_frames / total_frames * 100
        if total_frames else 0
    )

    all_summaries.append({
        "video_id": video_id,
        "person_id": int(rep["person_id"]),
        "repetition_number": repetition_number,
        "correctness": int(rep["correctness"]),
        "expected_frames": last_frame - first_frame + 1,
        "processed_frames": total_frames,
        "detected_frames": detected_frames,
        "detection_rate_percent": detection_rate,
    })

    print(
        f"{video_id} | Rep {repetition_number} | "
        f"Frames: {total_frames} | "
        f"Detected: {detected_frames} | "
        f"Detection: {detection_rate:.2f}%"
    )

# --------------------------------------------------
# 4. Save outputs
# --------------------------------------------------

landmarks_df = pd.DataFrame(all_landmarks)
summary_df = pd.DataFrame(all_summaries)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

landmarks_df.to_csv(OUTPUT_PATH, index=False)
summary_df.to_csv(SUMMARY_PATH, index=False)

# --------------------------------------------------
# 5. Final summary
# --------------------------------------------------

print("\n" + "=" * 65)
print("PARTICIPANT 1 POSE EXTRACTION SUMMARY")
print("=" * 65)

print(f"Repetitions processed: {len(summary_df)}")
print(f"Landmark records: {len(landmarks_df)}")
print(f"Total frames: {summary_df['processed_frames'].sum()}")
print(f"Detected frames: {summary_df['detected_frames'].sum()}")

overall_detection = (
    summary_df["detected_frames"].sum()
    / summary_df["processed_frames"].sum()
    * 100
)

print(f"Overall detection rate: {overall_detection:.2f}%")

print(f"\nSaved landmarks: {OUTPUT_PATH}")
print(f"Saved summary: {SUMMARY_PATH}")
