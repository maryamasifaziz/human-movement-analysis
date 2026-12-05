
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

from pathlib import Path

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

METADATA_PATH = Path(
    "data/processed/expanded_arm_abduction_repetitions.csv"
)

VIDEO_DIR = Path("data/raw/selected_videos")

OUTPUT_PATH = Path(
    "data/processed/expanded_arm_abduction_landmarks.csv"
)

SUMMARY_PATH = Path(
    "data/processed/expanded_arm_abduction_extraction_summary.csv"
)

VIDEO_FILES = {
    "PM_012": "PM_012-Camera17-30fps.mp4",
    "PM_023": "PM_023-Camera17-30fps.mp4",
    "PM_032": "PM_032-Camera17-30fps.mp4",
    "PM_039": "PM_039-Camera17-30fps.mp4",
    "PM_109": "PM_109-Camera17-30fps.mp4",
    "PM_114": "PM_114-Camera17-30fps.mp4",
    "PM_122": "PM_122-Camera17-30fps.mp4"
}

# --------------------------------------------------
# 2. Load repetition metadata
# --------------------------------------------------

metadata = pd.read_csv(METADATA_PATH)

arm_repetitions = metadata[
    metadata["exercise_id"] == 1
].copy()

print(
    f"Arm-abduction repetitions found: "
    f"{len(arm_repetitions)}"
)

# --------------------------------------------------
# 3. Initialize MediaPipe configuration
# --------------------------------------------------

mp_pose = mp.solutions.pose

all_landmarks = []
repetition_results = []

# --------------------------------------------------
# 4. Process each repetition
# --------------------------------------------------

for _, repetition in arm_repetitions.iterrows():

    video_id = repetition["video_id"]

    repetition_number = int(
        repetition["repetition_number"]
    )

    first_frame = int(repetition["first_frame"])
    last_frame = int(repetition["last_frame"])

    video_filename = VIDEO_FILES[video_id]
    video_path = VIDEO_DIR / video_filename

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    pose = None

    try:

        # Create a fresh Pose instance for this repetition.
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_video_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if (
            first_frame < 0
            or last_frame >= total_video_frames
            or first_frame > last_frame
        ):
            raise ValueError(
                f"Invalid frame range for {video_id}, "
                f"repetition {repetition_number}"
            )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            first_frame
        )

        current_frame = first_frame

        processed_frames = 0
        detected_frames = 0

        while current_frame <= last_frame:

            success, frame = cap.read()

            if not success:
                print(
                    f"Could not read frame {current_frame} "
                    f"from {video_id}"
                )
                break

            processed_frames += 1

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = pose.process(rgb_frame)

            pose_detected = (
                results.pose_landmarks is not None
            )

            if pose_detected:

                detected_frames += 1

                landmarks = (
                    results.pose_landmarks.landmark
                )

            else:

                landmarks = None

            for landmark_id in range(33):

                if landmarks is not None:

                    landmark = landmarks[landmark_id]

                    x = landmark.x
                    y = landmark.y
                    z = landmark.z
                    visibility = landmark.visibility

                else:

                    x = np.nan
                    y = np.nan
                    z = np.nan
                    visibility = np.nan

                all_landmarks.append({
                    "video_id": video_id,
                    "person_id": int(
                        repetition["person_id"]
                    ),
                    "repetition_number": repetition_number,
                    "exercise_id": 1,
                    "exercise_subtype": (
                        repetition["exercise_subtype"]
                    ),
                    "correctness": int(
                        repetition["correctness"]
                    ),
                    "frame_number": current_frame,
                    "timestamp_seconds": current_frame / fps,
                    "landmark_id": landmark_id,
                    "landmark_name": (
                        mp_pose.PoseLandmark(
                            landmark_id
                        ).name
                    ),
                    "x": x,
                    "y": y,
                    "z": z,
                    "visibility": visibility,
                    "pose_detected": pose_detected
                })

            current_frame += 1

    finally:

        cap.release()

        if pose is not None:
            pose.close()

    # --------------------------------------------------
    # 5. Record repetition extraction results
    # --------------------------------------------------

    expected_frames = last_frame - first_frame + 1

    detection_rate = (
        detected_frames / processed_frames * 100
        if processed_frames > 0 else 0
    )

    repetition_results.append({
        "video_id": video_id,
        "person_id": int(repetition["person_id"]),
        "repetition_number": repetition_number,
        "correctness": int(repetition["correctness"]),
        "expected_frames": expected_frames,
        "processed_frames": processed_frames,
        "detected_frames": detected_frames,
        "detection_rate_percent": detection_rate
    })

    print(
        f"{video_id} | Rep {repetition_number} | "
        f"Frames: {processed_frames}/{expected_frames} | "
        f"Detection: {detection_rate:.2f}%"
    )

# --------------------------------------------------
# 6. Save landmark data
# --------------------------------------------------

landmark_df = pd.DataFrame(all_landmarks)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

landmark_df.to_csv(
    OUTPUT_PATH,
    index=False
)

# --------------------------------------------------
# 7. Save extraction summary
# --------------------------------------------------

summary_df = pd.DataFrame(repetition_results)

summary_df.to_csv(
    SUMMARY_PATH,
    index=False
)

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\n" + "=" * 60)
print("BATCH POSE EXTRACTION RESULTS")
print("=" * 60)

print(
    f"Repetitions processed: {len(summary_df)}"
)

print(
    f"Total landmark records: {len(landmark_df)}"
)

if not summary_df.empty:

    total_frames = summary_df["processed_frames"].sum()

    detected_frames = summary_df["detected_frames"].sum()

    overall_rate = (
        detected_frames / total_frames * 100
        if total_frames > 0 else 0
    )

    print(f"Total frames processed: {total_frames}")

    print(
        f"Frames with detected pose: {detected_frames}"
    )

    print(
        f"Overall detection rate: {overall_rate:.2f}%"
    )

print(f"\nLandmarks saved to: {OUTPUT_PATH}")
print(f"Summary saved to: {SUMMARY_PATH}")
