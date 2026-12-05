from pathlib import Path
import pandas as pd
import cv2

METADATA_PATH = Path("data/metadata/Segmentation.csv")
VIDEO_DIR = Path("data/raw/selected_videos")

# Read the dataset annotations.
df = pd.read_csv(METADATA_PATH, sep=";")

# The four videos selected for our pilot study.
selected_videos = {
    "PM_023": "PM_023-Camera17-30fps.mp4",
    "PM_039": "PM_039-Camera17-30fps.mp4",
    "PM_043": "PM_043-Camera18-30fps-transposed.mp4",
    "PM_105": "PM_105-Camera18-30fps-transposed.mp4",
}

# Keep only repetitions belonging to our selected participants
# and exercises.
pilot = df[
    (
        ((df["exercise_id"] == 1) & df["person_id"].isin([3, 5]))
        |
        ((df["exercise_id"] == 6) & df["person_id"].isin([5, 6]))
    )
].copy()

# Keep only the selected camera and recording.
pilot = pilot[
    (
        (pilot["video_id"].isin(["PM_023", "PM_039"]))
        & (pilot["cam17_orientation"] == "front")
        & (pilot["extra_person_in_cam17"] == 0)
    )
    |
    (
        (pilot["video_id"].isin(["PM_043", "PM_105"]))
        & (pilot["cam17_orientation"] == "front")
        & (pilot["extra_person_in_cam18"] == 0)
    )
].copy()

print(f"Selected repetitions: {len(pilot)}")

all_valid = True

for video_id, filename in selected_videos.items():
    video_path = VIDEO_DIR / filename

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"\nERROR: Cannot open {filename}")
        all_valid = False
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    video_reps = pilot[pilot["video_id"] == video_id]

    if video_reps.empty:
        print(f"\nWARNING: No annotations found for {video_id}")
        continue

    max_last_frame = video_reps["last_frame"].max()
    min_first_frame = video_reps["first_frame"].min()

    valid = (
        (video_reps["first_frame"] >= 0).all()
        and (video_reps["last_frame"] < total_frames).all()
        and (video_reps["first_frame"] <= video_reps["last_frame"]).all()
    )

    print(f"\nVideo: {filename}")
    print(f"Total video frames: {total_frames}")
    print(f"Selected repetitions: {len(video_reps)}")
    print(f"First annotated frame: {min_first_frame}")
    print(f"Last annotated frame: {max_last_frame}")
    print(f"Frame ranges within video: {valid}")

    if not valid:
        all_valid = False

print("\n" + "=" * 50)

if all_valid and len(pilot) == 38:
    print("SUCCESS: All 38 pilot repetitions passed validation.")
else:
    print("Please investigate the validation results.")

# Save the selected annotations for subsequent processing.
output_path = Path("data/processed/pilot_repetitions.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

pilot.to_csv(output_path, index=False)

print(f"Pilot annotations saved to: {output_path}")
