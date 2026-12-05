import cv2
from pathlib import Path

VIDEO_DIR = Path("data/raw/participant1_review")
OUTPUT_DIR = Path("outputs/plots/participant1_video_inspection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEOS = [
    "PM_000-Camera17-30fps.mp4",
    "PM_001-Camera17-30fps.mp4",
]

for video_name in VIDEOS:

    video_path = VIDEO_DIR / video_name
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open: {video_name}")
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"\nVideo: {video_name}")
    print(f"Total frames: {total_frames}")
    print(f"FPS: {fps}")

    # Inspect frames at 25%, 50%, and 75% of the video.
    positions = [
        int(total_frames * 0.25),
        int(total_frames * 0.50),
        int(total_frames * 0.75),
    ]

    for i, frame_number in enumerate(positions, start=1):

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if not success:
            print(f"Could not read frame {frame_number}")
            continue

        output_path = (
            OUTPUT_DIR /
            f"{video_path.stem}_sample_{i}.jpg"
        )

        cv2.imwrite(str(output_path), frame)

        print(f"Saved: {output_path}")

    cap.release()

print("\nFrame inspection complete.")
