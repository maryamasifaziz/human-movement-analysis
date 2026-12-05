from pathlib import Path
import cv2

VIDEO_DIR = Path("data/raw/selected_videos")

video_files = sorted(VIDEO_DIR.glob("*.mp4"))

if not video_files:
    print("No video files found.")
    exit()

print(f"Found {len(video_files)} video files.\n")

for video_path in video_files:
    print("=" * 60)
    print(f"Video: {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("ERROR: Could not open this video.")
        continue

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frame_count / fps if fps > 0 else 0

    print(f"Frames: {frame_count}")
    print(f"FPS: {fps:.2f}")
    print(f"Resolution: {width} x {height}")
    print(f"Duration: {duration:.2f} seconds")

    success, frame = cap.read()
    print(f"First frame readable: {success}")

    if success:
        print(f"Frame shape: {frame.shape}")

    cap.release()

print("\nInspection complete.")
