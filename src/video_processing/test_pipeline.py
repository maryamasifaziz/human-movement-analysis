import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = OUTPUT_DIR / "test_video.mp4"

# Video properties
width = 640
height = 480
fps = 30
duration = 3
total_frames = fps * duration

# Create a synthetic video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    str(VIDEO_PATH),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create the test video.")

for frame_number in range(total_frames):
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Move a circle horizontally across the frame
    x_position = 50 + frame_number * 5
    cv2.circle(frame, (x_position, 240), 30, (0, 255, 0), -1)

    cv2.putText(
        frame,
        "Video Processing Test",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    writer.write(frame)

writer.release()

print("Test video created:", VIDEO_PATH)

# Read the generated video
capture = cv2.VideoCapture(str(VIDEO_PATH))

if not capture.isOpened():
    raise RuntimeError("Could not open the test video.")

frame_count = 0
first_frame = None

while True:
    success, frame = capture.read()

    if not success:
        break

    frame_count += 1

    if first_frame is None:
        first_frame = frame.copy()

capture.release()

print("Frames successfully read:", frame_count)

# Initialise MediaPipe Pose
mp_pose = mp.solutions.pose

with mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    min_detection_confidence=0.5
) as pose:

    rgb_frame = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    if results.pose_landmarks:
        print("Pose landmarks detected:", len(results.pose_landmarks.landmark))
    else:
        print("MediaPipe ran successfully. No human pose was expected in this synthetic video.")

print("Pipeline test completed.")
