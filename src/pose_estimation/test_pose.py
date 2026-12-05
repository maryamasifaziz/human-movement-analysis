
import cv2
import mediapipe as mp
from pathlib import Path

# Input video
video_path = Path(
    "data/raw/selected_videos/PM_023-Camera17-30fps.mp4"
)

# Output image
output_path = Path("outputs/plots/pose_test_frame.jpg")
output_path.parent.mkdir(parents=True, exist_ok=True)

# Select a frame from the annotated repetition.
frame_number = 100

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
success, frame = cap.read()
cap.release()

if not success:
    raise RuntimeError(f"Could not read frame {frame_number}.")

# Convert BGR (OpenCV) to RGB (MediaPipe).
rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Detect body landmarks.
with mp_pose.Pose(
    static_image_mode=True,
    model_complexity=2,
    min_detection_confidence=0.5
) as pose:

    results = pose.process(rgb_frame)

    if results.pose_landmarks:
        print("Human pose detected successfully!")

        # Draw detected landmarks and body connections.
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        # Display selected landmark coordinates.
        landmark_names = [
            "LEFT_SHOULDER",
            "RIGHT_SHOULDER",
            "LEFT_ELBOW",
            "RIGHT_ELBOW",
            "LEFT_WRIST",
            "RIGHT_WRIST",
            "LEFT_HIP",
            "RIGHT_HIP"
        ]

        for name in landmark_names:
            landmark = mp_pose.PoseLandmark[name].value
            point = results.pose_landmarks.landmark[landmark]

            print(
                f"{name}: "
                f"x={point.x:.3f}, "
                f"y={point.y:.3f}, "
                f"visibility={point.visibility:.3f}"
            )

    else:
        print("No human pose detected in this frame.")

# Save the annotated frame.
cv2.imwrite(str(output_path), frame)

print(f"\nAnnotated frame saved to: {output_path}")
