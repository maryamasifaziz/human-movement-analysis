import cv2
from pathlib import Path

video_path = Path(
    "data/raw/selected_videos/PM_023-Camera17-30fps.mp4"
)

output_dir = Path("outputs/plots/rep1_samples")
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_path))

frame_numbers = [35, 50, 65, 80, 95, 110, 125, 140, 155, 175]

for frame_number in frame_numbers:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if success:
        output_path = output_dir / f"frame_{frame_number}.jpg"
        cv2.imwrite(str(output_path), frame)
        print(f"Saved frame {frame_number}")
    else:
        print(f"Could not read frame {frame_number}")

cap.release()

print(f"\nImages saved in: {output_dir}")
