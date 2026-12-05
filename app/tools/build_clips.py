"""
Build one small browser-playable clip per repetition for the Movement Explorer.

Why this exists
---------------
The source recordings are long 1080p files. The app needs a short clip whose
frame 0 is exactly the repetition's first annotated frame, so that
"clip time x 30" maps directly onto the stored landmark/angle rows.

The clips are derived, disposable files written to app_data/clips/.
The original videos and all research data are only read, never modified.

Run from the project root:

    python app/tools/build_clips.py
"""

import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPETITIONS_PATH = (
    PROJECT_ROOT / "data/processed/expanded_arm_abduction_repetitions.csv"
)
VIDEO_DIRECTORIES = [
    PROJECT_ROOT / "data/raw/selected_videos",
    PROJECT_ROOT / "data/raw/participant1_review",
]
CLIP_DIRECTORY = PROJECT_ROOT / "app_data/clips"

CLIP_WIDTH = 960  # half of the 1920-pixel source width


def find_video(video_id):
    """Locate the Camera 17 recording for a video id, or return None."""
    for directory in VIDEO_DIRECTORIES:
        candidate = directory / f"{video_id}-Camera17-30fps.mp4"
        if candidate.exists():
            return candidate
    return None


def clip_path(video_id, repetition_number):
    return CLIP_DIRECTORY / f"{video_id}_rep_{int(repetition_number):02d}.mp4"


def count_frames(path):
    capture = cv2.VideoCapture(str(path))
    count = 0
    while True:
        success, _ = capture.read()
        if not success:
            break
        count += 1
    capture.release()
    return count


def main():
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    repetitions = pd.read_csv(REPETITIONS_PATH)
    CLIP_DIRECTORY.mkdir(parents=True, exist_ok=True)

    built, skipped, problems = 0, 0, []

    for _, rep in repetitions.iterrows():
        video_id = rep["video_id"]
        number = int(rep["repetition_number"])
        first_frame = int(rep["first_frame"])
        expected = int(rep["last_frame"]) - first_frame + 1
        output = clip_path(video_id, number)

        if output.exists():
            skipped += 1
            continue

        source = find_video(video_id)
        if source is None:
            problems.append(f"{video_id} rep {number}: source video missing")
            continue

        fps = cv2.VideoCapture(str(source)).get(cv2.CAP_PROP_FPS)

        # -ss before -i with re-encoding gives a frame-accurate start.
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{first_frame / fps:.6f}",
            "-i", str(source),
            "-frames:v", str(expected),
            "-vf", f"scale={CLIP_WIDTH}:-2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
            "-pix_fmt", "yuv420p", "-an",
            "-movflags", "+faststart",
            str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True)

        if result.returncode != 0:
            problems.append(f"{video_id} rep {number}: {result.stderr.strip()}")
            continue

        actual = count_frames(output)
        if actual != expected:
            problems.append(
                f"{video_id} rep {number}: clip has {actual} frames, "
                f"expected {expected}"
            )
        built += 1
        print(f"{output.name}: {actual} frames")

    print(f"\nBuilt {built}, already present {skipped}, problems {len(problems)}")
    for problem in problems:
        print("  PROBLEM:", problem)

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
