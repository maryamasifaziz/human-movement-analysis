
import pandas as pd
import numpy as np

from pathlib import Path

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/PM_023_rep_01_upper_arm_angles.csv"
)

OUTPUT_PATH = Path(
    "data/processed/PM_023_rep_01_features.csv"
)

FPS = 30

# --------------------------------------------------
# 2. Load angle measurements
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

angles = df["upper_arm_torso_angle"].to_numpy()
frames = df["frame_number"].to_numpy()

if len(angles) == 0 or np.isnan(angles).any():
    raise ValueError("Angle data is empty or contains missing values.")

# --------------------------------------------------
# 3. Identify important positions
# --------------------------------------------------

start_angle = angles[0]
end_angle = angles[-1]

peak_index = np.argmax(angles)

peak_angle = angles[peak_index]
minimum_angle = np.min(angles)

start_frame = frames[0]
peak_frame = frames[peak_index]
end_frame = frames[-1]

# --------------------------------------------------
# 4. Calculate durations
# --------------------------------------------------

raising_duration = (peak_frame - start_frame) / FPS

lowering_duration = (end_frame - peak_frame) / FPS

total_duration = (end_frame - start_frame + 1) / FPS

# --------------------------------------------------
# 5. Calculate movement speeds
# --------------------------------------------------

raising_speed = (
    (peak_angle - start_angle) / raising_duration
    if raising_duration > 0 else np.nan
)

lowering_speed = (
    (peak_angle - end_angle) / lowering_duration
    if lowering_duration > 0 else np.nan
)

# --------------------------------------------------
# 6. Calculate range of motion
# --------------------------------------------------

range_of_motion = peak_angle - minimum_angle

# --------------------------------------------------
# 7. Store extracted features
# --------------------------------------------------

features = {
    "video_id": "PM_023",
    "repetition_number": 1,
    "exercise": "Arm abduction",
    "correctness": 1,
    "total_frames": len(df),
    "start_frame": int(start_frame),
    "peak_frame": int(peak_frame),
    "end_frame": int(end_frame),
    "starting_angle": start_angle,
    "maximum_angle": peak_angle,
    "ending_angle": end_angle,
    "minimum_angle": minimum_angle,
    "range_of_motion": range_of_motion,
    "raising_duration_seconds": raising_duration,
    "lowering_duration_seconds": lowering_duration,
    "total_duration_seconds": total_duration,
    "average_raising_speed_deg_per_sec": raising_speed,
    "average_lowering_speed_deg_per_sec": lowering_speed
}

feature_df = pd.DataFrame([features])

# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

feature_df.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("----- EXTRACTED MOVEMENT FEATURES -----")

for column, value in features.items():
    print(f"{column}: {value}")

print(f"\nFeatures saved to: {OUTPUT_PATH}")
