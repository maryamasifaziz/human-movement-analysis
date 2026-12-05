
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

input_path = Path(
    "data/processed/PM_023_rep_01_landmarks.csv"
)

output_path = Path(
    "data/processed/PM_023_rep_01_upper_arm_angles.csv"
)

plot_path = Path(
    "outputs/plots/PM_023_rep_01_upper_arm_angles.png"
)

# --------------------------------------------------
# 2. Load landmarks
# --------------------------------------------------

df = pd.read_csv(input_path)

required = [
    "RIGHT_SHOULDER",
    "RIGHT_ELBOW",
    "RIGHT_HIP"
]

selected = df[
    df["landmark_name"].isin(required)
].copy()

# Convert normalized coordinates into pixel coordinates.
selected["x_pixel"] = selected["x"] * VIDEO_WIDTH
selected["y_pixel"] = selected["y"] * VIDEO_HEIGHT

# --------------------------------------------------
# 3. Check landmark visibility
# --------------------------------------------------

print("----- LANDMARK VISIBILITY -----")

print(
    selected.groupby("landmark_name")["visibility"]
    .agg(["mean", "min", "std"])
)

# --------------------------------------------------
# 4. Arrange landmarks by frame
# --------------------------------------------------

coordinates = selected.pivot(
    index="frame_number",
    columns="landmark_name",
    values=["x_pixel", "y_pixel", "visibility"]
)

# --------------------------------------------------
# 5. Calculate upper-arm angle
# --------------------------------------------------

def calculate_angle(vector_a, vector_b):

    denominator = (
        np.linalg.norm(vector_a)
        * np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return np.nan

    cosine = np.dot(vector_a, vector_b) / denominator

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


results = []

for frame_number, row in coordinates.iterrows():

    shoulder = np.array([
        row[("x_pixel", "RIGHT_SHOULDER")],
        row[("y_pixel", "RIGHT_SHOULDER")]
    ])

    elbow = np.array([
        row[("x_pixel", "RIGHT_ELBOW")],
        row[("y_pixel", "RIGHT_ELBOW")]
    ])

    hip = np.array([
        row[("x_pixel", "RIGHT_HIP")],
        row[("y_pixel", "RIGHT_HIP")]
    ])

    # Upper arm: shoulder to elbow.
    upper_arm_vector = elbow - shoulder

    # Torso reference: shoulder to hip.
    torso_vector = hip - shoulder

    angle = calculate_angle(
        upper_arm_vector,
        torso_vector
    )

    results.append({
        "frame_number": frame_number,
        "upper_arm_torso_angle": angle
    })

angle_df = pd.DataFrame(results)

# --------------------------------------------------
# 6. Save angle measurements
# --------------------------------------------------

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

angle_df.to_csv(output_path, index=False)

# --------------------------------------------------
# 7. Plot movement
# --------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    angle_df["frame_number"],
    angle_df["upper_arm_torso_angle"]
)

plt.xlabel("Video Frame Number")
plt.ylabel("Upper Arm–Torso Angle (degrees)")

plt.title(
    "Right Upper Arm Movement During Arm Abduction"
)

plt.grid(True)
plt.tight_layout()

plt.savefig(plot_path, dpi=150)
plt.close()

# --------------------------------------------------
# 8. Print summary
# --------------------------------------------------

print("\n----- UPPER ARM ANGLE SUMMARY -----")

print(angle_df["upper_arm_torso_angle"].describe())

print(f"\nAngle data saved to: {output_path}")
print(f"Plot saved to: {plot_path}")
