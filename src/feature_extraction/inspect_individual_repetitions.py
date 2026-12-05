
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import math

# Load frame-level angle measurements.
df = pd.read_csv(
    "data/processed/arm_abduction_frame_angles.csv"
)

# Identify all repetitions.
repetitions = list(
    df.groupby(["person_id", "video_id", "repetition_number"])
)

number_of_repetitions = len(repetitions)

columns = 3
rows = math.ceil(number_of_repetitions / columns)

fig, axes = plt.subplots(
    rows,
    columns,
    figsize=(16, rows * 3.5),
    sharey=True
)

axes = axes.flatten()

for ax, ((person_id, video_id, repetition_number), rep) in zip(
    axes, repetitions
):

    rep = rep.sort_values("frame_number")

    # Time relative to the beginning of this repetition.
    relative_time = (
        rep["frame_number"] - rep["frame_number"].iloc[0]
    ) / 30.0

    correctness = int(rep["correctness"].iloc[0])

    colour = "green" if correctness == 1 else "red"
    label = "Correct" if correctness == 1 else "Incorrect"

    ax.plot(
        relative_time,
        rep["smoothed_angle_degrees"],
        color=colour,
        linewidth=1.8
    )

    ax.set_title(
        f"Participant {person_id} | Rep {repetition_number}\n"
        f"{label}",
        fontsize=10
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Angle (degrees)")
    ax.grid(True, alpha=0.3)

# Hide unused panels.
for ax in axes[number_of_repetitions:]:
    ax.set_visible(False)

fig.suptitle(
    "Individual Arm Abduction Repetition Trajectories",
    fontsize=15
)

plt.tight_layout()

output_path = Path(
    "outputs/plots/individual_arm_abduction_repetitions.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Repetitions visualised: {number_of_repetitions}")
print(f"Plot saved to: {output_path}")
