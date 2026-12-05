
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load frame-level angle measurements.
df = pd.read_csv(
    "data/processed/arm_abduction_frame_angles.csv"
)

# Colour mapping for correctness labels.
colors = {
    0: "red",
    1: "green"
}

labels = {
    0: "Incorrect",
    1: "Correct"
}

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6),
    sharey=True
)

participants = [3, 5]

for ax, participant in zip(axes, participants):

    participant_data = df[
        df["person_id"] == participant
    ]

    for (video_id, repetition_number), rep in (
        participant_data.groupby(
            ["video_id", "repetition_number"]
        )
    ):

        rep = rep.sort_values("frame_number")

        # Convert timestamps into time relative to repetition start.
        relative_time = (
            rep["frame_number"] - rep["frame_number"].iloc[0]
        ) / 30.0

        correctness = int(rep["correctness"].iloc[0])

        ax.plot(
            relative_time,
            rep["smoothed_angle_degrees"],
            color=colors[correctness],
            alpha=0.65,
            linewidth=1.5,
            label=labels[correctness]
        )

    ax.set_title(f"Participant {participant}")
    ax.set_xlabel("Time from repetition start (seconds)")
    ax.grid(True, alpha=0.3)

    # Display each legend category only once.
    handles, legend_labels = ax.get_legend_handles_labels()

    unique = {}
    for handle, label in zip(handles, legend_labels):
        if label not in unique:
            unique[label] = handle

    ax.legend(
        unique.values(),
        unique.keys(),
        title="Repetition correctness"
    )

axes[0].set_ylabel("Upper-arm angle (degrees)")

fig.suptitle(
    "Arm Abduction Movement Trajectories",
    fontsize=14
)

plt.tight_layout()

output_path = Path(
    "outputs/plots/arm_abduction_trajectories.png"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Plot saved to: {output_path}")
