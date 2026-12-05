
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Load expanded frame-level angle measurements
# --------------------------------------------------

df = pd.read_csv(
    "data/processed/expanded_arm_abduction_frame_angles.csv"
)

# --------------------------------------------------
# 2. Configure participants and correctness labels
# --------------------------------------------------

participants = [2, 3, 4, 5, 7, 8, 9]

colors = {
    0: "red",
    1: "green"
}

labels = {
    0: "Incorrect",
    1: "Correct"
}

# --------------------------------------------------
# 3. Create one subplot for each participant
# --------------------------------------------------

fig, axes = plt.subplots(
    4, 2,
    figsize=(16, 18),
    sharey=True
)

axes = axes.flatten()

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

        # Time relative to the beginning of this repetition.
        relative_time = (
            rep["frame_number"] - rep["frame_number"].iloc[0]
        ) / 30.0

        correctness = int(rep["correctness"].iloc[0])

        ax.plot(
            relative_time,
            rep["smoothed_angle_degrees"],
            color=colors[correctness],
            alpha=0.65,
            linewidth=1.3,
            label=labels[correctness]
        )

    ax.set_title(f"Participant {participant}")
    ax.set_xlabel("Time from repetition start (seconds)")
    ax.grid(True, alpha=0.3)

    # Show each correctness category only once.
    handles, legend_labels = ax.get_legend_handles_labels()

    unique = {}
    for handle, label in zip(handles, legend_labels):
        if label not in unique:
            unique[label] = handle

    ax.legend(
        unique.values(),
        unique.keys(),
        title="Correctness",
        fontsize=8
    )

# The eighth subplot is unused because there are seven participants.
fig.delaxes(axes[7])

axes[0].set_ylabel("Upper-arm angle (degrees)")
axes[2].set_ylabel("Upper-arm angle (degrees)")
axes[4].set_ylabel("Upper-arm angle (degrees)")
axes[6].set_ylabel("Upper-arm angle (degrees)")

fig.suptitle(
    "Arm Abduction Movement Trajectories Across Seven Participants",
    fontsize=15
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

# --------------------------------------------------
# 4. Save visualization
# --------------------------------------------------

output_path = Path(
    "outputs/plots/expanded_arm_abduction_trajectories.png"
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
