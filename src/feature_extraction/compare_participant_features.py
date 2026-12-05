
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Load expanded feature dataset
# --------------------------------------------------

df = pd.read_csv(
    "data/processed/expanded_arm_abduction_features.csv"
)

# --------------------------------------------------
# 2. Configure features for comparison
# --------------------------------------------------

features = [
    ("maximum_angle_degrees", "Maximum arm angle (degrees)"),
    ("range_of_motion_degrees", "Range of motion (degrees)"),
    ("total_duration_seconds", "Total duration (seconds)"),
    ("average_raising_speed_deg_per_sec", "Average raising speed (degrees/second)"),
    ("average_lowering_speed_deg_per_sec", "Average lowering speed (degrees/second)")
]

participants = sorted(df["person_id"].unique())

colors = {
    0: "red",
    1: "green"
}

labels = {
    0: "Incorrect",
    1: "Correct"
}

# --------------------------------------------------
# 3. Create participant-level comparison plots
# --------------------------------------------------

fig, axes = plt.subplots(
    len(features),
    len(participants),
    figsize=(21, 17),
    sharex="col"
)

for row, (feature, feature_label) in enumerate(features):

    for col, participant in enumerate(participants):

        ax = axes[row, col]

        participant_data = df[
            df["person_id"] == participant
        ]

        for correctness in [0, 1]:

            values = participant_data.loc[
                participant_data["correctness"] == correctness,
                feature
            ].values

            # Plot individual repetitions with slight horizontal jitter.
            x_positions = [
                correctness + (i - (len(values) - 1) / 2) * 0.035
                for i in range(len(values))
            ]

            ax.scatter(
                x_positions,
                values,
                color=colors[correctness],
                alpha=0.8,
                s=45,
                label=labels[correctness]
            )

            # Show the group mean as a horizontal marker.
            if len(values) > 0:
                ax.scatter(
                    correctness,
                    values.mean(),
                    color="black",
                    marker="_",
                    s=180,
                    linewidths=2,
                    zorder=3
                )

        if row == 0:
            ax.set_title(f"Participant {participant}")

        if col == 0:
            ax.set_ylabel(feature_label)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Incorrect", "Correct"])
        ax.grid(axis="y", alpha=0.3)

# --------------------------------------------------
# 4. Add shared title and legend
# --------------------------------------------------

handles, legend_labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    legend_labels,
    loc="upper center",
    ncol=2,
    title="Repetition correctness",
    bbox_to_anchor=(0.5, 0.995)
)

fig.suptitle(
    "Movement Feature Comparison Across Participants",
    fontsize=16,
    y=1.02
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

# --------------------------------------------------
# 5. Save visualization
# --------------------------------------------------

output_path = Path(
    "outputs/plots/participant_feature_comparison.png"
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
