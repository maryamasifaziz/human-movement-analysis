
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. Load experimental dataset
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/experimental_features.csv"
)

OUTPUT_DIR = Path(
    "outputs/plots/within_participant_features"
)

df = pd.read_csv(INPUT_PATH)

# --------------------------------------------------
# 2. Define features
# --------------------------------------------------

FEATURES = [
    "maximum_angle_degrees",
    "minimum_angle_degrees",
    "total_duration_seconds",
    "raising_duration_seconds",
    "lowering_duration_seconds",
    "average_raising_speed_deg_per_sec",
    "average_lowering_speed_deg_per_sec",
    "mean_absolute_angular_acceleration_deg_per_sec2"
]

FEATURE_LABELS = {
    "maximum_angle_degrees": "Maximum Angle (degrees)",
    "minimum_angle_degrees": "Minimum Angle (degrees)",
    "total_duration_seconds": "Total Duration (seconds)",
    "raising_duration_seconds": "Raising Duration (seconds)",
    "lowering_duration_seconds": "Lowering Duration (seconds)",
    "average_raising_speed_deg_per_sec": "Average Raising Speed (degrees/sec)",
    "average_lowering_speed_deg_per_sec": "Average Lowering Speed (degrees/sec)",
    "mean_absolute_angular_acceleration_deg_per_sec2":
        "Mean Absolute Angular Acceleration (degrees/sec²)"
}

# --------------------------------------------------
# 3. Validate dataset
# --------------------------------------------------

assert len(df) == 73
assert df["person_id"].nunique() == 8
assert df["correctness"].isin([0, 1]).all()

assert df[FEATURES].notna().all().all()

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

participants = sorted(df["person_id"].unique())

# --------------------------------------------------
# 4. Generate participant-level box plots
# --------------------------------------------------

print("\nGENERATING WITHIN-PARTICIPANT BOXPLOTS")
print("=" * 75)

for feature in FEATURES:

    plot_data = []
    positions = []

    position = 1

    for participant in participants:

        participant_data = df[
            df["person_id"] == participant
        ]

        correct_values = participant_data.loc[
            participant_data["correctness"] == 1,
            feature
        ].values

        incorrect_values = participant_data.loc[
            participant_data["correctness"] == 0,
            feature
        ].values

        plot_data.extend([
            correct_values,
            incorrect_values
        ])

        positions.extend([
            position,
            position + 1
        ])

        position += 3

    # --------------------------------------------------
    # Create figure
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(15, 7))

    boxplot = ax.boxplot(
        plot_data,
        positions=positions,
        widths=0.65,
        patch_artist=True,
        showmeans=True
    )

    # --------------------------------------------------
    # Distinguish correctness groups
    # --------------------------------------------------

    for i, box in enumerate(boxplot["boxes"]):

        if i % 2 == 0:
            box.set_facecolor("lightgreen")
        else:
            box.set_facecolor("lightcoral")

    # --------------------------------------------------
    # Participant labels
    # --------------------------------------------------

    participant_positions = [
        (positions[i] + positions[i + 1]) / 2
        for i in range(0, len(positions), 2)
    ]

    ax.set_xticks(participant_positions)

    ax.set_xticklabels([
        f"Participant {p}"
        for p in participants
    ])

    # --------------------------------------------------
    # Plot formatting
    # --------------------------------------------------

    ax.set_title(
        f"Correct vs Incorrect: {FEATURE_LABELS[feature]}"
    )

    ax.set_xlabel("Participant")
    ax.set_ylabel(FEATURE_LABELS[feature])

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    ax.legend(
        handles=[
            plt.Line2D(
                [0], [0],
                color="green",
                linewidth=8,
                label="Correct"
            ),
            plt.Line2D(
                [0], [0],
                color="red",
                linewidth=8,
                label="Incorrect"
            )
        ],
        loc="best"
    )

    plt.tight_layout()

    # --------------------------------------------------
    # Save figure
    # --------------------------------------------------

    output_path = OUTPUT_DIR / f"{feature}_comparison.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")

# --------------------------------------------------
# 5. Completion summary
# --------------------------------------------------

print("\nVISUALIZATION SUMMARY")
print("=" * 75)

print(f"Participants: {len(participants)}")
print(f"Features visualized: {len(FEATURES)}")
print(f"Plots generated: {len(FEATURES)}")

print(f"\nOutput directory: {OUTPUT_DIR}")

print("\nALL VISUALIZATION CHECKS COMPLETED.")
