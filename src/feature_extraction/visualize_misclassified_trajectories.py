n
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/expanded_arm_abduction_frame_angles.csv"
)

OUTPUT_DIR = Path(
    "outputs/plots/error_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. Load frame-level angle data
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

print("Loaded frame-level data:", df.shape)


# --------------------------------------------------
# 3. Define repetitions to inspect
# --------------------------------------------------

PARTICIPANTS = {
    4: {
        "video_id": "PM_032",
        "misclassified": [1, 2, 3, 4, 5, 6],
        "correctly_classified": [7, 8, 9, 10],
    },

    5: {
        "video_id": "PM_039",
        "misclassified": [1, 7, 8, 9, 10, 11],
        "correctly_classified": [2, 3, 4, 5, 6],
    },
}


# --------------------------------------------------
# 4. Plot individual repetition trajectories
# --------------------------------------------------

for participant_id, settings in PARTICIPANTS.items():

    video_id = settings["video_id"]

    participant_df = df[
        (df["person_id"] == participant_id) &
        (df["video_id"] == video_id)
    ].copy()

    print("\nParticipant:", participant_id)
    print("Video:", video_id)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot misclassified repetitions
    for repetition in settings["misclassified"]:

        rep_df = participant_df[
            participant_df["repetition_number"] == repetition
        ].sort_values("timestamp_seconds")

        if rep_df.empty:
            print(
                f"Warning: Missing repetition {repetition}"
            )
            continue

        # Normalize time to start at zero for each repetition
        time = (
            rep_df["timestamp_seconds"] -
            rep_df["timestamp_seconds"].iloc[0]
        )

        ax.plot(
            time,
            rep_df["smoothed_angle_degrees"],
            color="red",
            alpha=0.65,
            linewidth=1.5,
            label=(
                "Misclassified"
                if repetition == settings["misclassified"][0]
                else None
            )
        )

    # Plot correctly classified repetitions
    for repetition in settings["correctly_classified"]:

        rep_df = participant_df[
            participant_df["repetition_number"] == repetition
        ].sort_values("timestamp_seconds")

        if rep_df.empty:
            print(
                f"Warning: Missing repetition {repetition}"
            )
            continue

        time = (
            rep_df["timestamp_seconds"] -
            rep_df["timestamp_seconds"].iloc[0]
        )

        ax.plot(
            time,
            rep_df["smoothed_angle_degrees"],
            color="green",
            alpha=0.65,
            linewidth=1.5,
            label=(
                "Correctly classified"
                if repetition == settings["correctly_classified"][0]
                else None
            )
        )

    ax.set_title(
        f"Participant {participant_id}: "
        "Misclassified vs Correctly Classified Repetitions"
    )

    ax.set_xlabel("Time within repetition (seconds)")
    ax.set_ylabel("Smoothed Arm Angle (degrees)")

    ax.legend()
    ax.grid(alpha=0.25)

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR /
        f"participant_{participant_id}_error_trajectories.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


print("\nTrajectory visualization completed.")
