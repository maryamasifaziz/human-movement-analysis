
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

FRAME_PATH = Path(
    "data/processed/expanded_arm_abduction_frame_angles.csv"
)

PREDICTION_PATH = Path(
    "data/processed/model_comparison_predictions.csv"
)

OUTPUT_DIR = Path(
    "outputs/plots/error_analysis/labelled"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_MODEL = "Logistic_Regression_Reduced_2_features"


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

frames = pd.read_csv(FRAME_PATH)
predictions = pd.read_csv(PREDICTION_PATH)

model_predictions = predictions[
    predictions["experiment"] == TARGET_MODEL
].copy()


# --------------------------------------------------
# 3. Select participants
# --------------------------------------------------

participants = {
    4: "PM_032",
    5: "PM_039",
}


# --------------------------------------------------
# 4. Create labelled trajectory plots
# --------------------------------------------------

for participant_id, video_id in participants.items():

    participant_predictions = model_predictions[
        model_predictions["participant_id"] == participant_id
    ].copy()

    participant_frames = frames[
        (frames["person_id"] == participant_id) &
        (frames["video_id"] == video_id)
    ].copy()

    repetitions = sorted(
        participant_predictions["repetition_number"].unique()
    )

    fig, axes = plt.subplots(
        nrows=5,
        ncols=2,
        figsize=(15, 18)
    )

    axes = axes.flatten()

    for ax, repetition in zip(axes, repetitions):

        prediction = participant_predictions[
            participant_predictions["repetition_number"] ==
            repetition
        ].iloc[0]

        rep_frames = participant_frames[
            participant_frames["repetition_number"] ==
            repetition
        ].sort_values("timestamp_seconds")

        if rep_frames.empty:
            ax.set_title(f"Repetition {repetition}: No frame data")
            ax.axis("off")
            continue

        time = (
            rep_frames["timestamp_seconds"] -
            rep_frames["timestamp_seconds"].iloc[0]
        )

        actual = int(prediction["actual_correctness"])
        predicted = int(prediction["predicted_correctness"])

        is_correct = actual == predicted

        outcome = (
            "Correct prediction"
            if is_correct
            else "Misclassified"
        )

        ax.plot(
            time,
            rep_frames["smoothed_angle_degrees"],
            linewidth=1.8
        )

        ax.set_title(
            f"Rep {repetition} | "
            f"Actual: {actual} | "
            f"Predicted: {predicted}\n"
            f"{outcome}"
        )

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Arm angle (degrees)")
        ax.grid(alpha=0.25)

    # Hide unused panels
    for ax in axes[len(repetitions):]:
        ax.axis("off")

    fig.suptitle(
        f"Participant {participant_id} ({video_id}) "
        f"- Individual Repetition Trajectories",
        fontsize=15
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR /
        f"participant_{participant_id}_labelled_trajectories.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


print("\nLabelled trajectory plots generated.")

