"""Movement Explorer: real video, pose overlay and angle trajectory in sync."""

import plotly.graph_objects as go
import streamlit as st

from components.movement_player import movement_player
from utils import data, style

style.page_header(
    "Movement Explorer",
    "Explore the actual recorded repetitions: the original video, the pose "
    "MediaPipe detected in each frame, and the arm angle computed from it.",
    mode="real",
)

features = data.expanded_features()
frame_angles = data.frame_angles()

# ---------------------------------------------------------------- selection
a, b, c, d = st.columns([1, 1, 1.3, 1.5], vertical_alignment="bottom")

participants = sorted(features["person_id"].unique())
participant = a.selectbox(
    "Participant", participants, format_func=lambda p: f"P{p}"
)

participant_reps = features[features["person_id"] == participant]
videos = sorted(participant_reps["video_id"].unique())
video_id = b.selectbox("Video ID", videos)

video_reps = participant_reps[
    participant_reps["video_id"] == video_id
].sort_values("repetition_number")
labels = {
    int(row.repetition_number):
        f"Repetition {int(row.repetition_number)} · "
        f"{data.CLASS_LABELS[int(row.correctness)]}"
    for row in video_reps.itertuples()
}
repetition = c.selectbox(
    "Repetition", list(labels), format_func=lambda number: labels[number]
)

rep = video_reps[video_reps["repetition_number"] == repetition].iloc[0]
rep_angles = frame_angles[
    (frame_angles["video_id"] == video_id)
    & (frame_angles["repetition_number"] == repetition)
].sort_values("frame_number")

d.markdown(
    f'<div style="padding-bottom:8px">Actual label&nbsp; '
    f'{style.class_badge(rep["correctness"])} &nbsp;'
    f'{style.tag("dataset annotation")}</div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------- player
clip = data.clip_path(video_id, repetition)

if rep_angles.empty:
    st.error(
        f"No frame-angle rows found for {video_id} repetition {repetition} "
        "in `expanded_arm_abduction_frame_angles.csv`."
    )
elif clip.exists():
    with st.spinner("Loading landmarks…"):
        all_landmarks = data.landmarks()
    rep_landmarks = all_landmarks[
        (all_landmarks["video_id"] == video_id)
        & (all_landmarks["repetition_number"] == repetition)
    ]
    movement_player(
        clip, rep_angles, rep_landmarks,
        peak_frame=rep["peak_frame"], fps=rep["fps"],
        video_width=int(rep["video_width"]),
        video_height=int(rep["video_height"]),
    )
else:
    st.warning(
        f"Video clip not found: `app_data/clips/{clip.name}`. "
        f"It is generated from `{video_id}-Camera17-30fps.mp4`. "
        "Run `python app/tools/build_clips.py` from the project root to "
        "create it. The stored angle trajectory is shown below instead."
    )
    time_in_rep = (
        rep_angles["timestamp_seconds"]
        - rep_angles["timestamp_seconds"].iloc[0]
    )
    fig = go.Figure()
    fig.add_scatter(x=time_in_rep, y=rep_angles["arm_angle_degrees"],
                    name="Raw", line=dict(color=style.MUTED, width=1))
    fig.add_scatter(x=time_in_rep, y=rep_angles["smoothed_angle_degrees"],
                    name="Smoothed", line=dict(color=style.ANGLE, width=2))
    peak_time = (rep["peak_frame"] - rep["start_frame"]) / rep["fps"]
    fig.add_vline(x=peak_time, line_dash="dash", line_color=style.MUTED,
                  annotation_text="Peak")
    fig.update_xaxes(title="Time in repetition (s)")
    fig.update_yaxes(title="Arm angle (°)")
    style.show(fig, height=340)

# ----------------------------------------------------------------- features
MEANINGS = {
    "maximum_angle_degrees": "Highest smoothed arm angle in the repetition",
    "minimum_angle_degrees": "Lowest smoothed arm angle in the repetition",
    "total_duration_seconds": "Time from first to last annotated frame",
    "raising_duration_seconds": "Time from the start to the highest angle",
    "lowering_duration_seconds": "Time from the highest angle to the end",
    "average_raising_speed_deg_per_sec":
        "Angle gained while raising, divided by raising time",
    "average_lowering_speed_deg_per_sec":
        "Angle lost while lowering, divided by lowering time",
    "mean_absolute_angular_acceleration_deg_per_sec2":
        "Average size of frame-to-frame changes in angular speed",
}
UNITS = {"degrees": "°", "seconds": " s", "sec": " °/s", "sec2": " °/s²"}

left, right = st.columns([1.5, 1], gap="medium")

with left:
    with style.panel(
        "Extracted movement characteristics",
        f"Frames {int(rep['start_frame'])}–{int(rep['end_frame'])} of "
        f"{video_id} · {int(rep['frames_processed'])} frames at "
        f"{rep['fps']:.0f} FPS · values from the feature CSV.",
    ):
        rows = []
        for feature in data.FEATURES:
            starred = feature in data.REDUCED_FEATURES
            name = data.FEATURE_LABELS[feature].split(" (")[0]
            unit = UNITS[feature.rsplit("_", 1)[-1]]
            rows.append(
                f'<tr class="{"star" if starred else ""}">'
                f'<td>{"★ " if starred else ""}{name}</td>'
                f'<td class="m">{MEANINGS[feature]}</td>'
                f'<td class="v">{rep[feature]:.2f}{unit}</td></tr>'
            )
        st.markdown(
            '<table class="hma-table"><tr><th>Feature</th><th>Meaning</th>'
            '<th style="text-align:right">Value</th></tr>'
            + "".join(rows) + "</table>",
            unsafe_allow_html=True,
        )
        st.caption("★ used by the 2-feature baseline model.")

with right:
    with style.panel("What the baseline model said"):
        saved = data.predictions()
        prediction = saved[
            (saved["experiment"] == data.MAIN_EXPERIMENT)
            & (saved["video_id"] == video_id)
            & (saved["repetition_number"] == repetition)
        ]
        if len(prediction) == 1:
            predicted = int(prediction["predicted_correctness"].iloc[0])
            agrees = predicted == int(rep["correctness"])
            st.markdown(
                f'<table class="hma-table">'
                f'<tr><td>Actual label</td><td class="v">'
                f'{style.class_badge(rep["correctness"])}</td></tr>'
                f'<tr><td>Predicted label</td><td class="v">'
                f"{style.class_badge(predicted)}</td></tr>"
                f'<tr><td>Outcome</td><td class="v">'
                f'{"Correct prediction" if agrees else "Incorrect prediction"}'
                f"</td></tr></table>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Saved out-of-fold output of the 2-feature Logistic "
                f"Regression, trained without participant {participant}. "
                "The prediction never influences the label shown above."
            )
        else:
            st.caption("No saved prediction for this repetition.")

    with st.expander("How the angle is measured"):
        st.markdown(
            "- The **solid blue line** is the upper arm (right shoulder → "
            "right elbow); the **dashed blue line** is the reference "
            "(right shoulder → right hip). The angle between them is "
            "computed in the 2D image for every frame.\n"
            "- The trajectory is smoothed with a centred 5-frame mean. The "
            "**highest smoothed angle** separates raising from lowering.\n"
            "- This is a projected 2D angle from one camera, not a clinical "
            "3D shoulder joint angle."
        )
        st.page_link("views/03_visual_simulation.py",
                     label="Try it in the Visual Simulation",
                     icon=":material/accessibility_new:")
