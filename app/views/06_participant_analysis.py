"""Participant Analysis: how much people differ, and what the model did."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils import data, style

style.page_header(
    "Participant Analysis",
    "The central finding of this project: people move differently, and "
    "those differences are larger than the differences between correct and "
    "incorrect repetitions.",
)

features = data.features()
features["class"] = features["correctness"].map(data.CLASS_LABELS)
frame_angles = data.frame_angles()
participants = sorted(features["person_id"].unique())

chosen = st.multiselect(
    "Participants to compare", participants, default=participants,
    format_func=lambda p: f"Participant {p}",
)
if not chosen:
    st.info("Select at least one participant.")
    st.stop()

selection = features[features["person_id"].isin(chosen)]

# ------------------------------------------------------------------- counts
st.subheader("Repetitions and annotations")
counts = (
    selection.groupby(["person_id", "class"]).size().unstack(fill_value=0)
    .reindex(columns=["Correct", "Incorrect"], fill_value=0)
)
counts["Total"] = counts.sum(axis=1)
counts.index = [f"Participant {p}" for p in counts.index]
st.dataframe(counts, width="stretch")

# -------------------------------------------------------- the feature space
st.subheader("Where each person sits in the model's two features")
fig = make_subplots(
    rows=1, cols=len(chosen), shared_yaxes=True, shared_xaxes=True,
    subplot_titles=[f"P{p}" for p in chosen], horizontal_spacing=0.015,
)
x_feature, y_feature = data.REDUCED_FEATURES
for position, participant in enumerate(chosen, start=1):
    others = features[features["person_id"] != participant]
    fig.add_scatter(
        x=others[x_feature], y=others[y_feature], mode="markers",
        marker=dict(color="#2a3654", size=5), hoverinfo="skip",
        showlegend=False, row=1, col=position,
    )
    for name in ("Correct", "Incorrect"):
        subset = features[
            (features["person_id"] == participant)
            & (features["class"] == name)
        ]
        fig.add_scatter(
            x=subset[x_feature], y=subset[y_feature], mode="markers",
            name=name, legendgroup=name, showlegend=position == 1,
            marker=dict(color=style.CLASS_COLORS[name], size=9,
                        line=dict(color=style.SURFACE, width=2)),
            customdata=subset[["video_id", "repetition_number"]],
            hovertemplate="%{customdata[0]} rep %{customdata[1]}<br>"
                          "raising %{x:.2f} s · min angle %{y:.1f}°"
                          "<extra>" + name + "</extra>",
            row=1, col=position,
        )
fig.update_yaxes(title_text=data.FEATURE_LABELS[y_feature], row=1, col=1)
fig.update_xaxes(title_text="Raising (s)")
style.show(fig, height=360, subplots=True)
st.caption(
    "One panel per participant; grey dots are everyone else. Each person "
    "occupies their own region, and within a person the two colours often "
    "overlap. A model trained on other people mostly learns which region "
    "someone is in."
)

# ------------------------------------------------------------- trajectories
st.subheader("Arm-angle trajectories")
normalise = st.toggle(
    "Stretch every repetition to the same length", value=True,
    help="On: compare shapes regardless of speed. Off: real time in seconds.",
)
columns = min(4, len(chosen))
rows = int(np.ceil(len(chosen) / columns))
fig = make_subplots(
    rows=rows, cols=columns, shared_yaxes=True,
    subplot_titles=[f"P{p}" for p in chosen],
    horizontal_spacing=0.03, vertical_spacing=0.16,
)
legend_shown = set()
for position, participant in enumerate(chosen):
    r, c = position // columns + 1, position % columns + 1
    person = frame_angles[frame_angles["person_id"] == participant]
    for (video_id, number), rep in person.groupby(
            ["video_id", "repetition_number"]):
        rep = rep.sort_values("frame_number")
        name = data.CLASS_LABELS[int(rep["correctness"].iloc[0])]
        elapsed = (rep["timestamp_seconds"]
                   - rep["timestamp_seconds"].iloc[0]).to_numpy()
        x = elapsed / elapsed[-1] * 100 if normalise else elapsed
        fig.add_scatter(
            x=x, y=rep["smoothed_angle_degrees"], mode="lines",
            line=dict(color=style.CLASS_COLORS[name], width=1.5),
            opacity=0.8, name=name, legendgroup=name,
            showlegend=name not in legend_shown,
            hovertemplate=f"{video_id} rep {number}<br>%{{y:.0f}}°"
                          f"<extra>{name}</extra>",
            row=r, col=c,
        )
        legend_shown.add(name)
fig.update_xaxes(title_text="% of repetition" if normalise else "Time (s)",
                 row=rows)
fig.update_yaxes(title_text="Angle (°)", col=1)
style.show(fig, height=260 * rows + 90, subplots=True)
st.caption(
    "What separates correct from incorrect differs from person to person: "
    "compare how high the incorrect repetitions peak relative to the "
    "correct ones in each panel."
)

# -------------------------------------------------------------- predictions
st.subheader("What the baseline model predicted for each person")
behaviour = data.load("participant_prediction_behaviour.csv")
behaviour = behaviour[behaviour["participant_id"].isin(chosen)].copy()
behaviour["accuracy"] *= 100
st.dataframe(
    behaviour[["participant_id", "actual_correct", "actual_incorrect",
               "predicted_correct", "predicted_incorrect", "accuracy",
               "prediction_pattern"]],
    hide_index=True, width="stretch",
    column_config={
        "participant_id": "Participant",
        "actual_correct": "Actually correct",
        "actual_incorrect": "Actually incorrect",
        "predicted_correct": "Predicted correct",
        "predicted_incorrect": "Predicted incorrect",
        "accuracy": st.column_config.NumberColumn(
            "Accuracy", format="%.1f%%"),
        "prediction_pattern": "Pattern",
    },
)
st.caption(
    "2-feature Logistic Regression, each participant held out in turn."
)

saved = data.predictions()
errors = saved[
    (saved["experiment"] == data.MAIN_EXPERIMENT)
    & saved["participant_id"].isin(chosen)
    & (saved["actual_correctness"] != saved["predicted_correctness"])
].merge(features[data.REP_KEY + data.REDUCED_FEATURES], on=data.REP_KEY)

with st.expander(f"Misclassified repetitions ({len(errors)})"):
    errors["Actual"] = errors["actual_correctness"].map(data.CLASS_LABELS)
    errors["Predicted"] = errors["predicted_correctness"].map(
        data.CLASS_LABELS)
    st.dataframe(
        errors[["participant_id", "video_id", "repetition_number", "Actual",
                "Predicted"] + data.REDUCED_FEATURES]
        .rename(columns={"participant_id": "Participant",
                         "video_id": "Video",
                         "repetition_number": "Repetition",
                         **data.FEATURE_LABELS})
        .round(2),
        hide_index=True, width="stretch",
    )
    st.caption("Open any of these in the Movement Explorer to watch it.")

# -------------------------------------------------------------- calibration
st.subheader("Did calibrating to each person help?")
st.markdown(
    "Each held-out participant's features were re-expressed relative to "
    "their own first three repetitions (without using labels). Both "
    "versions are scored on the same remaining repetitions."
)
calibration = data.load("calibration_comparison.csv")
calibration = calibration[calibration["participant_id"].isin(chosen)]

fig = go.Figure()
x = [f"P{p}" for p in calibration["participant_id"]]
for column, name, colour in (
    ("baseline_balanced_accuracy", "Matched baseline", style.SERIES_A),
    ("calibrated_balanced_accuracy", "Calibrated", style.SERIES_B),
):
    fig.add_bar(
        x=x, y=calibration[column] * 100, name=name,
        marker=dict(color=colour, line=dict(color=style.SURFACE, width=2)),
        hovertemplate="%{x}: %{y:.1f}%<extra>" + name + "</extra>",
    )
fig.add_hline(y=50, line_dash="dash", line_color=style.MUTED,
              annotation_text="Chance")
fig.update_layout(barmode="group")
fig.update_yaxes(title="Balanced accuracy (%)", range=[0, 105])
style.show(fig, height=340)

matched = data.load("matched_baseline_predictions.csv")
calibrated = data.load("calibrated_unseen_predictions.csv")
matched_score = data.score(matched["actual_correctness"],
                           matched["predicted_correctness"])
calibrated_score = data.score(calibrated["actual_correctness"],
                              calibrated["predicted_correctness"])
all_calibration = data.load("calibration_comparison.csv")
improved = int((all_calibration["balanced_accuracy_change"] > 0).sum())
worsened = int((all_calibration["balanced_accuracy_change"] < 0).sum())

a, b, c = st.columns(3)
a.metric("Matched baseline, balanced accuracy",
         style.percent(matched_score["balanced_accuracy"]))
b.metric("Calibrated, balanced accuracy",
         style.percent(calibrated_score["balanced_accuracy"]))
c.metric("Participants improved / worsened", f"{improved} / {worsened}")
st.caption(
    f"Pooled over all {len(matched)} evaluated repetitions from all "
    "participants. Each participant contributes only "
    f"{int(all_calibration['test_repetitions'].min())}–"
    f"{int(all_calibration['test_repetitions'].max())} repetitions, so "
    "per-participant bars can swing on a single prediction. In these "
    "recordings the first repetitions are almost always correct ones, so "
    "the calibration sample is not a neutral sample of the person's "
    "movement."
)
