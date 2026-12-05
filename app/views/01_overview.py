"""
Overview: what the research asks, what data it uses, how it works, what it
found and where to explore it.

Every number on this page is read from data/processed through utils.data.
The layout pieces live in components/overview.py.
"""

import plotly.graph_objects as go
import streamlit as st

from components import overview as ov
from utils import data, style

st.markdown(style.CSS, unsafe_allow_html=True)
st.markdown(ov.CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ data
features = data.features()
expanded = data.expanded_features()
angles = data.frame_angles()
summary = data.experiment_summary()
majority = data.majority_class_accuracy()
main = summary[summary["experiment"] == data.MAIN_EXPERIMENT].iloc[0]
behaviour = data.load("participant_prediction_behaviour.csv")
calibration = data.load("calibration_comparison.csv")
distributions = data.load("participant_feature_distributions.csv")

n_reps = len(features)
n_participants = features["person_id"].nunique()
n_configurations = len(summary)
one_class = int((behaviour["prediction_pattern"] != "Both classes").sum())
improved = int((calibration["balanced_accuracy_change"] > 0).sum())
worsened = int((calibration["balanced_accuracy_change"] < 0).sum())

# The real repetition used as the worked example (chosen in
# app/tools/build_overview_assets.py; its numbers are read here).
movement = ov.asset_json("movement.json")
example = None
if movement:
    key = ((expanded["video_id"] == movement["video_id"])
           & (expanded["repetition_number"] == movement["repetition_number"]))
    example = expanded[key].iloc[0]
    example_features = features[
        (features["video_id"] == movement["video_id"])
        & (features["repetition_number"] == movement["repetition_number"])
    ].iloc[0]
    example_angles = angles[
        (angles["video_id"] == movement["video_id"])
        & (angles["repetition_number"] == movement["repetition_number"])
    ].sort_values("frame_number").reset_index(drop=True)
    example_angles["time"] = (example_angles["timestamp_seconds"]
                              - example_angles["timestamp_seconds"].iloc[0])
    peak_row = int((example_angles["frame_number"]
                    == int(example["peak_frame"])).idxmax())

# ------------------------------------------------------------------ hero
with st.container(key="ov_hero"):
    left, right = st.columns([1.12, 1], gap="large",
                              vertical_alignment="bottom")
    with left:
        ov.html(ov.hero_text([
            (n_participants, "participants"),
            (n_reps, "repetitions"),
            (n_configurations, "model configurations"),
            ("LOPO", "unseen-participant testing"),
        ]))
        first, second = st.columns(2)
        with first.container(key="ov_cta_primary"):
            st.page_link("views/02_movement_explorer.py",
                         label="Explore real movements",
                         icon=":material/play_circle:", width="stretch")
        with second.container(key="ov_cta_secondary"):
            st.page_link("views/03_visual_simulation.py",
                         label="Open 3D simulation",
                         icon=":material/accessibility_new:", width="stretch")
        ov.html('<div style="height:30px"></div>')
    with right:
        ov.html(ov.hero_figure())

# ----------------------------------------------------- research question
ov.section(1, "Research question", "What this research asks")
ov.html(ov.research_question(
    distributions["raising_duration_seconds_mean"].min(),
    distributions["raising_duration_seconds_mean"].max(),
    n_participants,
))

# ---------------------------------------------------------------- dataset
ov.section(
    2, "Dataset at a glance", "A small, carefully described dataset",
    "Recordings come from the public REHAB24-6 dataset: camera 17, front "
    "view, 30 frames per second. Counts below are read from the "
    "experimental dataset used by every model on this site.",
)
ov.html(ov.dataset(features, len(angles), len(data.FEATURES)))

# ------------------------------------------------------------ methodology
ov.section(
    3, "Research methodology", "From video to an honest test",
    "Six stages, each feeding the next. The pictures in stages 1 to 4 come "
    "from one real recorded repetition.",
)
if movement:
    ov.html(ov.pipeline(
        movement["frames"][2],
        example_angles["smoothed_angle_degrees"].tolist(),
        peak_row,
        {
            "repetitions": n_reps,
            "frame_records": len(angles),
            "features": len(data.FEATURES),
            "configurations": n_configurations,
            "participants": n_participants,
            "participant_ids": sorted(features["person_id"].unique()),
        },
    ))
else:
    st.info("The methodology illustrations have not been built. Run "
            "`python app/tools/build_overview_assets.py`.")

# ------------------------------------------------------ movement analysis
ov.section(
    4, "Movement analysis", "How one repetition becomes eight numbers",
    "A worked example using a recorded repetition, not a simulation.",
)
if movement:
    label = "correct" if int(example["correctness"]) == 1 else "incorrect"
    ov.html(
        '<div class="ov-chips" style="margin-bottom:14px">'
        '<span class="ov-chip"><i style="background:#12a594"></i>Recorded '
        f"participant movement · P{int(example['person_id'])}, repetition "
        f"{int(example['repetition_number'])} · labelled {label} in the "
        "dataset</span></div>"
    )
    frame_rows = []
    for frame in movement["frames"]:
        row = example_angles[
            example_angles["frame_number"] == frame["frame_number"]].iloc[0]
        frame_rows.append({"angle": row["arm_angle_degrees"],
                           "time": row["time"]})
    ov.html(ov.filmstrip(movement["frames"], frame_rows))

    chart, values = st.columns([1.5, 1], gap="medium")
    with chart:
        with style.panel("Arm angle over the repetition",
                         "Hover for the angle at any moment. Numbers 1 to 4 "
                         "are the frames shown above."):
            peak_time = example_angles["time"].iloc[peak_row]
            end_time = example_angles["time"].iloc[-1]
            fig = go.Figure()
            fig.add_vrect(x0=0, x1=peak_time, line_width=0,
                          fillcolor="rgba(45,212,191,0.07)")
            fig.add_vrect(x0=peak_time, x1=end_time, line_width=0,
                          fillcolor="rgba(143,160,189,0.07)")
            fig.add_scatter(
                x=example_angles["time"],
                y=example_angles["arm_angle_degrees"], name="Measured",
                mode="lines", line=dict(color=style.SERIES_A, width=1),
                hovertemplate="%{x:.2f} s<br>measured %{y:.1f}°"
                              "<extra></extra>",
            )
            fig.add_scatter(
                x=example_angles["time"],
                y=example_angles["smoothed_angle_degrees"], name="Smoothed",
                mode="lines", line=dict(color=style.ANGLE, width=3),
                hovertemplate="%{x:.2f} s<br>smoothed %{y:.1f}°"
                              "<extra></extra>",
            )
            fig.add_scatter(
                x=[row["time"] for row in frame_rows],
                y=[row["angle"] for row in frame_rows],
                mode="markers+text", name="Frames shown",
                text=[str(i) for i in range(1, len(frame_rows) + 1)],
                textfont=dict(color="#05211d", size=11),
                marker=dict(size=20, color=style.ACCENT,
                            line=dict(color=style.CARD, width=2)),
                hovertemplate="Frame %{text}<br>%{x:.2f} s · %{y:.1f}°"
                              "<extra></extra>",
            )
            top = example_angles["arm_angle_degrees"].max() + 22
            for x_mid, text in (
                (peak_time / 2,
                 f"Raising · {example['raising_duration_seconds']:.2f} s"),
                ((peak_time + end_time) / 2,
                 f"Lowering · {example['lowering_duration_seconds']:.2f} s"),
            ):
                fig.add_annotation(x=x_mid, y=top, text=text,
                                   showarrow=False,
                                   font=dict(color=style.MUTED, size=12))
            fig.add_vline(x=peak_time, line_dash="dot",
                          line_color=style.MUTED)
            fig.update_xaxes(title="Time in the repetition (s)")
            fig.update_yaxes(title="Arm angle (°)",
                             range=[0, top + 12])
            style.show(fig, height=340)
    with values:
        with style.panel("Extracted movement characteristics",
                         "The eight values stored for this repetition."):
            units = {"(°)": "°", "(s)": "s", "(°/s)": "°/s",
                     "(°/s²)": "°/s²"}
            items = []
            for name in data.FEATURES:
                text = data.FEATURE_LABELS[name]
                unit = next((u for mark, u in units.items()
                             if text.endswith(mark)), "")
                text = text.rsplit(" (", 1)[0]
                decimals = 2 if unit == "s" else 1
                items.append((text, f"{example_features[name]:.{decimals}f}",
                              unit))
            ov.html(ov.feature_list(items))
            ov.html(
                '<div class="ov-note">The angle is a 2D angle in the image, '
                "not a clinical joint measurement. Hypothetical movements "
                "appear only on the Visual Simulation page, where they are "
                "marked as simulation.</div>"
            )
else:
    st.info("The movement example has not been built. Run "
            "`python app/tools/build_overview_assets.py`.")

# ---------------------------------------------------------------- findings
ov.section(
    5, "Key research findings", "What the baseline experiments found",
    "Exploratory results from the original baseline experiments. They "
    "describe this small dataset; they are not evidence that the method "
    "works reliably.",
)
ov.html(ov.best_configuration(
    [
        ("Accuracy", main["accuracy"]),
        ("Balanced accuracy", main["balanced_accuracy"]),
        ("F1-score", main["f1"]),
        ("Macro balanced accuracy", main["macro_balanced_accuracy"]),
        ("Macro F1-score", main["macro_f1"]),
    ],
    majority,
))
st.write("")

left, right = st.columns(2, gap="medium")
with left:
    with style.panel(
        "What the model predicted for each unseen participant",
        f"For {one_class} of {len(behaviour)} participants, every "
        "repetition received the same label.",
    ):
        ordered = behaviour.sort_values("participant_id", ascending=False)
        names = [f"P{p}" for p in ordered["participant_id"]]
        fig = go.Figure()
        for column, name in (("predicted_correct", "Correct"),
                             ("predicted_incorrect", "Incorrect")):
            fig.add_bar(
                y=names, x=ordered[column], orientation="h",
                name=f"Predicted {name.lower()}",
                marker=dict(color=style.CLASS_COLORS[name],
                            line=dict(color=style.CARD, width=2)),
                customdata=ordered[["actual_correct", "actual_incorrect",
                                    "prediction_pattern"]],
                hovertemplate="%{y}: %{x} predicted " + name.lower()
                              + "<br>Actually %{customdata[0]} correct, "
                                "%{customdata[1]} incorrect"
                                "<br>%{customdata[2]}<extra></extra>",
            )
        fig.update_layout(barmode="stack", bargap=0.38)
        fig.update_xaxes(title="Repetitions of that participant")
        style.show(fig, height=330)

with right:
    with style.panel(
        "Did calibration help?",
        f"Balanced accuracy per participant, without and with calibration "
        f"on their first three repetitions. Better for {improved}, worse "
        f"for {worsened}.",
    ):
        ordered = calibration.sort_values("participant_id", ascending=False)
        names = [f"P{p}" for p in ordered["participant_id"]]
        fig = go.Figure()
        for name, before, after in zip(
                names, ordered["baseline_balanced_accuracy"],
                ordered["calibrated_balanced_accuracy"]):
            fig.add_scatter(
                x=[before * 100, after * 100], y=[name, name], mode="lines",
                line=dict(color="#3a5385", width=3), showlegend=False,
                hoverinfo="skip",
            )
        fig.add_scatter(
            x=ordered["baseline_balanced_accuracy"] * 100, y=names,
            mode="markers", name="Without calibration",
            marker=dict(size=13, color=style.SERIES_A,
                        line=dict(color=style.CARD, width=2)),
            hovertemplate="%{y} without calibration: %{x:.1f}%"
                          "<extra></extra>",
        )
        fig.add_scatter(
            x=ordered["calibrated_balanced_accuracy"] * 100, y=names,
            mode="markers", name="With calibration",
            marker=dict(size=13, color=style.SERIES_B,
                        line=dict(color=style.CARD, width=2)),
            customdata=ordered[["balanced_accuracy_change",
                                "test_repetitions"]].assign(
                balanced_accuracy_change=lambda d:
                    d["balanced_accuracy_change"] * 100),
            hovertemplate="%{y} with calibration: %{x:.1f}%"
                          "<br>change %{customdata[0]:+.1f} points on "
                          "%{customdata[1]} test repetitions"
                          "<extra></extra>",
        )
        fig.add_vline(x=50, line_dash="dash", line_color=style.MUTED)
        fig.update_xaxes(range=[-5, 105], title="Balanced accuracy (%)")
        style.show(fig, height=330)

ov.html(ov.takeaways([
    (f"{one_class} of {len(behaviour)}", "participants",
     "One label for everything",
     "For most unseen participants the model gave every repetition the "
     "same label, so it was not separating their correct from their "
     "incorrect repetitions."),
    (f"{improved} up · {worsened} down", "",
     "Calibration was not a consistent fix",
     "Adjusting to each person's first three unlabelled repetitions helped "
     "some participants and hurt others. Those results rest on only "
     f"{int(calibration['test_repetitions'].min())}–"
     f"{int(calibration['test_repetitions'].max())} test repetitions each."),
    (f"{style.percent(main['balanced_accuracy'])}", "balanced accuracy",
     "People differ more than the labels do",
     "Pooled performance sits at chance level. Differences between "
     "participants in how they move outweigh the difference between "
     "correct and incorrect repetitions."),
]))
ov.html(ov.caution(
    "How to read these numbers",
    f"These are exploratory results from {n_participants} participants and "
    f"{n_reps} repetitions, not evidence of clinical reliability. The best "
    f"configuration was picked from {n_configurations} configurations "
    "scored on the same Leave-One-Participant-Out folds, so its figures "
    "are likely to be optimistic (model-selection bias), and no "
    "configuration was confirmed on independent data.",
))

# ----------------------------------------------------------------- explore
ov.section(
    6, "Explore the research platform", "Go deeper, page by page",
    "Each page looks at the same study from a different angle.",
)
DESTINATIONS = [
    ("movement_explorer", "views/02_movement_explorer.py",
     "Movement Explorer",
     "Watch the recorded participant videos with pose landmarks, arm "
     "angles and the characteristics of each repetition.",
     '<span class="ov-chip"><i style="background:#12a594"></i>Real data'
     "</span>"),
    ("feature_analysis", "views/04_feature_analysis.py", "Feature Analysis",
     "Explore the extracted movement features and how they are "
     "distributed across classes and participants.", None),
    ("model_laboratory", "views/05_model_laboratory.py", "Model Laboratory",
     "Compare the baseline model configurations, their evaluation metrics "
     "and the experiments behind them.", None),
    ("participant_analysis", "views/06_participant_analysis.py",
     "Participant Analysis",
     "See how participants differ and how well the models generalise to "
     "each one.", None),
    ("research_insights", "views/07_research_insights.py",
     "Research Insights",
     "Read the main findings, the limitations and what they imply for "
     "future work.", None),
    ("visual_simulation", "views/03_visual_simulation.py",
     "Visual Simulation",
     "Pose a generic 3D figure to see how the arm angle and the movement "
     "features are defined. Hypothetical movements only.",
     '<span class="ov-chip sim"><i></i>Simulation · not experimental data'
     "</span>"),
]
for start in range(0, len(DESTINATIONS), 3):
    for column, (slug, path, title, text, chip) in zip(
            st.columns(3, gap="medium"), DESTINATIONS[start:start + 3]):
        with column.container(key=f"ov_nav_{slug}"):
            ov.html(ov.nav_preview(slug, title, text, chip))
            st.page_link(path, label=f"Open {title}",
                         icon=":material/arrow_forward:")
    st.write("")

# ------------------------------------------------------------- limitations
ov.section(
    7, "Research limitations", "What these results cannot tell you",
)
per_person = features.groupby("person_id").size()
ov.html(ov.limitations([
    ("people", f"Only {n_participants} participants",
     "Too few people to say how the method behaves in general. One "
     "unusual participant changes the overall picture."),
    ("few", f"{n_reps} repetitions in total",
     f"Each participant contributes {per_person.min()}–{per_person.max()} "
     "repetitions, so every per-participant score moves in large steps."),
    ("unseen", "Weak generalisation",
     "On unseen participants no configuration performed clearly better "
     "than chance."),
    ("flat", "2D angles from one camera",
     "The arm angle is a projection in the video image. It is not a "
     "clinical 3D joint measurement."),
    ("shield", "Not clinical validation",
     "This is a research demonstrator. Nothing here has been validated "
     "for assessment, rehabilitation or any medical use."),
]))
ov.html(
    '<div class="ov-foot">Method details, data sources, licences and '
    "credits are on the About the Research page.</div>"
)
st.page_link("views/08_about.py", label="About the Research",
             icon=":material/info:")
