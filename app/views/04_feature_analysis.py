"""Feature Analysis: how each extracted feature behaves across people."""

import plotly.graph_objects as go
import streamlit as st

from utils import data, style

style.page_header(
    "Feature Analysis",
    "Each repetition is summarised by eight numbers — this is what the "
    "models receive. Explore how they differ between correct and incorrect "
    "repetitions, and between people.",
)

features = data.features()
features["class"] = features["correctness"].map(data.CLASS_LABELS)
participants = sorted(features["person_id"].unique())

# ------------------------------------------------------------------ filters
a, b, c = st.columns([2, 2, 1.4])
feature = a.selectbox(
    "Feature", data.FEATURES,
    index=data.FEATURES.index("raising_duration_seconds"),
    format_func=data.FEATURE_LABELS.get,
)
chosen = b.multiselect(
    "Participants", participants, default=participants,
    format_func=lambda p: f"Participant {p}",
)
classes = c.multiselect(
    "Correctness", ["Correct", "Incorrect"], default=["Correct", "Incorrect"]
)

selection = features[
    features["person_id"].isin(chosen) & features["class"].isin(classes)
]
label = data.FEATURE_LABELS[feature]

if selection.empty:
    st.info("No repetitions match the current filters.")
    st.stop()

# ----------------------------------------------------------- by participant
st.subheader(f"{label.split(' (')[0]} by participant")
fig = go.Figure()
for name in classes:
    subset = selection[selection["class"] == name]
    fig.add_box(
        x=[f"P{p}" for p in subset["person_id"]], y=subset[feature],
        name=name, marker_color=style.CLASS_COLORS[name],
        boxpoints="all", jitter=0.4, pointpos=0, line_width=1.5,
        marker_size=6,
        customdata=subset[["video_id", "repetition_number"]],
        hovertemplate="%{customdata[0]} rep %{customdata[1]}<br>"
                      "%{y:.2f}<extra>" + name + "</extra>",
    )
fig.update_layout(boxmode="group")
fig.update_xaxes(categoryorder="array",
                 categoryarray=[f"P{p}" for p in participants])
fig.update_yaxes(title=label)
style.show(fig, height=400)
st.caption(
    "Each dot is one repetition. Look at whether the two colours separate "
    "within a participant, and whether that separation points the same way "
    "for every participant."
)

# ------------------------------------------------------------- distribution
left, right = st.columns([1.3, 1])
with left:
    st.subheader("Overall distribution")
    fig = go.Figure()
    for name in classes:
        fig.add_histogram(
            x=selection.loc[selection["class"] == name, feature], name=name,
            marker=dict(color=style.CLASS_COLORS[name],
                        line=dict(color=style.SURFACE, width=1)),
            opacity=0.75, nbinsx=18,
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=label)
    fig.update_yaxes(title="Repetitions")
    style.show(fig, height=320)

with right:
    st.subheader("Summary")
    stats = (
        selection.groupby("class")[feature]
        .agg(["count", "mean", "std", "min", "max"]).round(2)
        .rename(columns={"count": "n"})
    )
    st.dataframe(stats, width="stretch")
    st.caption("Pooled over the selected participants.")

# ---------------------------------------------------------------- the table
with st.expander("Individual repetition measurements"):
    st.dataframe(
        selection[["person_id", "video_id", "repetition_number", "class",
                   feature]]
        .rename(columns={"person_id": "Participant", "video_id": "Video",
                         "repetition_number": "Repetition",
                         "class": "Annotation", feature: label}),
        hide_index=True, width="stretch",
    )

# ------------------------------------------------------------ relationships
st.divider()
st.subheader("Feature relationships")
left, right = st.columns([1, 1.15], gap="medium")
short = {f: data.FEATURE_LABELS[f].split(" (")[0] for f in data.FEATURES}

with left:
    with style.panel(
        "Correlation between features",
        "Pearson correlation over all 73 repetitions.",
    ):
        correlation = features[data.FEATURES].corr()
        names = [short[f] for f in data.FEATURES]
        fig = go.Figure(go.Heatmap(
            z=correlation.to_numpy(), x=names, y=names, zmin=-1, zmax=1,
            colorscale=[[0, "#b45309"], [0.5, "#16233f"], [1, "#2563eb"]],
            xgap=2, ygap=2, colorbar=dict(thickness=10, len=0.85),
            text=correlation.round(2).to_numpy(), texttemplate="%{text}",
            textfont=dict(size=11),
            hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(showticklabels=False)
        style.show(fig, height=400)
        st.caption("Columns follow the same order as the rows.")

with right:
    with style.panel(
        "Raising duration against minimum angle",
        "The two features used by the best baseline configuration.",
    ):
        x_feature, y_feature = data.REDUCED_FEATURES
        fig = go.Figure()
        for name in ("Correct", "Incorrect"):
            subset = features[features["class"] == name]
            fig.add_scatter(
                x=subset[x_feature], y=subset[y_feature], mode="markers",
                name=name,
                marker=dict(color=style.CLASS_COLORS[name], size=10,
                            line=dict(color=style.CARD, width=2)),
                customdata=subset[["person_id", "video_id",
                                   "repetition_number"]],
                hovertemplate="P%{customdata[0]} · %{customdata[1]} rep "
                              "%{customdata[2]}<br>raising %{x:.2f} s · "
                              "min angle %{y:.1f}°<extra>" + name
                              + "</extra>",
            )
        fig.update_xaxes(title=data.FEATURE_LABELS[x_feature])
        fig.update_yaxes(title=data.FEATURE_LABELS[y_feature])
        style.show(fig, height=430)

st.caption(
    "The two classes overlap almost completely in this plane. Correlation "
    "describes how features move together in this small sample; it does "
    "not show that any feature causes a repetition to be correct or "
    "incorrect."
)

# ---------------------------------------------- why the two reduced features
st.divider()
st.subheader("Why raising duration and minimum angle were selected")
st.markdown(
    "The reduced baseline model uses only **raising duration** and "
    "**minimum angle**. They were chosen because they were the only two "
    "features with positive permutation importance in the 8-feature "
    "Logistic Regression."
)

importance = data.load("permutation_feature_importance.csv").sort_values(
    "balanced_accuracy_importance"
)
consistency = data.load("feature_direction_consistency.csv")

left, right = st.columns([1.3, 1])
with left:
    fig = go.Figure()
    fig.add_bar(
        y=importance["feature"].map(data.FEATURE_LABELS),
        x=importance["balanced_accuracy_importance"],
        orientation="h", marker_color=style.SERIES_B,
        error_x=dict(type="data", array=importance["importance_std"],
                     color=style.MUTED, thickness=1.5),
        hovertemplate="%{y}<br>importance %{x:.4f}<extra></extra>",
    )
    fig.add_vline(x=0, line_color=style.MUTED)
    fig.update_xaxes(title="Change in balanced accuracy when shuffled "
                           "(bars: ± 1 std)")
    fig.update_layout(title="Permutation importance (8-feature model)")
    style.show(fig, height=360)

with right:
    st.markdown("**Direction across participants**")
    table = consistency.assign(
        Feature=consistency["feature"].map(data.FEATURE_LABELS)
    )[["Feature", "participants_higher_in_correct",
       "participants_higher_in_incorrect"]]
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "participants_higher_in_correct": "Higher when correct",
            "participants_higher_in_incorrect": "Higher when incorrect",
        },
    )
    st.caption(
        f"Number of participants (of {int(consistency['participants_compared'].max())}) "
        "whose mean is higher in each class."
    )

top = importance.sort_values("balanced_accuracy_importance").iloc[-2:]
st.warning(
    "**Read this result with care.** The two positive importances "
    f"({top['balanced_accuracy_importance'].iloc[1]:+.4f} and "
    f"{top['balanced_accuracy_importance'].iloc[0]:+.4f}) are smaller than "
    f"their own standard deviations (about "
    f"{top['importance_std'].mean():.3f}), and they were measured on the "
    "same held-out folds later used to report the 2-feature model's score. "
    "The selection is therefore within noise and the reported score is "
    "likely optimistic. Negative importance does not prove a feature is "
    "useless."
)
