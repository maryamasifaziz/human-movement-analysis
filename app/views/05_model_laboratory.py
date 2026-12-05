"""Model Laboratory: baseline experiments, kept apart from improved ones."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import data, style

style.page_header(
    "Model Laboratory",
    "Six baseline model configurations, each evaluated on participants it "
    "never saw during training. All numbers are recomputed from the saved "
    "prediction files.",
    mode="baseline",
)

summary = data.experiment_summary()
saved_predictions = data.predictions()
per_participant = data.participant_results()
majority = data.majority_class_accuracy()

baseline_tab, improved_tab = st.tabs(
    ["Baseline experiments", "Improved experiments"]
)

# ================================================================= baseline
with baseline_tab:
    st.markdown(
        style.tag("Baseline experiment") + "&nbsp; "
        + style.tag("Leave-One-Participant-Out") + "&nbsp; "
        + style.tag(f"{saved_predictions[data.REP_KEY].drop_duplicates().shape[0]} repetitions"),
        unsafe_allow_html=True,
    )

    # ---- comparison chart
    st.subheader("Balanced accuracy on unseen participants")
    ordered = summary.sort_values("balanced_accuracy")
    fig = go.Figure()
    fig.add_bar(
        y=ordered["label"], x=ordered["balanced_accuracy"] * 100,
        orientation="h", marker_color=style.SERIES_B,
        text=[f"{v * 100:.1f}%" for v in ordered["balanced_accuracy"]],
        textposition="inside", insidetextanchor="end",
            textfont=dict(color="#ffffff"),
        hovertemplate="%{y}<br>%{x:.1f}%<extra></extra>",
    )
    fig.add_vline(x=50, line_dash="dash", line_color=style.MUTED,
                  annotation_text="Chance (50%)",
                  annotation_position="top")
    fig.update_xaxes(range=[0, 100], title="Pooled balanced accuracy (%)")
    style.show(fig, height=330)
    st.caption(
        "Balanced accuracy averages the hit rate on correct and on "
        "incorrect repetitions, so 50% is what guessing achieves."
    )

    # ---- full table
    table = summary[[
        "label", "accuracy", "balanced_accuracy", "precision", "recall",
        "f1", "macro_balanced_accuracy", "macro_f1",
    ]].copy()
    for column in table.columns[1:]:
        table[column] = table[column] * 100
    percent_column = lambda title: st.column_config.NumberColumn(
        title, format="%.1f%%")
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "label": "Model configuration",
            "accuracy": percent_column("Accuracy"),
            "balanced_accuracy": percent_column("Balanced accuracy"),
            "precision": percent_column("Precision"),
            "recall": percent_column("Recall"),
            "f1": percent_column("F1"),
            "macro_balanced_accuracy": percent_column("Macro bal. acc."),
            "macro_f1": percent_column("Macro F1"),
        },
    )
    st.caption(
        f"Positive class = correct repetition. Reference: always predicting "
        f"“correct” gives {style.percent(majority)} accuracy and 50% "
        "balanced accuracy."
    )

    # ---- one experiment in detail
    st.divider()
    experiment = st.selectbox(
        "Inspect one configuration", summary["experiment"],
        index=int(summary.index[
            summary["experiment"] == data.MAIN_EXPERIMENT][0]),
        format_func=lambda e: data.EXPERIMENT_LABELS.get(e, e),
    )
    row = summary[summary["experiment"] == experiment].iloc[0]
    experiment_predictions = saved_predictions[
        saved_predictions["experiment"] == experiment
    ]

    a, b, c, d, e = st.columns(5)
    a.metric("Accuracy", style.percent(row["accuracy"]))
    b.metric("Balanced accuracy", style.percent(row["balanced_accuracy"]))
    c.metric("Precision", style.percent(row["precision"]))
    d.metric("Recall", style.percent(row["recall"]))
    e.metric("F1-score", style.percent(row["f1"]))

    left, right = st.columns([1, 1.4])
    with left:
        st.markdown("**Confusion matrix**")
        matrix = [
            [row["true_negative"], row["false_positive"]],
            [row["false_negative"], row["true_positive"]],
        ]
        fig = go.Figure(go.Heatmap(
            z=matrix,
            x=["Predicted incorrect", "Predicted correct"],
            y=["Actually incorrect", "Actually correct"],
            colorscale=[[0, "#13203a"], [1, style.SERIES_B]],
            showscale=False, xgap=3, ygap=3,
            text=matrix, texttemplate="%{text}",
            textfont=dict(size=22, color=style.TEXT),
            hovertemplate="%{y}, %{x}: %{z}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        style.show(fig, height=300)
        st.caption("Counts of repetitions over all eight held-out folds.")

    with right:
        st.markdown("**Result for each held-out participant**")
        folds = per_participant[
            per_participant["experiment"] == experiment
        ].copy()
        folds["predicted"] = [
            "Every repetition → incorrect" if tp + fp == 0
            else "Every repetition → correct" if tn + fn == 0
            else "Both classes"
            for tn, fp, fn, tp in zip(
                folds["true_negative"], folds["false_positive"],
                folds["false_negative"], folds["true_positive"])
        ]
        folds["accuracy"] *= 100
        folds["balanced_accuracy"] *= 100
        st.dataframe(
            folds[["participant_id", "test_repetitions", "accuracy",
                   "balanced_accuracy", "predicted"]],
            hide_index=True, width="stretch",
            column_config={
                "participant_id": "Participant",
                "test_repetitions": "Repetitions",
                "accuracy": percent_column("Accuracy"),
                "balanced_accuracy": percent_column("Balanced accuracy"),
                "predicted": "What the model predicted",
            },
        )
        single = int((folds["predicted"] != "Both classes").sum())
        st.caption(
            f"For {single} of {len(folds)} participants this model gave "
            "every repetition the same label — a balanced accuracy of "
            "exactly 50% for that person."
        )

    with st.expander("Every prediction for this configuration"):
        detail = experiment_predictions.copy()
        detail["Actual"] = detail["actual_correctness"].map(data.CLASS_LABELS)
        detail["Predicted"] = detail["predicted_correctness"].map(
            data.CLASS_LABELS)
        detail["Outcome"] = [
            "Correct prediction" if a == p else "Incorrect prediction"
            for a, p in zip(detail["actual_correctness"],
                            detail["predicted_correctness"])
        ]
        st.dataframe(
            detail[["participant_id", "video_id", "repetition_number",
                    "Actual", "Predicted", "Outcome"]]
            .rename(columns={"participant_id": "Participant",
                             "video_id": "Video",
                             "repetition_number": "Repetition"}),
            hide_index=True, width="stretch",
        )

    # ---- inspect one repetition
    st.divider()
    st.subheader("Inspect one repetition")
    feature_table = data.features()
    a, b = st.columns([1, 2.2], gap="medium")
    with a:
        people = sorted(feature_table["person_id"].unique())
        person = st.selectbox("Participant", people,
                              format_func=lambda p: f"P{p}", key="inspect_p")
        person_reps = feature_table[feature_table["person_id"] == person]
        keys = [(r.video_id, int(r.repetition_number))
                for r in person_reps.itertuples()]
        chosen_key = st.selectbox(
            "Repetition", keys,
            format_func=lambda k: f"{k[0]} · repetition {k[1]}",
            key="inspect_r",
        )
        one = person_reps[
            (person_reps["video_id"] == chosen_key[0])
            & (person_reps["repetition_number"] == chosen_key[1])
        ].iloc[0]
        st.markdown(
            f"Actual label&nbsp; {style.class_badge(one['correctness'])}",
            unsafe_allow_html=True,
        )
        st.caption("Dataset annotation.")
    with b:
        rep_predictions = saved_predictions[
            (saved_predictions["video_id"] == chosen_key[0])
            & (saved_predictions["repetition_number"] == chosen_key[1])
        ]
        rows = []
        for item in rep_predictions.itertuples():
            right_call = (item.predicted_correctness
                          == item.actual_correctness)
            rows.append(
                f"<tr><td>{data.EXPERIMENT_LABELS.get(item.experiment, item.experiment)}</td>"
                f"<td>{style.class_badge(item.predicted_correctness)}</td>"
                f'<td class="m">'
                f'{"Correct prediction" if right_call else "Incorrect prediction"}'
                f"</td></tr>"
            )
        st.markdown(
            '<table class="hma-table"><tr><th>Model configuration</th>'
            "<th>Predicted label</th><th>Outcome</th></tr>"
            + "".join(rows) + "</table>",
            unsafe_allow_html=True,
        )
    with st.expander("Feature values the models received for this repetition"):
        st.dataframe(
            one[data.FEATURES].rename(data.FEATURE_LABELS).to_frame("Value")
            .astype(float).round(2),
            width="stretch",
        )

    # ---- known-participant comparison
    st.divider()
    st.subheader("Known versus unseen participants")
    a, b = st.columns(2)
    a.markdown(style.card(
        "Known participants",
        "The model is trained and tested on different repetitions from the "
        "same people. It can learn each person's own habits.",
    ), unsafe_allow_html=True)
    b.markdown(style.card(
        "Unseen participants",
        "The model is trained on seven people and tested on an eighth it "
        "has never encountered. This is the question the research asks.",
    ), unsafe_allow_html=True)
    st.write("")
    known = data.load("known_participant_predictions.csv")
    known_score = data.score(known["actual"], known["predicted"])
    unseen8 = summary[
        summary["experiment"] == "Logistic_Regression_All_8_features"
    ].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Known · accuracy", style.percent(known_score["accuracy"]))
    b.metric("Known · balanced accuracy",
             style.percent(known_score["balanced_accuracy"]))
    c.metric("Unseen · accuracy", style.percent(unseen8["accuracy"]))
    d.metric("Unseen · balanced accuracy",
             style.percent(unseen8["balanced_accuracy"]))
    st.caption(
        "Both use the 8-feature Logistic Regression. Known: trained on 75% "
        "of each participant's repetitions, tested on the remaining 25% "
        f"({len(known)} test repetitions, so the estimate is unstable). "
        "Unseen: Leave-One-Participant-Out over all 73 repetitions. This is "
        "not a controlled comparison — training-set sizes and procedures "
        "differ."
    )

    st.info(
        "**Limitations of the baseline.** The 2-feature configuration was "
        "selected by comparing configurations on these same folds, so its "
        "score is likely optimistic. Every score rests on 8 participants; "
        "differences of a few percentage points between configurations are "
        "not meaningful."
    )

# ================================================================= improved
with improved_tab:
    st.markdown(style.tag("Improved experiment"), unsafe_allow_html=True)
    files = data.improved_result_files()
    if not files:
        st.info(
            "**No improved experiments have been run yet.** This tab only "
            "shows experiments that have actually been implemented and "
            "evaluated; results will appear here once they are saved to "
            "`data/improved/`."
        )
        st.markdown(
            "Planned, in priority order:\n"
            "1. Reference baselines, a label-permutation test and "
            "participant-level uncertainty intervals.\n"
            "2. Nested Leave-One-Participant-Out, so feature selection never "
            "sees the test participant.\n"
            "3. Additional pose features (elbow flexion, trunk lean, "
            "shoulder elevation) and a more robust phase detector.\n"
            "4. Participant-relative calibration that does not depend on "
            "recording order."
        )
    else:
        for path in files:
            st.markdown(f"**{path.name}**")
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
