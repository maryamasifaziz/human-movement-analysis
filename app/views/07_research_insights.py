"""Research Insights: the story of the results in plain language."""

import streamlit as st

from utils import data, style

style.page_header(
    "Research Insights",
    "What the experiments showed, why recognising movement quality in a new "
    "person turned out to be hard, and what remains open.",
)

features = data.features()
summary = data.experiment_summary()
main = summary[summary["experiment"] == data.MAIN_EXPERIMENT].iloc[0]
majority = data.majority_class_accuracy()
behaviour = data.load("participant_prediction_behaviour.csv")
distributions = data.load("participant_feature_distributions.csv")
calibration = data.load("calibration_comparison.csv")
consistency = data.load("feature_direction_consistency.csv").set_index(
    "feature")
known = data.load("known_participant_predictions.csv")
known_score = data.score(known["actual"], known["predicted"])

one_class = int((behaviour["prediction_pattern"] != "Both classes").sum())
n_participants = features["person_id"].nunique()

# ------------------------------------------------------------------------ 1
st.subheader("1 · What the original model achieved")
a, b, c = st.columns(3)
a.metric("Balanced accuracy, unseen people",
         style.percent(main["balanced_accuracy"]))
b.metric("Accuracy, unseen people", style.percent(main["accuracy"]))
c.metric("Always answering “correct”", style.percent(majority))
st.markdown(
    f"The best of six configurations — Logistic Regression on raising "
    f"duration and minimum angle — labelled "
    f"{int(main['true_positive'] + main['true_negative'])} of "
    f"{len(features)} held-out repetitions correctly. That is about what "
    "guessing achieves, and below a rule that simply calls every repetition "
    "correct. **In its current form the model does not recognise movement "
    "quality in people it has not seen.**"
)
st.markdown(
    f"When the model *had* seen some repetitions from the same person, "
    f"accuracy was {style.percent(known_score['accuracy'])} — but on only "
    f"{len(known)} test repetitions, so that figure is unstable and is not a "
    "controlled comparison."
)

# ------------------------------------------------------------------------ 2
st.subheader("2 · Why new people are difficult")
st.markdown(
    f"- **The model sorts people, not movements.** For {one_class} of "
    f"{n_participants} held-out participants it gave every repetition the "
    "same label.\n"
    f"- **People differ more than classes do.** Mean raising duration ranges "
    f"from {distributions['raising_duration_seconds_mean'].min():.2f} s to "
    f"{distributions['raising_duration_seconds_mean'].max():.2f} s across "
    f"participants; mean minimum angle from "
    f"{distributions['minimum_angle_degrees_mean'].min():.1f}° to "
    f"{distributions['minimum_angle_degrees_mean'].max():.1f}°. Within one "
    "person, minimum angle varies by roughly a degree.\n"
    "- **Minimum angle mostly describes resting posture.** It is reached "
    "while the arm hangs at the start or end of a repetition, so it reflects "
    "how a person stands rather than how well they performed the exercise.\n"
    "- **No feature points the same way for everyone.** Maximum angle is "
    f"higher in correct repetitions for "
    f"{int(consistency.loc['maximum_angle_degrees', 'participants_higher_in_correct'])} "
    f"participants and higher in incorrect ones for "
    f"{int(consistency.loc['maximum_angle_degrees', 'participants_higher_in_incorrect'])}. "
    "A rule learned from seven people can therefore be backwards for the "
    "eighth."
)
st.markdown(
    "One plausible reading, visible in the trajectories on the Participant "
    "Analysis page, is that “incorrect” covers different mistakes for "
    "different people — raising too high for some, not high enough for "
    "others. This has not yet been confirmed against the videos."
)

# ------------------------------------------------------------------------ 3
st.subheader("3 · Why calibration did not consistently help")
improved = int((calibration["balanced_accuracy_change"] > 0).sum())
worsened = int((calibration["balanced_accuracy_change"] < 0).sum())
st.markdown(
    "Calibration re-expresses each new person's measurements relative to "
    "their own first three repetitions, to remove personal offsets. It "
    f"improved {improved} participants and worsened {worsened}. Removing a "
    "personal offset cannot fix a rule that points in the wrong direction "
    "for that person, and three repetitions give a very noisy estimate of "
    "someone's typical movement. It remains an exploratory experiment, not "
    "the adopted model."
)

# ------------------------------------------------------------------------ 4
st.subheader("4 · Improvements tested so far")
if data.improved_result_files():
    st.markdown("See the **Improved experiments** tab of the Model "
                "Laboratory.")
else:
    st.markdown(
        "None yet. The baseline above is reported unchanged. Planned "
        "experiments are listed in the Model Laboratory and will be shown "
        "separately from the baseline once they have been run."
    )

# ------------------------------------------------------------------------ 5
st.subheader("5 · Limitations")
st.markdown(
    f"- **{n_participants} participants, {len(features)} repetitions.** "
    "Every conclusion here is exploratory.\n"
    "- **Optimistic best score.** The 2-feature model was selected on the "
    "same folds it is reported on.\n"
    "- **One 2D angle of one arm.** Mistakes that show up elsewhere — a "
    "bent elbow, a leaning trunk, a raised shoulder — are invisible to the "
    "current features.\n"
    "- **Fragile phase detection.** The raise/lower boundary is the single "
    "highest smoothed angle, which moves around when the arm is held at the "
    "top.\n"
    "- **Participant 1** was included despite an extra-person flag, after "
    "checking midpoint skeleton overlays only.\n"
    "- **Not clinically validated.** Nothing here should be used to assess "
    "a patient or an exercise programme."
)

# ------------------------------------------------------------------------ 6
st.subheader("6 · Where the research could go next")
st.markdown(
    "- Evaluate with nested participant-level validation and report "
    "uncertainty that respects participant grouping.\n"
    "- Add pose features that can see the other kinds of mistake.\n"
    "- Describe each repetition relative to the same person's reference "
    "movement, rather than in absolute units.\n"
    "- Use the dataset's other camera view and remaining recordings to "
    "increase the number of participants and repetitions.\n"
    "- Ask whether a single “correct / incorrect” label is the right target, "
    "or whether the type of error should be modelled."
)
