"""About the Research: dataset, methodology and reproducibility."""

import streamlit as st

from utils import data, style

style.page_header(
    "About the Research",
    "Project details, dataset reference, methodology and how to reproduce "
    "the results.",
)

features = data.features()
summary = data.experiment_summary()
main = summary[summary["experiment"] == data.MAIN_EXPERIMENT].iloc[0]
n_reps = len(features)
n_participants = features["person_id"].nunique()
n_correct = int((features["correctness"] == 1).sum())

details, dataset, method, reproduce = st.tabs(
    ["Research details", "Dataset and data sources", "Methodology",
     "Reproducibility"]
)

# ------------------------------------------------------------------ details
with details:
    left, right = st.columns([1.3, 1], gap="medium")
    with left:
        with style.panel("Research question"):
            st.markdown(
                "Can video-based movement features help distinguish "
                "correctly performed arm-abduction repetitions from "
                "incorrectly performed ones, particularly for participants "
                "unseen during model training?"
            )
            st.markdown(
                "As the work progressed the question sharpened: **can a "
                "model learn movement characteristics that generalize "
                "across individuals, or do individual differences make "
                "universal movement classification difficult?**"
            )
        with style.panel("Objectives"):
            st.markdown(
                "1. Extract body landmarks from exercise videos with pose "
                "estimation.\n"
                "2. Calculate arm-movement angles over time.\n"
                "3. Extract temporal and movement features per repetition.\n"
                "4. Investigate differences within and between "
                "participants.\n"
                "5. Evaluate models with participant-independent "
                "validation.\n"
                "6. Analyse classification errors.\n"
                "7. Test whether participant-relative calibration improves "
                "generalization."
            )
    with right:
        with style.panel("Result in one line"):
            st.markdown(
                f"Best of six baseline configurations: "
                f"**{style.percent(main['accuracy'])}** accuracy and "
                f"**{style.percent(main['balanced_accuracy'])}** balanced "
                "accuracy on unseen participants — at chance level. The "
                "informative result is *why*: people differ more than "
                "correct and incorrect repetitions do."
            )
        with style.panel("Technology"):
            requirements = data.PROJECT_ROOT / "requirements.txt"
            if requirements.exists():
                packages = [
                    line.strip() for line in
                    requirements.read_text().splitlines()
                    if line.strip() and not line.startswith("#")
                ]
                st.markdown(" ".join(
                    style.tag(package.replace("==", " "))
                    for package in packages
                ), unsafe_allow_html=True)
            st.caption("Python 3.11 · versions read from requirements.txt.")
        st.info(
            "This is a research project, not a clinical assessment tool.",
            icon=":material/info:",
        )

# ------------------------------------------------------------------ dataset
with dataset:
    st.markdown(
        "Three kinds of content appear in this platform. They are never "
        "mixed."
    )
    a, b, c = st.columns(3)
    a.markdown(style.card(
        "Original dataset",
        "REHAB24-6: six rehabilitation exercises, multiple participants, "
        "two cameras, with repetition-level segmentation and correctness "
        "annotations. Published on Zenodo (record 13305826).",
        "SOURCE",
    ), unsafe_allow_html=True)
    b.markdown(style.card(
        "Selected experimental subset",
        f"Arm abduction, Camera 17, front view, 30 FPS: {n_participants} "
        f"participants, {n_reps} repetitions ({n_correct} correct, "
        f"{n_reps - n_correct} incorrect). Every chart and number outside "
        "the Visual Simulation comes from this subset.",
        "REAL DATA",
    ), unsafe_allow_html=True)
    c.markdown(style.card(
        "Simulated examples",
        "The Visual Simulation page only. A generic 3D figure and "
        "hypothetical movement patterns that explain the method. Always "
        "marked as simulated and never labelled correct or incorrect.",
        "SIMULATION",
    ), unsafe_allow_html=True)
    st.write("")
    with style.panel("Dataset reference"):
        st.markdown(
            "REHAB24-6 dataset — https://zenodo.org/records/13305826\n\n"
            "Please cite the dataset and its accompanying publication as "
            "specified on the Zenodo record, and respect its licence: "
            "commercial use requires appropriate permission."
        )
    with style.panel("Selection criteria and one documented exception"):
        st.markdown(
            "- Exercise: arm abduction (right arm). Camera 17, front "
            "orientation. No motion-capture error flag.\n"
            "- Participants 2–9: only repetitions with **no** extra person "
            "flagged in Camera 17.\n"
            "- **Participant 1 is an inclusion exception.** All 15 of "
            "their repetitions carry an extra-person flag. They were "
            "included after inspecting skeleton overlays at the midpoint "
            "of each repetition, where tracking followed the exercising "
            "person. Not every frame was inspected.\n"
            "- Participant 6 has no front-view arm-abduction recording and "
            "is not part of the subset."
        )

# -------------------------------------------------------------- methodology
with method:
    left, right = st.columns(2, gap="medium")
    with left:
        with style.panel("From video to features"):
            st.markdown(
                "1. **Pose estimation.** MediaPipe Pose (model complexity "
                "2) on every frame of each annotated repetition; 33 "
                "landmarks with visibility scores.\n"
                "2. **Arm angle.** The 2D angle between shoulder → elbow "
                "and shoulder → hip, in image pixels, per frame.\n"
                "3. **Smoothing.** Centred rolling mean over 5 frames.\n"
                "4. **Phases.** The highest smoothed angle separates "
                "raising from lowering.\n"
                "5. **Features.** Maximum and minimum angle; total, "
                "raising and lowering duration; raising and lowering "
                "speed; mean absolute angular acceleration."
            )
        with style.panel("Model configurations"):
            st.markdown(
                "- **Logistic Regression** — standardized features, "
                "balanced class weights.\n"
                "- **Random Forest** — 300 trees, balanced class weights.\n"
                "- **SVM** — RBF kernel, C = 1, standardized features, "
                "balanced class weights.\n\n"
                "Each with all eight features and with two (raising "
                "duration, minimum angle): six configurations."
            )
    with right:
        with style.panel("Experimental design"):
            st.markdown(
                "- **Unseen participants (main experiment).** "
                "Leave-One-Participant-Out: train on seven people, test on "
                "the eighth, repeat for all eight.\n"
                "- **Known participants.** A stratified 75/25 split inside "
                "each participant, for contrast.\n"
                "- **Calibration.** Re-express a new person's features "
                "relative to their first three repetitions, scored against "
                "a matched baseline on the same test repetitions.\n"
                "- Scaling is always fitted on training data only."
            )
        with style.panel("Limitations"):
            st.markdown(
                f"- {n_participants} participants and {n_reps} "
                "repetitions: exploratory, with wide uncertainty.\n"
                "- The 2-feature configuration was selected on the folds "
                "it is reported on (model-selection bias).\n"
                "- 2D projected angle of one arm; sensitive to body "
                "orientation and pose-estimation quality.\n"
                "- Peak-based phase detection is fragile when the arm is "
                "held at the top.\n"
                "- No clinical validation."
            )

# ---------------------------------------------------------- reproducibility
with reproduce:
    with style.panel("Run this platform"):
        st.markdown("From the project root, with the virtual environment "
                    "activated:")
        st.code(
            "pip install -r requirements.txt\n"
            "python app/tools/build_clips.py   # once: builds the video clips\n"
            "streamlit run app/main.py",
            language="bash",
        )
    with style.panel("Re-run the baseline experiments"):
        st.code(
            "python src/feature_extraction/prepare_experimental_dataset.py\n"
            "python src/feature_extraction/compare_machine_learning_models.py\n"
            "python src/feature_extraction/evaluate_known_participants.py\n"
            "python src/feature_extraction/evaluate_calibrated_unseen_participants.py\n"
            "python src/feature_extraction/evaluate_matched_unseen_baseline.py",
            language="bash",
        )
        st.caption(
            "These scripts overwrite the result files in data/processed/. "
            "With fixed random seeds they reproduce the saved predictions "
            "exactly."
        )
    with style.panel("Where the numbers come from"):
        st.markdown(
            "The platform reads the CSV files in `data/processed/` and "
            "recomputes metrics from the saved prediction files. It does "
            "not retrain models and writes nothing to the research data. "
            "Video clips in `app_data/clips/` are derived copies of the "
            "source recordings, cut to each annotated repetition."
        )
