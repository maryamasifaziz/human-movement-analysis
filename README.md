# Human Movement and Coordination Analysis

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit 1.60](https://img.shields.io/badge/Streamlit-1.60-FF4B4B?logo=streamlit&logoColor=white)
![MediaPipe 0.10.21](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7)
![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Status: research demonstrator](https://img.shields.io/badge/status-research%20demonstrator-0e1a30)

![Overview page of the interactive research platform](reports/overview_redesign/overview_hero.png)

*The Overview page of the interactive Streamlit platform (section 13). The figure is the generic 3D model from the Visual Simulation, not a participant. Full-page screenshots are in [`reports/overview_redesign/`](reports/overview_redesign/).*

## 1. Project Overview

Human Movement and Coordination Analysis is a computer vision and machine learning research project that investigates human arm movement patterns using video-based pose estimation and time-series analysis.

The project focuses on arm abduction exercises. It extracts body landmarks from video recordings, calculates arm movement angles over time, derives temporal and kinematic features, and explores whether these features can distinguish correctly performed repetitions from incorrectly performed repetitions.

The project also investigates how movement patterns vary between participants and how well machine learning models generalize to individuals whose data was not included during training.

## 2. Research Question

**Can video-based movement features help distinguish correctly performed arm abduction repetitions from incorrectly performed repetitions, particularly when evaluating participants unseen during model training?**

### Objectives

- Extract human body landmarks from exercise videos using pose estimation.
- Calculate upper-arm angles and track their changes over time.
- Extract temporal and movement-related features from individual repetitions.
- Investigate differences in movement patterns within and between participants.
- Evaluate machine learning models using participant-independent validation.
- Analyse classification errors and investigate the effects of participant-relative calibration.

## 3. Dataset

The project uses the publicly available **REHAB24-6 dataset**.

Dataset source: https://zenodo.org/records/13305826

The original dataset contains multiple exercises, participants, video recordings, and repetition-level annotations.

### Selected experimental subset

This project focuses on front-camera recordings of the arm abduction exercise.

| Property | Value |
|---|---:|
| Participants | 8 |
| Repetitions | 73 |
| Correct repetitions | 43 |
| Incorrect repetitions | 30 |
| Exercise | Arm abduction |
| Camera | Camera 17 |
| Video frame rate | 30 FPS |

Correctness labels are taken from the dataset annotations:

- `1`: Correct repetition.
- `0`: Incorrect repetition.

Participant 1 was included after additional visual inspection because the exercising subject could be distinguished from another person appearing in the background. This was an explicit inclusion decision despite the corresponding dataset metadata flag and is a consideration when interpreting the results.

The selected subset is relatively small and should be treated as an exploratory research dataset rather than a representative sample of all human movement.

## 4. Technology Stack

- Python 3.11
- OpenCV
- MediaPipe Pose
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter

## 5. Methodology

### 5.1 Video Processing

Selected exercise videos were extracted from the original dataset archive. Repetition boundaries were identified using the dataset's segmentation annotations.

Each repetition was processed using its corresponding video and frame interval.

### 5.2 Pose Estimation

MediaPipe Pose was used to estimate body landmarks in individual video frames.

The analysis focused on the following landmarks:

- Shoulder
- Elbow
- Hip

Landmark visibility values were also recorded to help assess pose-estimation quality.

### 5.3 Arm Angle Calculation

The project calculates a two-dimensional projected upper-arm angle using the shoulder-to-elbow vector relative to the shoulder-to-hip reference vector.

The angle is calculated frame by frame and smoothed using a centred rolling mean with a window of five frames.

The resulting angle trajectory represents changes in the projected arm position throughout each repetition.

**Important:** This is a two-dimensional projected angle, not a clinical three-dimensional shoulder joint measurement.

### 5.4 Feature Extraction

Eight movement features were selected for the initial machine learning experiments:

| Feature | Description |
|---|---|
| Maximum angle | Highest smoothed arm angle |
| Minimum angle | Lowest smoothed arm angle |
| Total duration | Total time taken for the repetition |
| Raising duration | Time spent raising the arm |
| Lowering duration | Time spent lowering the arm |
| Average raising speed | Average angular speed during raising |
| Average lowering speed | Average angular speed during lowering |
| Mean absolute angular acceleration | Average magnitude of angular acceleration |

Additional measurements, including range of motion and landmark visibility statistics, were retained in the expanded feature dataset.

## 6. Experimental Design

### 6.1 Unseen-Participant Evaluation

The main evaluation uses Leave-One-Participant-Out (LOPO) cross-validation.

In each fold:

1. One participant is held out for testing.
2. The remaining seven participants are used for training.
3. The trained model predicts the held-out participant's repetitions.
4. This process is repeated until all eight participants have been held out.

This evaluates whether a model trained on other individuals can generalize to an unseen participant.

### 6.2 Machine Learning Models

Three classifiers were evaluated:

- Logistic Regression
- Random Forest
- Support Vector Machine (RBF kernel)

Two feature configurations were compared:

- All eight extracted features.
- A reduced two-feature configuration consisting of raising duration and minimum angle.

This resulted in six model configurations.

Feature scaling was applied to Logistic Regression and SVM pipelines. Class weighting was used to account for class imbalance.

### 6.3 Additional Investigations

Several exploratory experiments were conducted:

- Known-participant evaluation using participant-specific training and testing splits.
- Within-participant feature comparisons.
- Permutation feature importance.
- Feature ablation experiments.
- Participant-wise model comparisons.
- Misclassification and movement-trajectory analysis.
- Participant-relative calibration using three initial unlabeled repetitions.

These investigations were used to understand model behaviour, feature usefulness, participant variation, and generalization limitations.

## 7. Results

### 7.1 Model Comparison

The following table reports the balanced accuracy obtained using Leave-One-Participant-Out evaluation.

| Model configuration | Pooled balanced accuracy | Macro balanced accuracy |
|---|---:|---:|
| Logistic Regression (8 features) | 39.8% | 43.0% |
| Random Forest (8 features) | 37.2% | 37.4% |
| SVM (8 features) | 46.4% | 43.3% |
| Logistic Regression (2 features) | **50.2%** | **53.8%** |
| Random Forest (2 features) | 32.9% | 30.4% |
| SVM (2 features) | 44.4% | 43.1% |

The two-feature Logistic Regression configuration achieved the strongest observed results among the six evaluated configurations.

Its selected features were:

1. Raising duration.
2. Minimum arm angle.

For this configuration:

- Pooled accuracy: 52.1%.
- Pooled balanced accuracy: 50.2%.
- Pooled F1-score: 59.8%.
- Macro balanced accuracy: 53.8%.
- Macro F1-score: 44.8%.

Pooled metrics combine predictions across all repetitions. Macro metrics calculate participant-level performance first and then average across participants, giving each participant equal weight.

These results are exploratory and do not establish a reliable classifier.

### 7.2 Participant Variation

Movement features varied substantially between participants.

The relationship between individual movement features and correctness was not consistent across all participants. Some features showed different patterns for different individuals.

The unseen-participant evaluation also showed that the model sometimes predicted only one class for a held-out participant.

These observations suggest that participant-associated variation is an important challenge for movement classification.

### 7.3 Calibration Experiment

An additional experiment investigated participant-relative normalization using three initial unlabeled repetitions from each held-out participant.

Calibration did not produce a consistent improvement over the matched baseline. It improved some participants' results while reducing performance for others.

Therefore, calibration was retained as an exploratory investigation rather than adopted as the final model configuration.

## 8. Limitations

The project has several limitations:

- The experimental subset contains only 73 repetitions from eight participants.
- The number of repetitions per participant is small.
- The dataset has more correct repetitions than incorrect repetitions.
- Two-dimensional projected angles are affected by camera orientation and body positioning.
- MediaPipe landmark estimates may contain tracking inaccuracies.
- The selected features may not capture all aspects of exercise correctness.
- Participant-level results are unstable because of the small test samples.
- The best-performing configuration was selected from exploratory experiments and has not been independently validated.
- The model's performance is not sufficient for clinical, rehabilitation, or real-world exercise assessment.

The project should therefore be interpreted as an exploratory analysis of human movement patterns and machine learning generalization.

## 9. Project Structure

```text
human-movement-analysis/
│
├── data/
│   ├── raw/
│   ├── metadata/
│   └── processed/
│
├── notebooks/
│
├── outputs/
│   ├── plots/
│   └── videos/
│
├── reports/
│
├── src/
│   ├── video_processing/
│   ├── pose_estimation/
│   └── feature_extraction/
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Main directories

- `data/raw/`: Original dataset archive and selected video recordings.
- `data/metadata/`: Dataset segmentation and annotation files.
- `data/processed/`: Extracted landmarks, movement features, predictions, and experimental results.
- `src/video_processing/`: Video inspection, annotation processing, and metadata preparation.
- `src/pose_estimation/`: Pose extraction, landmark validation, and participant data merging.
- `src/feature_extraction/`: Movement feature extraction, machine learning experiments, statistical analysis, and visualizations.
- `outputs/plots/`: Generated analysis and inspection plots.
- `outputs/videos/`: Selected video inspection outputs.
- `reports/`: Research documentation and final report materials.

## 10. Installation and Execution

### Requirements

- Python 3.11
- A Linux environment or Windows Subsystem for Linux (WSL)
- The REHAB24-6 dataset and selected video recordings

### Environment setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the analysis

Run scripts from the project root directory with the virtual environment activated.

For example:

```bash
python src/feature_extraction/prepare_experimental_dataset.py
```

Some scripts depend on outputs produced by earlier pipeline stages. Follow the execution order in Section 11 and ensure that the required dataset files are available.

## 11. Reproducibility and Execution Order

The project is organized into data preparation, pose estimation, feature extraction, and machine learning evaluation stages.

All commands should be executed from the project root directory with the virtual environment activated.

### 11.1 Data Preparation and Pose Estimation

**Step 1: Create expanded repetition metadata**

```bash
python src/video_processing/create_expanded_metadata.py
```

Input:
- `data/metadata/Segmentation.csv`

Output:
- `data/processed/expanded_arm_abduction_repetitions.csv`

This selects the original seven eligible participants and their arm-abduction repetitions.

**Step 2: Extract landmarks for the original participants**

```bash
python src/pose_estimation/extract_arm_abduction_batch.py
```

Inputs:
- Expanded repetition metadata.
- Seven selected Camera 17 videos in `data/raw/selected_videos/`.

Outputs:
- `data/processed/expanded_arm_abduction_landmarks.csv`
- `data/processed/expanded_arm_abduction_extraction_summary.csv`

**Step 3: Extract participant 1's candidate landmarks**

```bash
python src/pose_estimation/extract_participant1_candidates.py
```

Inputs:
- `data/processed/participant1_candidate_repetitions.csv`
- Participant 1 videos in `data/raw/participant1_review/`.

Outputs:
- `data/processed/participant1_candidate_landmarks.csv`
- `data/processed/participant1_candidate_extraction_summary.csv`

The candidate repetition metadata is a prerequisite created during the earlier participant selection and visual inspection process. It is not generated by Step 1.

**Step 4: Merge participant 1 with the original participants**

```bash
python src/pose_estimation/merge_participant1_data.py
```

Inputs:
- Original expanded metadata and landmarks.
- Participant 1 candidate metadata and landmarks.

Outputs:
- Combined `expanded_arm_abduction_repetitions.csv`.
- Combined `expanded_arm_abduction_landmarks.csv`.

This step overwrites the original expanded metadata and landmark files with the combined eight-participant versions. Regenerate the original seven-participant files before rerunning the merge.

**Step 5: Validate the combined landmarks**

```bash
python src/pose_estimation/validate_expanded_arm_abduction_landmarks.py
```

Input:
- `data/processed/expanded_arm_abduction_landmarks.csv`

This checks the landmark dataset structure, frame completeness, missing coordinates, pose detection, and visibility information.

### 11.2 Feature Extraction and Dataset Preparation

**Step 6: Extract movement features**

```bash
python src/feature_extraction/extract_expanded_arm_abduction_features.py
```

Inputs:
- Combined repetition metadata.
- Combined landmark dataset.
- Original selected exercise videos.

Outputs:
- `data/processed/expanded_arm_abduction_frame_angles.csv`
- `data/processed/expanded_arm_abduction_features.csv`

The script calculates smoothed arm-angle trajectories and repetition-level movement features.

**Step 7: Prepare the experimental dataset**

```bash
python src/feature_extraction/prepare_experimental_dataset.py
```

Input:
- `data/processed/expanded_arm_abduction_features.csv`

Output:
- `data/processed/experimental_features.csv`

The resulting dataset contains 73 repetitions, eight participants, eight model features, participant identifiers, and correctness labels.

**Step 8: Verify experimental splits**

```bash
python src/feature_extraction/verify_experimental_splits.py
```

Input:
- `data/processed/experimental_features.csv`

Output:
- `data/processed/experimental_split_manifest.csv`

The script creates known-participant and Leave-One-Participant-Out split assignments and verifies the dataset.

### 11.3 Machine Learning Experiments

After completing the dataset preparation stages, run the following scripts:

**Unseen-participant evaluation**

```bash
python src/feature_extraction/evaluate_unseen_participants.py
```

Outputs:
- `unseen_participant_results.csv`
- `unseen_participant_predictions.csv`

**Machine learning model comparison**

```bash
python src/feature_extraction/compare_machine_learning_models.py
```

Outputs:
- `model_comparison_results.csv`
- `model_comparison_predictions.csv`

This compares Logistic Regression, Random Forest, and SVM with eight-feature and two-feature configurations.

**Known-participant evaluation**

```bash
python src/feature_extraction/evaluate_known_participants.py
```

Outputs:
- `known_participant_results.csv`
- `known_participant_predictions.csv`

This experiment uses the participant-specific splits stored in the split manifest.

All evaluation result files are saved in `data/processed/`.

### 11.4 Additional Exploratory Experiments

The following scripts support additional research investigations and are not required to reproduce the main six-model comparison:

- `analyze_feature_correlations.py`
- `analyze_within_participant_features.py`
- `analyze_permutation_importance.py`
- `run_feature_ablation.py`
- `compare_models_by_participant.py`
- `analyze_model_errors.py`
- `analyze_participant_dependence.py`
- `evaluate_calibrated_unseen_participants.py`
- `evaluate_matched_unseen_baseline.py`
- `compare_calibration_results.py`

Additional visualization and inspection scripts are also available under the source directories.

### 11.5 Reproduction Notes

- The original REHAB24-6 dataset archive and selected video recordings must be available before rebuilding the pipeline.
- Participant 1's candidate metadata and reviewed videos are additional prerequisites.
- MediaPipe landmark extraction and feature extraction can take considerable time because they process video frames.
- The merge operation overwrites the original seven-participant metadata and landmark files.
- Existing processed datasets and evaluation outputs should be backed up before rerunning scripts that overwrite them.
- The reported results were obtained from the saved experimental dataset and the specified model configurations. Rerunning experiments should be treated as a reproduction attempt, not assumed to produce identical results if the input data or software environment differs.

## 12. Dataset Reference

REHAB24-6 dataset.

Zenodo: https://zenodo.org/records/13305826

Users of the dataset should consult its accompanying publication and licensing information and cite the original dataset appropriately in research outputs.

## 13. Interactive Research Platform

The `app/` directory contains a Streamlit application that presents the research interactively. It reads the files in `data/processed/` and never modifies them; it does not retrain models.

### Running it

From the project root, with the virtual environment activated:

```bash
pip install -r requirements.txt
python app/tools/build_clips.py
streamlit run app/main.py
```

`build_clips.py` only needs to be run once. It cuts one small clip per repetition from the source videos in `data/raw/` into `app_data/clips/` (about 5 MB in total). Without the clips, the Movement Explorer falls back to showing the stored angle trajectory.

### Pages

| Page | Content | Data |
|---|---|---|
| Overview | Research question, dataset, methodology, a worked example from one recorded repetition, baseline findings, limitations and links to the other pages | Real (the opening figure is an illustration) |
| Movement Explorer | Recorded video, pose overlay and arm-angle trajectory, synchronised frame by frame | Real |
| Visual Simulation | Interactive 3D human model showing a simulated arm rotation, the projected 2D angle, and hypothetical movement patterns | Simulated |
| Feature Analysis | Feature distributions, correlations, participant comparisons | Real |
| Model Laboratory | Six baseline configurations, confusion matrices, per-repetition predictions; a separate tab for improved experiments | Real |
| Participant Analysis | Individual differences, trajectories, prediction errors, calibration | Real |
| Research Insights | Interpretation, limitations, future directions | Real |
| About the Research | Dataset reference, methodology, reproducibility | — |

The Visual Simulation is the only page that does not use recorded data. It is labelled as simulated throughout and its movement patterns carry no correctness label.

### Structure

```text
app/
├── main.py                  entry point and navigation
├── views/                   one script per page
├── components/
│   ├── movement_player.py   synchronised video / skeleton / trajectory player
│   ├── overview.py          layout pieces and stylesheet of the Overview page
│   ├── simulation_3d.py     3D Visual Simulation (loads the files below)
│   └── simulation_3d.html   simulation code that runs in the browser
├── assets/                  simulated human model (.glb, CC0), logo files and
│                            Overview images (assets/overview/)
├── vendor/three/            three.js 0.187.0 (MIT), bundled for offline use
├── utils/
│   ├── data.py              read-only CSV loading, schema checks, metrics
│   └── style.py             colours, layout, chart defaults
└── tools/
    ├── build_clips.py               builds app_data/clips/
    ├── build_overview_assets.py     builds the Overview images
    └── export_simulation_model.py   regenerates the simulated model in Blender
```

The 3D model on the Visual Simulation page is a generic figure generated with MakeHuman / MPFB from CC0 assets. It is not derived from any participant, and nothing on that page is read from or written to the research data. The Three.js library and the model are bundled, so the page needs no internet connection. Licence documents and test reports are in `reports/`.

Results from improved experiments, once run, are read from `data/improved/` and shown separately from the baseline.

This platform is a research demonstrator, not a clinically validated assessment tool.
