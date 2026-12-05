"""Visual Simulation: an explanatory, clearly simulated 3D model of the method."""

import streamlit as st

from components.simulation_3d import simulation_3d
from utils import style

style.page_header(
    "Visual Simulation",
    "A simulated 3D arm movement that shows how a body position becomes an "
    "angle, a trajectory and a set of movement features.",
    mode="simulation",
)

st.warning(
    "**Everything on this page is a hypothetical simulation.** The figure, "
    "its movement and every number shown here are generated in your browser "
    "to explain the method. They are not observations of any participant, "
    "they are not part of the REHAB24-6 dataset, and they are never used in "
    "the experiments, model training or participant analysis. For real "
    "recordings, use the Movement Explorer.",
    icon=":material/science:",
)

model_name = simulation_3d()

st.subheader("How this relates to the research data")
a, b = st.columns(2)
a.markdown(style.card(
    "What the dataset contains",
    "REHAB24-6 gives flat video. The project measures a <b>2D projected "
    "angle</b> between the shoulder → elbow and shoulder → hip lines as "
    "they appear in the image. No 3D joint angles were measured.",
    "REAL DATA",
), unsafe_allow_html=True)
b.markdown(style.card(
    "What this page shows",
    "A generic 3D figure whose arm is rotated by a chosen amount: the "
    "<b>simulated frontal-plane rotation</b>. From the front, the projected "
    "2D angle equals it. Turn the view and the projected angle changes "
    "while the rotation does not, which is the main limit of measuring "
    "from one camera.",
    "SIMULATION",
), unsafe_allow_html=True)

st.write("")
with st.expander("What the simulated value is, and what it is not"):
    st.markdown(
        "- **It is** the rotation applied to the simulated upper arm in the "
        "plane facing the viewer, measured against the shoulder → hip line "
        "the same way the pipeline measures real landmarks.\n"
        "- **It is not** a clinical shoulder angle and it is not a true 3D "
        "joint angle. The shoulder, elbow and hip sit at slightly different "
        "depths, so the real 3D angle between those two lines differs from "
        "the displayed value by up to about 2°.\n"
        "- **The three movement patterns are invented examples.** None is "
        "labelled correct or incorrect, and the angles are not clinical "
        "thresholds.\n"
        "- **The feature summary** uses the same definitions as the "
        "research pipeline (5-frame smoothing, highest smoothed angle as "
        "the raise/lower boundary), applied to the simulated movement only."
    )

with st.expander("Limitations of the 3D figure"):
    st.markdown(
        "- **The shoulder is a visual approximation.** The model has no "
        "shoulder blade. A small, smoothly increasing collarbone rotation "
        "(up to 24° at 150°) keeps the shoulder rounded, chosen by eye and "
        "measurement, not from anatomical data. The armpit hollows "
        "unnaturally above about 130°.\n"
        "- **Between 10° and 25° the arm and chest surfaces overlap inside "
        "the armpit**, where real skin would compress. It is hidden from "
        "the front and side but can show from below or behind.\n"
        "- **The elbow stays straight** and the forearm does not rotate.\n"
        "- **One body shape only:** a generic adult of average build. It "
        "does not represent any participant.\n"
        "- The simulated range is 10° to 150°."
    )

with st.expander("Model and software credits"):
    st.markdown(
        "- **Human model:** generated with MakeHuman / MPFB 2.0.18 from "
        "CC0 assets; t-shirt by MargaretToigo and shorts by Cortu "
        "Johnstone, both CC0. "
        + (f"Loaded file: `{model_name}`." if model_name else "")
        + "\n- **3D rendering:** three.js 0.187.0 (MIT licence), bundled "
        "with the application; nothing is loaded from the internet.\n"
        "- Licence documents and test reports are in the project's "
        "`reports/` folder."
    )

st.page_link("views/02_movement_explorer.py",
             label="See real recorded repetitions in the Movement Explorer",
             icon=":material/play_circle:")
