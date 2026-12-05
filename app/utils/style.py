"""Shared colours, page chrome (sidebar, top bar, cards) and chart defaults."""

from pathlib import Path

import streamlit as st

# Class colours are used for nothing else, anywhere in the app.
CORRECT = "#12a594"
INCORRECT = "#e5484d"
CLASS_COLORS = {"Correct": CORRECT, "Incorrect": INCORRECT}

# Neutral series colours for non-class comparisons.
SERIES_A = "#8b93a7"   # baseline / reference
SERIES_B = "#3b82f6"   # comparison
ANGLE = "#60a5fa"
ACCENT = "#2dd4bf"

SURFACE = "#081120"
CARD = "#0e1a30"
CARD_2 = "#0a1426"
BORDER = "#1c2c4a"
TEXT = "#e6ebf5"
MUTED = "#8fa0bd"

NAVIGATION = [
    ("views/01_overview.py", "Overview", ":material/home:"),
    ("views/02_movement_explorer.py", "Movement Explorer",
     ":material/play_circle:"),
    ("views/03_visual_simulation.py", "Visual Simulation",
     ":material/accessibility_new:"),
    ("views/04_feature_analysis.py", "Feature Analysis",
     ":material/bar_chart:"),
    ("views/05_model_laboratory.py", "Model Laboratory",
     ":material/science:"),
    ("views/06_participant_analysis.py", "Participant Analysis",
     ":material/group:"),
    ("views/07_research_insights.py", "Research Insights",
     ":material/lightbulb:"),
    ("views/08_about.py", "About the Research", ":material/info:"),
]

# The stick-figure mark used before the logo redesign, kept as a fallback.
LOGO_PREVIOUS = (
    '<svg width="34" height="34" viewBox="0 0 34 34" fill="none">'
    '<rect x="1" y="1" width="32" height="32" rx="9" fill="#0e1a30" '
    'stroke="#1c2c4a"/>'
    '<circle cx="17" cy="8.5" r="2.6" fill="#2dd4bf"/>'
    '<path d="M17 12.5v9M17 21.5l-3.5 7M17 21.5l3.5 7M17 14.5l-8.5-4.5'
    'M17 14.5l4.5 6" stroke="#2dd4bf" stroke-width="2" '
    'stroke-linecap="round"/>'
    '<circle cx="8.5" cy="10" r="1.7" fill="#e6ebf5"/></svg>'
)

_LOGO_FILE = Path(__file__).resolve().parents[1] / "assets" / "logo" / "logo_mark.svg"


def _load_logo():
    """Header mark: the silhouette form of the logo, drawn at 34 px."""
    if not _LOGO_FILE.exists():
        return LOGO_PREVIOUS
    markup = _LOGO_FILE.read_text(encoding="utf-8")
    return markup.replace(
        "<svg ",
        '<svg width="34" height="34" style="flex:0 0 34px" '
        'role="img" aria-label="Human Movement Analysis logo" ',
        1,
    )


LOGO = _load_logo()

CSS = f"""
<style>
.stApp {{ background: {SURFACE}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.block-container {{ padding: 1.4rem 2.2rem 3rem 2.2rem; max-width: 1380px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
h3 {{ font-size: 1.12rem !important; padding-top: 0.2rem !important; }}

/* ---------------------------------------------------------- sidebar */
section[data-testid="stSidebar"] {{
    background: {CARD_2}; border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
    display: none;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    padding-top: 1.3rem;
}}
.hma-brand {{ display: flex; gap: 11px; align-items: center;
              padding: 0 4px 16px 4px; margin-bottom: 10px;
              border-bottom: 1px solid {BORDER}; }}
.hma-brand b {{ display: block; font-size: 0.98rem; color: {TEXT};
                line-height: 1.2; }}
.hma-brand span {{ font-size: 0.7rem; color: {MUTED}; line-height: 1.25;
                   display: block; margin-top: 2px; }}
[data-testid="stSidebar"] [data-testid="stPageLink"] a {{
    border-radius: 8px; padding: 7px 10px; margin: 1px 0;
    border-left: 3px solid transparent; color: {MUTED};
}}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {{
    background: rgba(45,212,191,0.06);
}}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"],
[data-testid="stSidebar"] [data-testid="stPageLink"] a:has(p > strong),
[data-testid="stSidebar"] .hma-active + div a {{
    background: rgba(45,212,191,0.12); border-left-color: {ACCENT};
}}
[data-testid="stSidebar"] [data-testid="stPageLink"] p {{ font-size: 0.9rem; }}
.hma-sidenote {{ color: {MUTED}; font-size: 0.74rem; line-height: 1.45;
                 border-top: 1px solid {BORDER}; padding-top: 12px;
                 margin-top: 14px; }}

/* ---------------------------------------------------------- top bar */
.hma-topbar {{ display: flex; justify-content: space-between; gap: 18px;
               align-items: flex-start; flex-wrap: wrap;
               padding-bottom: 14px; margin-bottom: 18px;
               border-bottom: 1px solid {BORDER}; }}
.hma-topbar h1 {{ font-size: 1.55rem; margin: 0; padding: 0;
                  font-weight: 650; }}
.hma-topbar p {{ color: {MUTED}; margin: 3px 0 0 0; font-size: 0.93rem;
                 max-width: 78ch; }}
.hma-chips {{ display: flex; gap: 8px; flex-wrap: wrap; padding-top: 4px; }}
.hma-chip {{ display: inline-flex; align-items: center; gap: 7px;
             border: 1px solid {BORDER}; background: {CARD};
             border-radius: 999px; padding: 4px 12px; font-size: 0.76rem;
             color: {TEXT}; white-space: nowrap; }}
.hma-chip i {{ width: 7px; height: 7px; border-radius: 50%;
               display: inline-block; }}
.hma-chip.sim {{ border-color: #b7791f; color: #f6c860;
                 background: rgba(246,200,96,0.07); }}

/* ------------------------------------------------------------ cards */
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stVerticalBlock"][style*="border"] {{
    background: {CARD}; border-color: {BORDER} !important;
    border-radius: 12px !important;
}}
[data-testid="stMetric"] {{
    background: {CARD_2}; border: 1px solid {BORDER};
    border-radius: 10px; padding: 12px 14px;
}}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
[data-testid="stMetricValue"] {{ font-size: 1.55rem; }}
.hma-stats {{ display: grid; gap: 12px;
              grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); }}
.hma-stat {{ background: {CARD}; border: 1px solid {BORDER};
             border-radius: 12px; padding: 16px 12px; text-align: center; }}
.hma-stat b {{ display: block; font-size: 2.1rem; line-height: 1.1;
               font-weight: 650; font-variant-numeric: tabular-nums; }}
.hma-stat span {{ color: {MUTED}; font-size: 0.82rem; }}
.hma-stat small {{ display: block; color: {MUTED}; font-size: 0.72rem;
                   margin-top: 3px; }}
.hma-card {{ background: {CARD}; border: 1px solid {BORDER};
             border-radius: 12px; padding: 16px 18px; height: 100%; }}
.hma-card h4 {{ margin: 0 0 6px 0; padding: 0; font-size: 0.98rem; }}
.hma-card p {{ margin: 0; color: {MUTED}; font-size: 0.89rem;
               line-height: 1.5; }}
.hma-card .num {{ color: {ACCENT}; font-weight: 700; font-size: 0.74rem;
                  letter-spacing: 0.1em; display: block; margin-bottom: 5px; }}
.hma-key {{ background: rgba(45,212,191,0.07);
            border: 1px solid rgba(45,212,191,0.35); border-radius: 12px;
            padding: 16px 20px; }}
.hma-key h4 {{ margin: 0 0 6px 0; padding: 0; color: {ACCENT};
               font-size: 0.8rem; letter-spacing: 0.1em;
               text-transform: uppercase; }}
.hma-key p {{ margin: 0 0 6px 0; font-size: 0.95rem; line-height: 1.55; }}
.hma-key p:last-child {{ margin-bottom: 0; color: {MUTED}; }}

/* --------------------------------------------------------- pipeline */
.hma-pipeline {{ display: flex; flex-wrap: wrap; align-items: stretch;
                 gap: 6px; }}
.hma-step {{ flex: 1 1 128px; text-align: center; padding: 6px 4px; }}
.hma-step .dot {{ width: 40px; height: 40px; border-radius: 50%;
                  border: 2px solid {ACCENT}; color: {ACCENT};
                  display: inline-flex; align-items: center;
                  justify-content: center; font-weight: 700;
                  background: rgba(45,212,191,0.08); margin-bottom: 8px; }}
.hma-step b {{ display: block; font-size: 0.86rem; }}
.hma-step span {{ color: {MUTED}; font-size: 0.76rem; line-height: 1.35;
                  display: block; margin-top: 3px; }}
.hma-arrow {{ color: #3a5385; align-self: flex-start; padding-top: 14px;
              font-size: 1.1rem; flex: 0 0 auto; }}
@media (max-width: 900px) {{ .hma-arrow {{ display: none; }} }}

/* ------------------------------------------------------ small parts */
.hma-badge {{ display: inline-block; border-radius: 999px;
              padding: 3px 11px; font-size: 0.8rem; font-weight: 600;
              color: #fff; }}
.hma-tag {{ display: inline-block; border: 1px solid {BORDER};
            border-radius: 6px; padding: 2px 8px; font-size: 0.72rem;
            color: {MUTED}; letter-spacing: 0.06em;
            text-transform: uppercase; }}
.hma-table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
.hma-table th {{ text-align: left; color: {MUTED}; font-weight: 500;
                 font-size: 0.76rem; letter-spacing: 0.06em;
                 text-transform: uppercase; padding: 6px 10px;
                 border-bottom: 1px solid {BORDER}; }}
.hma-table td {{ padding: 8px 10px; border-bottom: 1px solid {BORDER}; }}
.hma-table tr:last-child td {{ border-bottom: 0; }}
.hma-table td.v {{ text-align: right; font-weight: 600;
                   font-variant-numeric: tabular-nums; white-space: nowrap; }}
.hma-table td.m {{ color: {MUTED}; }}
.hma-table tr.star td:first-child {{ color: {ACCENT}; }}
</style>
"""


def sidebar():
    """Brand block, navigation links and the standing disclaimer."""
    with st.sidebar:
        st.markdown(
            f'<div class="hma-brand">{LOGO}<div><b>Human Movement '
            "Analysis</b><span>Interactive Research and Movement "
            "Simulation Platform</span></div></div>",
            unsafe_allow_html=True,
        )
        for path, title, icon in NAVIGATION:
            st.page_link(path, label=title, icon=icon)
        st.markdown(
            '<div class="hma-sidenote">Research demonstrator built on the '
            "REHAB24-6 dataset. Exploratory results from 8 participants — "
            "not a clinically validated assessment tool.</div>",
            unsafe_allow_html=True,
        )


MODES = {
    "real": ('<span class="hma-chip"><i style="background:#12a594"></i>'
             "Real data</span>"),
    "baseline": ('<span class="hma-chip"><i style="background:#3b82f6"></i>'
                 "Baseline research</span>"),
    "simulation": ('<span class="hma-chip sim">Simulation · not '
                   "experimental data</span>"),
}


def page_header(title, lead, mode="real"):
    """Top bar: page title and description left, context chips right."""
    st.markdown(CSS, unsafe_allow_html=True)
    chips = MODES.get(mode, "")
    if mode != "simulation":
        chips = (
            '<span class="hma-chip"><i style="background:#2dd4bf"></i>'
            "REHAB24-6 · arm abduction</span>" + chips
        )
    st.markdown(
        f'<div class="hma-topbar"><div><h1>{title}</h1><p>{lead}</p></div>'
        f'<div class="hma-chips">{chips}</div></div>',
        unsafe_allow_html=True,
    )


def stats(items):
    """Row of stat tiles. items: (value, label, colour or None, note or None)."""
    tiles = "".join(
        f'<div class="hma-stat"><b style="color:{colour or TEXT}">{value}</b>'
        f"<span>{label}</span>"
        + (f"<small>{note}</small>" if note else "") + "</div>"
        for value, label, colour, note in items
    )
    st.markdown(f'<div class="hma-stats">{tiles}</div>',
                unsafe_allow_html=True)


def badge(text, color):
    return f'<span class="hma-badge" style="background:{color}">{text}</span>'


def class_badge(value):
    """Badge for a correctness value (1 or 0)."""
    if int(value) == 1:
        return badge("✓ Correct", CORRECT)
    return badge("✕ Incorrect", INCORRECT)


def tag(text):
    return f'<span class="hma-tag">{text}</span>'


def card(title, body, number=None):
    lead = f'<span class="num">{number}</span>' if number else ""
    return f'<div class="hma-card">{lead}<h4>{title}</h4><p>{body}</p></div>'


def key_finding(title, *paragraphs):
    body = "".join(f"<p>{text}</p>" for text in paragraphs)
    st.markdown(f'<div class="hma-key"><h4>{title}</h4>{body}</div>',
                unsafe_allow_html=True)


def panel(title=None, caption=None):
    """A bordered card container with an optional heading."""
    container = st.container(border=True)
    if title:
        container.markdown(f"**{title}**")
    if caption:
        container.caption(caption)
    return container


def show(fig, height=380, target=None, subplots=False):
    """Apply the shared chart look and render a Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, size=13),
        height=height,
        margin=dict(l=10, r=10, t=78 if subplots else 40, b=10),
        legend=dict(orientation="h", yanchor="bottom",
                    y=1.14 if subplots else 1.02, x=0,
                    title_text="", traceorder="normal"),
        hoverlabel=dict(bgcolor=CARD, bordercolor=BORDER,
                        font=dict(color=TEXT)),
    )
    fig.update_xaxes(gridcolor="#15223c", zerolinecolor=BORDER,
                     linecolor=BORDER)
    fig.update_yaxes(gridcolor="#15223c", zerolinecolor=BORDER,
                     linecolor=BORDER)
    (target or st).plotly_chart(fig, width="stretch",
                                config={"displayModeBar": False})


def percent(value):
    return f"{value * 100:.1f}%"
