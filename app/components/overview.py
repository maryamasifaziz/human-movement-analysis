"""
Building blocks for the Overview page: its stylesheet and the functions that
turn project data into HTML.

Nothing here invents a number. Every value is passed in by the page, which
reads it from data/processed through utils.data. Images come from
app/assets/overview (see app/tools/build_overview_assets.py).
"""

import base64
import json
import math
from functools import lru_cache
from pathlib import Path
from string import Template

import streamlit as st

from utils import style

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "overview"

MIME = {".webp": "image/webp", ".jpg": "image/jpeg", ".png": "image/png"}

# MediaPipe Pose landmark numbers used by the research pipeline.
RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_HIP = 12, 14, 24
SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
    (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
]


@lru_cache(maxsize=None)
def image_uri(name):
    """An image from app/assets/overview as a data URI, or None if absent."""
    path = ASSETS / name
    if not path.exists():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{MIME[path.suffix]};base64,{encoded}"


@lru_cache(maxsize=None)
def asset_json(name):
    path = ASSETS / name
    return json.loads(path.read_text()) if path.exists() else None


def html(markup):
    """Render HTML through st.markdown without Markdown reading the
    indentation as a code block."""
    flat = " ".join(line.strip() for line in markup.splitlines()
                    if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


# ---------------------------------------------------------------- icons
_ICONS = {
    "video": '<rect x="3" y="6" width="13" height="12" rx="2.5"/>'
             '<path d="M16 10.5l5-3v9l-5-3z"/>',
    "landmarks": '<circle cx="6" cy="6" r="2"/><circle cx="18" cy="9" r="2"/>'
                 '<circle cx="10" cy="18" r="2"/>'
                 '<path d="M8 6.6l8 1.8M6.8 7.9l2.4 8.2M16.6 10.5l-5.2 6"/>',
    "angle": '<path d="M4 20h16M4 20L15 5"/>'
             '<path d="M11.5 20a7.5 7.5 0 0 0-2.4-5.5"/>',
    "curve": '<path d="M3 17c3 0 4-10 7-10s3 7 6 7 3-4 5-4"/>'
             '<path d="M3 21h18"/>',
    "model": '<rect x="5" y="5" width="14" height="14" rx="3"/>'
             '<path d="M9.500 9.500h5v5h-5zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3'
             'M2 15h3M19 9h3M19 15h3"/>',
    "folds": '<rect x="3" y="3" width="7" height="7" rx="1.5"/>'
             '<rect x="14" y="3" width="7" height="7" rx="1.5"/>'
             '<rect x="3" y="14" width="7" height="7" rx="1.5"/>'
             '<rect x="14" y="14" width="7" height="7" rx="1.5" '
             'fill="currentColor"/>',
    "check": '<circle cx="12" cy="12" r="9"/>'
             '<path d="M8 12.5l2.800 2.800L16 9.500"/>',
    "people": '<circle cx="9" cy="8" r="3"/>'
              '<path d="M3 20c0-3.300 2.700-6 6-6s6 2.700 6 6"/>'
              '<circle cx="17" cy="9" r="2.300"/>'
              '<path d="M16.500 14.200c2.700.200 4.500 2.300 4.500 5.300"/>',
    "unseen": '<circle cx="12" cy="8" r="3.200" stroke-dasharray="2.200 2.200"/>'
              '<path d="M5 20c0-3.600 3.100-6.300 7-6.300s7 2.700 7 6.300" '
              'stroke-dasharray="2.200 2.200"/>',
    "few": '<path d="M4 7h16M4 12h10M4 17h5"/>',
    "flat": '<rect x="3" y="5" width="18" height="14" rx="2"/>'
            '<path d="M3 15.500l5-4 4 3 3-2 6 4"/>',
    "shield": '<path d="M12 3l7 3v5.500c0 4.300-3 7.700-7 9.500-4-1.800-7-5.200-7-9.500'
              'V6z"/><path d="M9.500 9.500l5 5M14.500 9.500l-5 5"/>',
    "caution": '<path d="M12 4l9 16H3z"/><path d="M12 10v5M12 17.600v.2"/>',
}


def icon(name, size=22):
    return (
        f'<svg class="ov-icon" width="{size}" height="{size}" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        f"{_ICONS[name]}</svg>"
    )


# ------------------------------------------------------------- geometry
def angle_arc(shoulder, elbow, hip, radius):
    """
    SVG path for the arc between the shoulder-to-hip line and the
    shoulder-to-elbow line, and a point on the bisector for the label.
    """
    sx, sy = shoulder
    a_hip = math.atan2(hip[1] - sy, hip[0] - sx)
    a_arm = math.atan2(elbow[1] - sy, elbow[0] - sx)
    cross = ((hip[0] - sx) * (elbow[1] - sy)
             - (hip[1] - sy) * (elbow[0] - sx))
    sweep = 1 if cross > 0 else 0
    start = (sx + radius * math.cos(a_hip), sy + radius * math.sin(a_hip))
    end = (sx + radius * math.cos(a_arm), sy + radius * math.sin(a_arm))
    delta = (a_arm - a_hip) if sweep else (a_hip - a_arm)
    delta %= 2 * math.pi
    middle = a_hip + (delta / 2 if sweep else -delta / 2)
    path = (f"M{start[0]:.1f} {start[1]:.1f} A{radius:.1f} {radius:.1f} 0 "
            f"{1 if delta > math.pi else 0} {sweep} {end[0]:.1f} {end[1]:.1f}")
    return path, middle


def measured_angle(shoulder, elbow, hip):
    """The pipeline's definition, used only to check the drawings."""
    ax, ay = elbow[0] - shoulder[0], elbow[1] - shoulder[1]
    bx, by = hip[0] - shoulder[0], hip[1] - shoulder[1]
    cosine = (ax * bx + ay * by) / (math.hypot(ax, ay) * math.hypot(bx, by))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


# ----------------------------------------------------------- stylesheet
CSS = Template("""
<style>
.block-container { padding-top: 1.1rem; container-type: inline-size;
                   container-name: ovpage; }
/* The page reacts to the width of its own content area, so it also adapts
   when the sidebar takes part of a medium-sized window. */
@container ovpage (max-width: 720px) {
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    [data-testid="stColumn"] { flex: 1 1 100% !important;
                               min-width: 100% !important; }
    .st-key-ov_hero [data-testid="stColumn"] [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 1rem) !important;
        min-width: 200px !important; }
}
.ov-icon { flex: 0 0 auto; }

/* ------------------------------------------------------------- hero */
.st-key-ov_hero {
    position: relative; overflow: hidden; border-radius: 20px;
    border: 1px solid $BORDER; padding: 34px 38px 0 38px;
    background:
        radial-gradient(900px 420px at 82% 38%, rgba(45,212,191,0.10),
                        transparent 62%),
        linear-gradient(135deg, #0c1a33 0%, #091528 55%, #081120 100%);
}
.st-key-ov_hero::before {
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background-image:
        linear-gradient(rgba(143,160,189,0.055) 1px, transparent 1px),
        linear-gradient(90deg, rgba(143,160,189,0.055) 1px, transparent 1px);
    background-size: 44px 44px;
    -webkit-mask-image: linear-gradient(90deg, transparent 30%, #000 100%);
            mask-image: linear-gradient(90deg, transparent 30%, #000 100%);
}
.ov-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
.ov-chip { display: inline-flex; align-items: center; gap: 8px;
           border: 1px solid $BORDER; background: rgba(14,26,48,0.8);
           border-radius: 999px; padding: 5px 13px; font-size: 0.76rem;
           color: $TEXT; letter-spacing: 0.02em; white-space: nowrap; }
.ov-chip i { width: 7px; height: 7px; border-radius: 50%;
             background: $ACCENT; display: inline-block; }
.ov-chip.live { border-color: rgba(45,212,191,0.45); color: $ACCENT; }
.ov-chip.live i { animation: ovPulse 2.4s ease-in-out infinite; }
.ov-chip.sim { border-color: #b7791f; color: #f6c860;
               background: rgba(246,200,96,0.07); }
.ov-chip.sim i { background: #f6c860; }
@keyframes ovPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(45,212,191,0.55); }
    60% { box-shadow: 0 0 0 7px rgba(45,212,191,0); }
}
.ov-title { font-size: clamp(2.2rem, 4.4vw, 3.5rem); font-weight: 700;
            line-height: 1.04; letter-spacing: -0.03em; color: #ffffff;
            margin: 0 0 14px 0; }
.ov-title span { color: $ACCENT; }
.ov-sub { font-size: clamp(1.02rem, 1.5vw, 1.22rem); color: $TEXT;
          font-weight: 500; line-height: 1.35; margin-bottom: 16px;
          max-width: 30ch; }
.ov-lead { color: $MUTED; font-size: 0.97rem; line-height: 1.62;
           max-width: 54ch; margin: 0 0 6px 0; }
.ov-lead b { color: $TEXT; font-weight: 600; }
.ov-herofacts { display: grid; gap: 10px 0;
                grid-template-columns: repeat(4, auto);
                margin: 22px 0 26px 0; border-top: 1px solid $BORDER;
                padding-top: 16px; max-width: 560px; }
.ov-herofacts div { padding: 0 16px; border-left: 1px solid $BORDER; }
.ov-herofacts div:first-child { padding-left: 0; border-left: 0; }
.ov-herofacts b { display: block; font-size: 1.32rem; color: #fff;
                  font-variant-numeric: tabular-nums; line-height: 1.15; }
.ov-herofacts span { font-size: 0.74rem; color: $MUTED;
                     letter-spacing: 0.04em; }

/* call-to-action links inside the hero */
.st-key-ov_cta_primary a, .st-key-ov_cta_secondary a {
    border-radius: 10px; padding: 9px 16px; justify-content: center;
    transition: transform .18s ease, background .18s ease,
                border-color .18s ease;
}
.st-key-ov_cta_primary a { background: $ACCENT; }
.st-key-ov_cta_primary a p, .st-key-ov_cta_primary a span {
    color: #05211d !important; font-weight: 650; }
.st-key-ov_cta_primary a:hover { background: #5eead4;
                                 transform: translateY(-1px); }
.st-key-ov_cta_secondary a { border: 1px solid #2b4170;
                             background: rgba(14,26,48,0.7); }
.st-key-ov_cta_secondary a:hover { border-color: $ACCENT;
                                   background: rgba(45,212,191,0.08);
                                   transform: translateY(-1px); }
.st-key-ov_cta_secondary a p { color: $TEXT; font-weight: 600; }

/* figure */
.ov-stage { position: relative; display: flex; flex-direction: column;
            align-items: center; justify-content: flex-end; height: 100%;
            min-height: 300px; }
.ov-fig { position: relative; width: min(100%, 540px); }
.ov-fig img { display: block; width: 100%; height: auto; }
.ov-fig img.ghost { position: absolute; inset: 0; opacity: 0;
                    animation: ovGhost .7s ease-out forwards; }
.ov-fig img.solid { position: relative;
                    filter: drop-shadow(0 18px 28px rgba(0,0,0,0.45)); }
.ov-fig, .ov-fig img {
    -webkit-mask-image: linear-gradient(#000 86%, transparent 100%);
            mask-image: linear-gradient(#000 86%, transparent 100%); }
.ov-fig svg { position: absolute; inset: 0; width: 100%; height: 100%;
              overflow: visible; }
.ov-fig svg text { paint-order: stroke; stroke: #081120;
                   stroke-linejoin: round; }
.ov-fig .draw { stroke-dasharray: 1600; stroke-dashoffset: 1600;
                animation: ovDraw 1.3s .9s ease-out forwards; }
.ov-fig .fade { opacity: 0; animation: ovFade .6s 1.7s ease-out forwards; }
@keyframes ovGhost { to { opacity: var(--o); } }
@keyframes ovDraw { to { stroke-dashoffset: 0; } }
@keyframes ovFade { to { opacity: 1; } }
.ov-stage-cap { position: absolute; left: 0; bottom: 16px;
                font-size: 0.7rem; color: $MUTED; letter-spacing: 0.03em;
                background: rgba(8,17,32,0.82); border: 1px solid $BORDER;
                border-radius: 8px; padding: 5px 10px; max-width: 190px;
                line-height: 1.35; }

/* --------------------------------------------------- section headings */
.ov-sec { margin: 54px 0 20px 0; }
.ov-eyebrow { display: inline-flex; align-items: center; gap: 10px;
              font-size: 0.74rem; font-weight: 700; letter-spacing: 0.16em;
              text-transform: uppercase; color: $ACCENT; }
.ov-eyebrow::before { content: ""; width: 26px; height: 2px;
                      background: $ACCENT; border-radius: 2px; }
.ov-h2 { font-size: clamp(1.45rem, 2.4vw, 1.9rem); font-weight: 680;
         letter-spacing: -0.02em; color: #fff; margin: 8px 0 6px 0;
         line-height: 1.18; }
.ov-sec p { color: $MUTED; margin: 0; max-width: 76ch; font-size: 0.96rem;
            line-height: 1.6; }

/* ------------------------------------------------- research question */
.ov-rq { display: grid; gap: 18px;
         grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
.ov-quote { position: relative; border-radius: 16px; padding: 30px 30px;
            border: 1px solid rgba(45,212,191,0.32);
            background: linear-gradient(160deg, rgba(45,212,191,0.10),
                                        rgba(14,26,48,0.9) 60%);
            display: flex; flex-direction: column; justify-content: center; }
.ov-quote::before { content: "?"; position: absolute; right: 22px;
                    top: -6px; font-size: 9.5rem; font-weight: 700;
                    line-height: 1; color: rgba(45,212,191,0.09); }
.ov-quote small { color: $ACCENT; font-size: 0.72rem; font-weight: 700;
                  letter-spacing: 0.14em; text-transform: uppercase; }
.ov-quote q { display: block; quotes: none; margin-top: 12px;
              font-size: clamp(1.2rem, 2vw, 1.52rem); line-height: 1.38;
              font-weight: 560; color: #fff; letter-spacing: -0.01em; }
.ov-quote q em { font-style: normal; color: $ACCENT; }
.ov-whys { display: grid; gap: 12px; }
.ov-why { display: flex; gap: 14px; align-items: flex-start;
          background: $CARD; border: 1px solid $BORDER; border-radius: 14px;
          padding: 16px 18px;
          transition: border-color .2s ease, transform .2s ease; }
.ov-why:hover { border-color: #2f4a80; transform: translateX(3px); }
.ov-why .ic { width: 40px; height: 40px; border-radius: 11px;
              display: grid; place-items: center; color: $ACCENT;
              background: rgba(45,212,191,0.10); flex: 0 0 40px; }
.ov-why b { display: block; font-size: 0.97rem; color: $TEXT;
            margin-bottom: 3px; }
.ov-why span { color: $MUTED; font-size: 0.88rem; line-height: 1.55; }

/* ---------------------------------------------------------- dataset */
.ov-data { display: grid; gap: 18px;
           grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
.ov-panel { background: $CARD; border: 1px solid $BORDER;
            border-radius: 16px; padding: 24px 26px; }
.ov-panel .hd { margin: 0 0 14px 0; padding: 0; font-size: 0.76rem;
               font-weight: 600; letter-spacing: 0.1em; color: $MUTED;
               text-transform: uppercase; }
.ov-big { display: flex; align-items: baseline; gap: 14px;
          flex-wrap: wrap; }
.ov-big b { font-size: clamp(3.6rem, 7vw, 5.2rem); font-weight: 700;
            line-height: 0.95; color: #fff; letter-spacing: -0.04em;
            font-variant-numeric: tabular-nums; }
.ov-big span { color: $MUTED; font-size: 1rem; line-height: 1.35; }
.ov-big span strong { color: $TEXT; font-weight: 600; display: block;
                      font-size: 1.08rem; }
.ov-split { display: flex; height: 14px; border-radius: 999px;
            overflow: hidden; margin: 24px 0 10px 0; gap: 3px; }
.ov-split i { display: block; height: 100%; }
.ov-splitkey { display: flex; justify-content: space-between; gap: 12px;
               flex-wrap: wrap; }
.ov-splitkey div b { font-size: 1.5rem; font-variant-numeric: tabular-nums;
                     line-height: 1.1; }
.ov-splitkey div span { display: block; color: $MUTED; font-size: 0.82rem; }
.ov-splitkey div:last-child { text-align: right; }
.ov-facts { display: grid; grid-template-columns: repeat(3, 1fr);
            gap: 0; margin-top: 24px; border-top: 1px solid $BORDER;
            padding-top: 18px; }
.ov-facts div { padding: 0 14px; border-left: 1px solid $BORDER; }
.ov-facts div:first-child { padding-left: 0; border-left: 0; }
.ov-facts b { display: block; font-size: 1.7rem; font-weight: 680;
              color: #fff; line-height: 1.1;
              font-variant-numeric: tabular-nums; }
.ov-facts span { color: $MUTED; font-size: 0.8rem; line-height: 1.35;
                 display: block; margin-top: 3px; }
.ov-units { display: grid; gap: 9px; }
.ov-unitrow { display: grid; grid-template-columns: 30px 1fr auto;
              align-items: center; gap: 12px; }
.ov-unitrow > b { color: $MUTED; font-size: 0.82rem; font-weight: 600; }
.ov-unitrow > small { color: $MUTED; font-size: 0.78rem;
                      font-variant-numeric: tabular-nums;
                      white-space: nowrap; }
.ov-dots { display: flex; flex-wrap: wrap; gap: 5px; }
.ov-dot { position: relative; width: 15px; height: 15px; border-radius: 4px;
          transition: transform .12s ease; cursor: default; }
.ov-dot:hover { transform: scale(1.35); z-index: 5; }
.ov-dot:hover::after {
    content: attr(data-tip); position: absolute; left: 50%; bottom: 150%;
    transform: translateX(-50%) scale(0.74); transform-origin: bottom;
    white-space: nowrap; background: #050c18; color: $TEXT;
    border: 1px solid $BORDER; border-radius: 7px; padding: 5px 10px;
    font-size: 0.86rem; pointer-events: none; z-index: 20; }
.ov-legend { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 16px;
             color: $MUTED; font-size: 0.8rem; }
.ov-legend i { display: inline-block; width: 11px; height: 11px;
               border-radius: 3px; margin-right: 6px;
               vertical-align: -1px; }
.ov-note { color: $MUTED; font-size: 0.8rem; line-height: 1.5;
           margin-top: 12px; }

/* --------------------------------------------------------- pipeline */
.ov-pipewrap { container-type: inline-size; }
.ov-pipe { display: grid; grid-template-columns: repeat(6, 1fr);
           gap: 22px 22px; counter-reset: stage; }
.ov-stg { position: relative; background: $CARD; border: 1px solid $BORDER;
          border-radius: 14px; display: flex; flex-direction: column;
          transition: transform .2s ease, border-color .2s ease,
                      opacity .2s ease, box-shadow .2s ease; }
.ov-pipe:hover .ov-stg { opacity: 0.62; }
.ov-pipe .ov-stg:hover { opacity: 1; transform: translateY(-4px);
                         border-color: rgba(45,212,191,0.6);
                         box-shadow: 0 14px 30px rgba(0,0,0,0.35); }
.ov-stg::after { content: ""; position: absolute; top: 58px; right: -17px;
                 width: 10px; height: 10px; border-top: 2px solid $ACCENT;
                 border-right: 2px solid $ACCENT; transform: rotate(45deg);
                 opacity: 0.75; animation: ovNudge 2.4s ease-in-out infinite; }
.ov-stg:nth-child(2)::after { animation-delay: .15s; }
.ov-stg:nth-child(3)::after { animation-delay: .3s; }
.ov-stg:nth-child(4)::after { animation-delay: .45s; }
.ov-stg:nth-child(5)::after { animation-delay: .6s; }
.ov-stg:last-child::after { display: none; }
@keyframes ovNudge {
    0%, 100% { transform: translateX(0) rotate(45deg); opacity: 0.45; }
    50% { transform: translateX(3px) rotate(45deg); opacity: 1; }
}
.ov-thumb { position: relative; height: 128px; overflow: hidden;
            border-radius: 13px 13px 0 0; background: #060d1a;
            border-bottom: 1px solid $BORDER; display: grid;
            place-items: center; }
.ov-thumb .photo { position: absolute; left: 50%; top: 0; width: 100%;
                   transform: translate(-50%, -4%); }
.ov-thumb .photo img { display: block; width: 100%; height: auto;
                       filter: brightness(1.15); }
.ov-thumb .photo svg { position: absolute; inset: 0; width: 100%;
                       height: 100%; }
.ov-thumb .dim img { filter: brightness(0.62) saturate(0.7); }
.ov-thumb > svg { width: 100%; height: 100%; }
.ov-stgbody { padding: 14px 15px 15px 15px; display: flex;
              flex-direction: column; gap: 6px; flex: 1; }
.ov-stgno { display: flex; align-items: center; gap: 8px; color: $ACCENT;
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em; }
.ov-stg b.t { font-size: 0.98rem; color: #fff; line-height: 1.25; }
.ov-stg p { margin: 0; color: $MUTED; font-size: 0.83rem;
            line-height: 1.5; flex: 1; }
.ov-out { margin-top: 6px; border-top: 1px dashed #24385f;
          padding-top: 9px; font-size: 0.76rem; color: $TEXT;
          line-height: 1.35; }
.ov-out span { color: $MUTED; display: block; font-size: 0.66rem;
               letter-spacing: 0.1em; text-transform: uppercase;
               margin-bottom: 1px; }
.ov-fold { animation: ovFold 8s steps(1) infinite; }
@keyframes ovFold { 0%, 12.4% { fill: $ACCENT; } 12.5%, 100% { fill: #24385f; } }
@container (max-width: 1040px) {
    .ov-pipe { grid-template-columns: repeat(3, 1fr); }
    .ov-stg:nth-child(3n)::after { display: none; }
}
@container (max-width: 620px) {
    .ov-pipe { grid-template-columns: 1fr; gap: 26px; }
    .ov-stg::after, .ov-stg:nth-child(3n)::after {
        display: block; top: auto; bottom: -19px; right: 50%;
        transform: rotate(135deg); animation: none; }
    .ov-stg:last-child::after { display: none; }
    .ov-thumb { height: 190px; }
    .ov-thumb .photo { width: min(100%, 330px); }
}

/* ------------------------------------------------- movement analysis */
.ov-film { display: grid; grid-template-columns: repeat(4, 1fr);
           gap: 14px; }
.ov-frame { position: relative; border-radius: 14px; overflow: hidden;
            border: 1px solid $BORDER; background: #060d1a;
            transition: border-color .2s ease, transform .2s ease; }
.ov-frame:hover { border-color: rgba(45,212,191,0.6);
                  transform: translateY(-3px); }
.ov-frame img { display: block; width: 100%; height: auto;
                filter: brightness(1.12) contrast(1.04); }
.ov-frame svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.ov-frame .tagrow { position: absolute; left: 10px; top: 10px;
                    display: flex; gap: 6px; align-items: center; }
.ov-frame .n { width: 22px; height: 22px; border-radius: 50%;
               background: $ACCENT; color: #05211d; font-weight: 700;
               font-size: 0.76rem; display: grid; place-items: center; }
.ov-frame .ph { background: rgba(5,12,24,0.82); border: 1px solid $BORDER;
                border-radius: 999px; padding: 2px 10px; font-size: 0.74rem;
                color: $TEXT; }
.ov-frame .val { position: absolute; left: 0; right: 0; bottom: 0;
                 padding: 26px 12px 10px 12px; display: flex;
                 justify-content: space-between; align-items: baseline;
                 background: linear-gradient(transparent, rgba(5,12,24,0.92)); }
.ov-frame .val b { font-size: 1.35rem; color: #fff;
                   font-variant-numeric: tabular-nums; }
.ov-frame .val span { font-size: 0.76rem; color: $MUTED;
                      font-variant-numeric: tabular-nums; }
.ov-keyline { display: flex; flex-wrap: wrap; gap: 18px; margin: 14px 0 4px;
              font-size: 0.8rem; color: $MUTED; align-items: center; }
.ov-keyline i { display: inline-block; vertical-align: middle;
                margin-right: 7px; }
.ov-featgrid { display: grid; gap: 0 22px;
                grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); }
.ov-feat { display: flex; justify-content: space-between; gap: 10px;
           align-items: baseline; padding: 10px 0;
           border-bottom: 1px solid $BORDER; }
.ov-feat span { color: $MUTED; font-size: 0.84rem; }
.ov-feat b { color: #fff; font-size: 1.02rem; white-space: nowrap;
             font-variant-numeric: tabular-nums; }
.ov-feat b small { color: $MUTED; font-weight: 500; font-size: 0.74rem;
                   margin-left: 3px; }
@container ovpage (max-width: 720px) {
    .ov-film { grid-template-columns: repeat(2, 1fr); }
}

/* --------------------------------------------------------- findings */
.ov-best { display: grid; gap: 0; border-radius: 16px; overflow: hidden;
           border: 1px solid $BORDER; background: $CARD;
           grid-template-columns: minmax(260px, 1.05fr) 2fr; }
.ov-best .who { padding: 24px 26px;
                background: linear-gradient(160deg, rgba(45,212,191,0.10),
                                            transparent 70%);
                border-right: 1px solid $BORDER; }
.ov-best .who small { color: $ACCENT; font-size: 0.72rem; font-weight: 700;
                      letter-spacing: 0.14em; text-transform: uppercase; }
.ov-best .who b { display: block; color: #fff; font-size: 1.3rem;
                  line-height: 1.25; margin: 8px 0 12px 0; }
.ov-pill { display: inline-block; border: 1px solid #2b4170;
           border-radius: 999px; padding: 3px 11px; font-size: 0.78rem;
           color: $TEXT; margin: 0 6px 6px 0; }
.ov-best .who p { margin: 10px 0 0 0; color: $MUTED; font-size: 0.82rem;
                  line-height: 1.5; }
.ov-metrics { display: grid; overflow: hidden;
               grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); }
.ov-metric { padding: 24px 16px 20px 18px;
             box-shadow: -1px -1px 0 $BORDER;
             display: flex; flex-direction: column;
             justify-content: space-between; gap: 14px; }
.ov-metric span { color: $MUTED; font-size: 0.8rem; line-height: 1.3; }
.ov-metric b { font-size: clamp(1.5rem, 2.3vw, 2rem); color: #fff;
               font-weight: 680; font-variant-numeric: tabular-nums;
               line-height: 1; }
.ov-meter { position: relative; height: 6px; border-radius: 999px;
            background: #17264a; }
.ov-meter i { position: absolute; left: 0; top: 0; bottom: 0;
              border-radius: 999px; background: $SERIES; width: 0;
              animation: ovGrow 1s .2s ease-out forwards; }
.ov-meter u { position: absolute; top: -4px; bottom: -4px; left: 50%;
              width: 2px; background: $TEXT; opacity: 0.75; }
@keyframes ovGrow { to { width: var(--w); } }
.ov-metricnote { grid-column: 1 / -1; border-top: 1px solid $BORDER;
                 padding: 10px 18px; color: $MUTED; font-size: 0.78rem; }
.ov-metricnote u { display: inline-block; width: 2px; height: 12px;
                   background: $TEXT; opacity: 0.75; margin: 0 7px 0 0;
                   vertical-align: -2px; }
@container ovpage (max-width: 860px) {
    .ov-best { grid-template-columns: 1fr; }
    .ov-best .who { border-right: 0; border-bottom: 1px solid $BORDER; }
}
.ov-takes { display: grid; gap: 14px; margin-top: 4px;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); }
.ov-take { background: $CARD; border: 1px solid $BORDER;
           border-radius: 14px; padding: 18px 20px;
           border-top: 3px solid $ACCENT; }
.ov-take b.k { display: block; font-size: 2rem; color: #fff;
               line-height: 1; font-variant-numeric: tabular-nums;
               letter-spacing: -0.02em; }
.ov-take b.k small { font-size: 0.95rem; color: $MUTED; font-weight: 500;
                     margin-left: 6px; letter-spacing: 0; }
.ov-take .tt { margin: 10px 0 5px 0; padding: 0; font-size: 0.96rem;
              color: $TEXT; font-weight: 600; }
.ov-take p { margin: 0; color: $MUTED; font-size: 0.86rem;
             line-height: 1.55; }
.ov-caution { display: flex; gap: 14px; align-items: flex-start;
              margin-top: 16px; border-radius: 14px; padding: 16px 20px;
              border: 1px solid #3a4a6b; background: rgba(143,160,189,0.07); }
.ov-caution .ic { color: $TEXT; flex: 0 0 auto; margin-top: 1px; }
.ov-caution b { color: $TEXT; display: block; margin-bottom: 3px;
                font-size: 0.95rem; }
.ov-caution span { color: $MUTED; font-size: 0.88rem; line-height: 1.58; }

/* ------------------------------------------------------ explore cards */
div[class*="st-key-ov_nav_"] {
    position: relative; overflow: hidden; padding: 0 !important;
    background: $CARD; border: 1px solid $BORDER !important;
    border-radius: 16px !important; gap: 0 !important; height: 100%;
    transition: transform .2s ease, border-color .2s ease,
                box-shadow .2s ease; }
div[class*="st-key-ov_nav_"]:hover {
    transform: translateY(-4px); border-color: rgba(45,212,191,0.6) !important;
    box-shadow: 0 16px 34px rgba(0,0,0,0.38); }
.ov-prev { position: relative; aspect-ratio: 16 / 9; overflow: hidden;
           background: #060d1a; border-bottom: 1px solid $BORDER; }
.ov-prev img { display: block; width: 100%; height: 100%;
               object-fit: cover; object-position: top left;
               transition: transform .5s ease; }
div[class*="st-key-ov_nav_"]:hover .ov-prev img { transform: scale(1.04); }
.ov-prev::after { content: ""; position: absolute; inset: 0;
                  background: linear-gradient(transparent 55%,
                                              rgba(14,26,48,0.95)); }
.ov-prev .ov-chip { position: absolute; left: 12px; top: 12px; z-index: 2;
                    font-size: 0.68rem; padding: 3px 10px; }
.ov-navtext { padding: 14px 18px 22px 18px; }
.ov-navtext b { display: block; font-size: 1.06rem; color: #fff;
                margin-bottom: 4px; }
.ov-navtext p { margin: 0; color: $MUTED; font-size: 0.86rem;
                line-height: 1.52; min-height: 4.5em; }
div[class*="st-key-ov_nav_"] [data-testid="stPageLink"] {
    padding: 0 10px 12px 10px; }
div[class*="st-key-ov_nav_"] [data-testid="stPageLink"] a::after {
    content: ""; position: absolute; inset: 0; z-index: 3; }
div[class*="st-key-ov_nav_"] [data-testid="stPageLink"] a {
    background: transparent !important; }
div[class*="st-key-ov_nav_"] [data-testid="stPageLink"] a p,
div[class*="st-key-ov_nav_"] [data-testid="stPageLink"] a span {
    color: $ACCENT !important; font-weight: 600; }
div[class*="st-key-ov_nav_"] * { position: static; }
div[class*="st-key-ov_nav_"] .ov-prev { position: relative; }
div[class*="st-key-ov_nav_"] .ov-prev .ov-chip,
div[class*="st-key-ov_nav_"] .ov-prev::after { position: absolute; }

/* ------------------------------------------------------ limitations */
.ov-limits { border-radius: 16px; border: 1px solid $BORDER;
             background:
                 repeating-linear-gradient(135deg, rgba(143,160,189,0.035) 0 12px,
                                           transparent 12px 24px), $CARD2;
             padding: 8px 10px; display: grid;
             grid-template-columns: repeat(5, 1fr); }
@container ovpage (max-width: 980px) {
    .ov-limits { grid-template-columns: repeat(2, 1fr); }
    .ov-limit:nth-child(odd) { border-left: 0; }
    .ov-limit:nth-child(n+3) { border-top: 1px solid $BORDER; }
}
.ov-limit { padding: 18px 18px; border-left: 1px solid $BORDER; }
.ov-limit:first-child { border-left: 0; }
.ov-limit .ic { color: $MUTED; margin-bottom: 10px; }
.ov-limit b { display: block; color: $TEXT; font-size: 0.95rem;
              margin-bottom: 5px; line-height: 1.3; }
.ov-limit span { color: $MUTED; font-size: 0.84rem; line-height: 1.55; }
.ov-foot { margin-top: 26px; padding-top: 16px;
           border-top: 1px solid $BORDER; color: $MUTED;
           font-size: 0.8rem; line-height: 1.55; }

@container ovpage (max-width: 720px) {
    .st-key-ov_hero { padding: 24px 20px 0 20px; }
    .ov-herofacts { grid-template-columns: repeat(2, auto); }
    .ov-herofacts div:nth-child(odd) { padding-left: 0; border-left: 0; }
    .ov-chip { white-space: normal; border-radius: 14px; }
    .ov-fig { width: min(100%, 420px); }
    .ov-stage { min-height: 0; }
    .ov-frame .val { flex-wrap: wrap; }
    .ov-navtext p { min-height: 0; }
    .ov-limits { grid-template-columns: 1fr; }
    .ov-limit { border-left: 0; border-top: 1px solid $BORDER; }
    .ov-limit:first-child { border-top: 0; }
    .ov-facts b { font-size: 1.35rem; }
    .ov-stage-cap { position: static; margin: 0 0 14px 0; max-width: none; }
}
@media (prefers-reduced-motion: reduce) {
    .ov-fig img.ghost { animation: none; opacity: var(--o); }
    .ov-fig .draw { animation: none; stroke-dashoffset: 0; }
    .ov-fig .fade { animation: none; opacity: 1; }
    .ov-meter i { animation: none; width: var(--w); }
    .ov-chip.live i, .ov-stg::after, .ov-fold { animation: none; }
}
</style>
""").substitute(
    ACCENT=style.ACCENT, BORDER=style.BORDER, TEXT=style.TEXT,
    MUTED=style.MUTED, CARD=style.CARD, CARD2=style.CARD_2,
    SERIES=style.SERIES_B,
)


def section(number, eyebrow, title, lead=None):
    html(
        f'<div class="ov-sec"><span class="ov-eyebrow">{number:02d} · '
        f'{eyebrow}</span><div class="ov-h2">{title}</div>'
        + (f"<p>{lead}</p>" if lead else "") + "</div>"
    )


# ----------------------------------------------------------------- hero
def hero_text(facts):
    """facts: list of (value, label) read from the data."""
    fact_markup = "".join(f"<div><b>{value}</b><span>{label}</span></div>"
                          for value, label in facts)
    return f"""
    <div class="ov-chips">
      <span class="ov-chip live"><i></i>Interactive research platform</span>
      <span class="ov-chip">REHAB24-6 · arm abduction</span>
    </div>
    <div class="ov-title">Human Movement <span>Analysis</span></div>
    <div class="ov-sub">Understanding Movement Patterns Through Computer
      Vision and Machine Learning</div>
    <p class="ov-lead">A study of recorded <b>arm-abduction</b> repetitions.
      Body landmarks are located in every video frame, turned into an
      arm-angle curve and summarised as movement features. Machine-learning
      models are then tested on one question: can they tell a correct
      repetition from an incorrect one <b>for a person they have never
      seen</b>?</p>
    <div class="ov-herofacts">{fact_markup}</div>
    """


def hero_figure():
    """The 3D simulation figure with the angle construction drawn on it."""
    meta = asset_json("hero.json")
    solid = image_uri("hero_figure.webp")
    if not meta or not solid:
        return ('<div class="ov-stage"><div class="ov-stage-cap">The hero '
                "illustration has not been built. Run "
                "app/tools/build_overview_assets.py.</div></div>")

    width, height = meta["width"], meta["height"]
    opacity = {15: 0.16, 40: 0.2, 65: 0.26, 90: 0.34}
    ghosts = ""
    for order, angle in enumerate(meta["ghosts"]):
        uri = image_uri(f"hero_ghost_{angle}.webp")
        if uri:
            ghosts += (
                f'<img class="ghost" alt="" src="{uri}" style="--o:'
                f'{opacity.get(angle, 0.2)};animation-delay:{0.15 + order * 0.16:.2f}s">'
            )

    joints = meta["joints"][str(meta["solid"])]
    s, e, h = joints["shoulder"], joints["elbow"], joints["hip"]
    reach = math.hypot(e[0] - s[0], e[1] - s[1])
    arc, middle = angle_arc(s, e, h, reach * 0.62)
    label_r = reach * 0.62 + 46
    lx = s[0] + label_r * math.cos(middle)
    ly = s[1] + label_r * math.sin(middle)
    unit = width / 100          # keeps text the same size as the figure scales
    shown = round(measured_angle(s, e, h))

    def marker(point, name, dx, dy, anchor):
        return (
            f'<circle cx="{point[0]}" cy="{point[1]}" r="{unit * 1.5:.1f}" '
            f'fill="#081120" stroke="{style.ACCENT}" '
            f'stroke-width="{unit * 0.55:.1f}"/>'
            f'<text x="{point[0] + dx * unit:.1f}" '
            f'y="{point[1] + dy * unit:.1f}" text-anchor="{anchor}" '
            f'font-size="{unit * 2.9:.1f}" font-weight="600" fill="#ffffff" '
            f'stroke-width="{unit * 0.9:.1f}" '
            f'letter-spacing="0.6">{name}</text>'
        )

    overlay = f"""
    <svg viewBox="0 0 {width} {height}" role="img"
         aria-label="Figure raising one arm; the angle between the upper arm
         and the shoulder-to-hip line is marked.">
      <line class="fade" x1="{s[0]}" y1="{s[1]}" x2="{h[0]}" y2="{h[1]}"
            stroke="{style.TEXT}" stroke-width="{unit * 0.5:.1f}"
            stroke-dasharray="{unit * 1.6:.1f} {unit * 1.6:.1f}"
            opacity="0.75"/>
      <line class="fade" x1="{s[0]}" y1="{s[1]}" x2="{e[0]}" y2="{e[1]}"
            stroke="{style.ACCENT}" stroke-width="{unit * 0.7:.1f}"
            stroke-linecap="round"/>
      <path class="draw" d="{arc}" fill="none" stroke="{style.ACCENT}"
            stroke-width="{unit * 0.7:.1f}" stroke-linecap="round"/>
      <g class="fade">
        {marker(s, "SHOULDER", 2.6, -3.0, "start")}
        {marker(e, "ELBOW", -1, -4.2, "end")}
        {marker(h, "HIP", 3.2, 1.0, "start")}
        <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end"
              font-size="{unit * 5.2:.1f}" font-weight="700"
              stroke-width="{unit * 1.1:.1f}" fill="#ffffff">{shown}°</text>
        <text x="{lx:.1f}" y="{ly + unit * 3.6:.1f}" text-anchor="end"
              font-size="{unit * 2.7:.1f}" fill="{style.MUTED}"
              stroke-width="{unit * 0.9:.1f}"
              letter-spacing="0.5">ARM ANGLE</text>
      </g>
    </svg>
    """
    return f"""
    <div class="ov-stage">
      <div class="ov-fig">{ghosts}<img class="solid" src="{solid}"
        alt="3D figure raising the right arm sideways">{overlay}</div>
      <div class="ov-stage-cap">Illustration: the generic 3D figure from the
        Visual Simulation. Not a participant and not recorded data.</div>
    </div>
    """


# ---------------------------------------------------- research question
def research_question(spread_low, spread_high, participants):
    whys = [
        ("check", "Why correctness matters",
         "Whether a repetition was performed as intended is normally judged "
         "by a person watching. Recognising it from ordinary video is a "
         "first step towards automatic feedback, and it is still an open "
         "research problem."),
        ("people", "Why people differ",
         f"Body proportions, resting posture, speed and range vary from "
         f"person to person. In this dataset the mean raising duration alone "
         f"ranges from {spread_low:.2f} s to {spread_high:.2f} s across the "
         f"{participants} participants."),
        ("unseen", "Why unseen participants are hard",
         "A model can look accurate by recognising <i>who</i> is moving "
         "instead of <i>how</i>. Testing on a person left out of training "
         "removes that shortcut, so every headline result here uses "
         "Leave-One-Participant-Out evaluation."),
    ]
    rows = "".join(
        f'<div class="ov-why"><div class="ic">{icon(name)}</div><div>'
        f"<b>{title}</b><span>{text}</span></div></div>"
        for name, title, text in whys
    )
    return f"""
    <div class="ov-rq">
      <div class="ov-quote"><small>The central question</small>
        <q>Can video-derived movement characteristics distinguish correctly
        from incorrectly performed arm-abduction repetitions, particularly
        for <em>unseen participants</em>?</q></div>
      <div class="ov-whys">{rows}</div>
    </div>
    """


# -------------------------------------------------------------- dataset
def dataset(features, frame_records, feature_count):
    total = len(features)
    correct = int((features["correctness"] == 1).sum())
    incorrect = total - correct
    participants = features["person_id"].nunique()

    rows = ""
    for person, group in features.groupby("person_id"):
        group = group.sort_values(["video_id", "repetition_number"])
        dots = ""
        for record in group.itertuples():
            is_correct = int(record.correctness) == 1
            colour = style.CORRECT if is_correct else style.INCORRECT
            name = "correct" if is_correct else "incorrect"
            dots += (
                f'<i class="ov-dot" style="background:{colour}" '
                f'data-tip="P{person} · repetition '
                f'{int(record.repetition_number)} · {name}"></i>'
            )
        n_correct = int((group["correctness"] == 1).sum())
        rows += (
            f'<div class="ov-unitrow"><b>P{person}</b>'
            f'<div class="ov-dots">{dots}</div>'
            f"<small>{n_correct} / {len(group) - n_correct}</small></div>"
        )

    return f"""
    <div class="ov-data">
      <div class="ov-panel">
        <div class="hd">Repetitions and labels</div>
        <div class="ov-big"><b>{total}</b><span><strong>recorded
          repetitions</strong>of right-arm abduction, each labelled by the
          dataset's annotators</span></div>
        <div class="ov-split">
          <i style="width:{correct / total * 100:.2f}%;
                    background:{style.CORRECT}"></i>
          <i style="flex:1;background:{style.INCORRECT}"></i>
        </div>
        <div class="ov-splitkey">
          <div><b style="color:{style.CORRECT}">{correct}</b>
            <span>correct · {correct / total * 100:.1f}%</span></div>
          <div><b style="color:{style.INCORRECT}">{incorrect}</b>
            <span>incorrect · {incorrect / total * 100:.1f}%</span></div>
        </div>
        <div class="ov-facts">
          <div><b>{participants}</b><span>participants</span></div>
          <div><b>{frame_records:,}</b><span>frame-angle records</span></div>
          <div><b>{feature_count}</b><span>movement features per
            repetition</span></div>
        </div>
      </div>
      <div class="ov-panel">
        <div class="hd">Every repetition, by participant</div>
        <div class="ov-units">{rows}</div>
        <div class="ov-legend">
          <span><i style="background:{style.CORRECT}"></i>Correct</span>
          <span><i style="background:{style.INCORRECT}"></i>Incorrect</span>
          <span>One square = one repetition, in recording order. Right-hand
            numbers: correct / incorrect.</span>
        </div>
        <div class="ov-note">Each participant contributes only
          {features.groupby("person_id").size().min()}–{features.groupby("person_id").size().max()}
          repetitions. Participant numbers are the dataset's own; there is
          no participant 6 in this selection.</div>
      </div>
    </div>
    """


# ------------------------------------------------------------- pipeline
def _photo(frame, overlay="", dim=False):
    uri = image_uri("movement_frame_2.jpg")
    if not uri:
        return ""
    return (f'<div class="photo{" dim" if dim else ""}"><img alt="" '
            f'src="{uri}">{overlay}</div>')


def _pose_overlay(frame, three_only=False, arc=True, scale=1.0):
    """Landmarks of one real frame as an SVG the same shape as the image."""
    width, height = 1000 * frame["aspect"], 1000
    points = {int(k): (v[0] * width, v[1] * height)
              for k, v in frame["landmarks"].items()}
    s, e, h = (points[RIGHT_SHOULDER], points[RIGHT_ELBOW],
               points[RIGHT_HIP])
    parts = [f'<svg viewBox="0 0 {width:.0f} {height}" '
             'preserveAspectRatio="none">']
    if not three_only:
        for a, b in SKELETON:
            if a in points and b in points:
                parts.append(
                    f'<line x1="{points[a][0]:.1f}" y1="{points[a][1]:.1f}" '
                    f'x2="{points[b][0]:.1f}" y2="{points[b][1]:.1f}" '
                    f'stroke="{style.ACCENT}" stroke-width="{4 * scale}" '
                    'opacity="0.85"/>')
        for number, (x, y) in points.items():
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" '
                         f'r="{(6 if number > 10 else 3.5) * scale}" '
                         'fill="#ffffff"/>')
    else:
        parts.append(
            f'<line x1="{s[0]:.1f}" y1="{s[1]:.1f}" x2="{h[0]:.1f}" '
            f'y2="{h[1]:.1f}" stroke="#ffffff" stroke-width="{4 * scale}" '
            f'stroke-dasharray="{12 * scale} {10 * scale}" opacity="0.9"/>'
            f'<line x1="{s[0]:.1f}" y1="{s[1]:.1f}" x2="{e[0]:.1f}" '
            f'y2="{e[1]:.1f}" stroke="{style.ACCENT}" '
            f'stroke-width="{6 * scale}" stroke-linecap="round"/>')
        if arc:
            reach = math.hypot(e[0] - s[0], e[1] - s[1])
            path, _ = angle_arc(s, e, h, reach * 0.55)
            parts.append(f'<path d="{path}" fill="none" '
                         f'stroke="{style.ACCENT}" '
                         f'stroke-width="{4 * scale}" opacity="0.9"/>')
        for point, fill in ((h, "#ffffff"), (e, "#ffffff"),
                            (s, style.ACCENT)):
            parts.append(
                f'<circle cx="{point[0]:.1f}" cy="{point[1]:.1f}" '
                f'r="{10 * scale}" fill="{fill}" stroke="#081120" '
                f'stroke-width="{3 * scale}"/>')
    parts.append("</svg>")
    return "".join(parts)


def _sparkline(values, peak_index):
    """The real angle curve of the example repetition, as a small SVG."""
    low, high = min(values), max(values)
    count = len(values) - 1
    xy = [(8 + 184 * i / count, 86 - 68 * (v - low) / (high - low))
          for i, v in enumerate(values)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    px, py = xy[peak_index]
    return (
        '<svg viewBox="0 0 200 100" preserveAspectRatio="none">'
        f'<polygon points="8,92 {line} 192,92" fill="rgba(96,165,250,0.13)"/>'
        f'<polyline points="{line}" fill="none" stroke="{style.ANGLE}" '
        'stroke-width="2.2" vector-effect="non-scaling-stroke"/>'
        f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="92" '
        f'stroke="{style.MUTED}" stroke-width="1" stroke-dasharray="3 3" '
        'vector-effect="non-scaling-stroke"/>'
        "</svg>"
    )


def _models_glyph():
    rows = ""
    for index, name in enumerate(("Logistic Regression", "Random Forest",
                                  "SVM")):
        y = 12 + index * 27
        rows += (
            f'<rect x="30" y="{y}" width="112" height="22" rx="11" '
            f'fill="#13233f" stroke="#2b4170"/>'
            f'<text x="86" y="{y + 15}" text-anchor="middle" font-size="11.5" '
            f'fill="{style.TEXT}">{name}</text>'
        )
    return (
        '<svg viewBox="0 0 172 100" preserveAspectRatio="xMidYMid meet">'
        f"{rows}"
        f'<circle cx="12" cy="38" r="5" fill="{style.ANGLE}"/>'
        f'<circle cx="12" cy="62" r="5" fill="{style.ANGLE}"/>'
        '<path d="M20 50h7" stroke="#3a5385" stroke-width="1.5"/>'
        '<path d="M145 50h7" stroke="#3a5385" stroke-width="1.5"/>'
        f'<rect x="155" y="28" width="13" height="13" rx="4" '
        f'fill="{style.CORRECT}"/>'
        f'<rect x="155" y="59" width="13" height="13" rx="4" '
        f'fill="{style.INCORRECT}"/>'
        "</svg>"
    )


def _folds_glyph(participant_ids):
    cells = ""
    count = len(participant_ids)
    step = 164 / count
    for index, person in enumerate(participant_ids):
        x = 8 + index * step
        cells += (
            f'<rect class="ov-fold" x="{x:.1f}" y="24" '
            f'width="{step - 4:.1f}" height="34" rx="5" fill="#24385f" '
            f'style="animation-delay:{index}s"/>'
            f'<text x="{x + (step - 4) / 2:.1f}" y="76" text-anchor="middle" '
            f'font-size="10.5" fill="{style.MUTED}">P{person}</text>'
        )
    return (
        '<svg viewBox="0 0 172 100" preserveAspectRatio="xMidYMid meet">'
        f"{cells}</svg>"
    )


def pipeline(frame, curve, peak_index, counts):
    """
    counts: dict with repetitions, frame_records, features, configurations,
    participants, participant_ids — all read from the data by the page.
    """
    stages = [
        ("video", "Video input",
         '<div class="ov-thumb">' + _photo(frame) + "</div>",
         "Front-view recordings from the public REHAB24-6 dataset "
         "(camera 17, 30 frames per second). Each repetition is cut out "
         "using the dataset's annotated start and end frames.",
         f"{counts['repetitions']} repetition clips"),
        ("landmarks", "Pose estimation",
         '<div class="ov-thumb">'
         + _photo(frame, _pose_overlay(frame), dim=True) + "</div>",
         "MediaPipe Pose locates 33 body landmarks in every frame of every "
         "repetition.",
         f"Landmarks for {counts['frame_records']:,} frames"),
        ("angle", "Arm angle calculation",
         '<div class="ov-thumb">'
         + _photo(frame, _pose_overlay(frame, three_only=True), dim=True)
         + "</div>",
         "The angle between the shoulder-to-elbow line and the "
         "shoulder-to-hip line, measured in the image plane.",
         "One 2D angle per frame"),
        ("curve", "Movement feature extraction",
         '<div class="ov-thumb">' + _sparkline(curve, peak_index) + "</div>",
         "The angle curve is smoothed, split at its peak into raising and "
         "lowering, and summarised by angle range, durations, speeds and "
         "acceleration.",
         f"{counts['features']} features per repetition"),
        ("model", "Machine learning classification",
         '<div class="ov-thumb">' + _models_glyph() + "</div>",
         "Logistic Regression, Random Forest and SVM, each trained on all "
         "eight features and on a reduced set of two.",
         f"{counts['configurations']} model configurations"),
        ("folds", "Participant-wise evaluation",
         '<div class="ov-thumb">'
         + _folds_glyph(counts["participant_ids"]) + "</div>",
         f"Leave-One-Participant-Out: train on {counts['participants'] - 1} "
         "people, test on the one left out (highlighted), and repeat for "
         "every person.",
         f"{counts['participants']} folds, scored pooled and per person"),
    ]
    cards = ""
    for number, (icon_name, title, visual, text, output) in enumerate(
            stages, start=1):
        cards += f"""
        <div class="ov-stg">{visual}
          <div class="ov-stgbody">
            <div class="ov-stgno">{icon(icon_name, 17)} STAGE {number}</div>
            <b class="t">{title}</b>
            <p>{text}</p>
            <div class="ov-out"><span>Passes on</span>{output}</div>
          </div>
        </div>"""
    return f'<div class="ov-pipewrap"><div class="ov-pipe">{cards}</div></div>'


# ---------------------------------------------------- movement analysis
def filmstrip(frames, rows):
    """
    frames: entries of movement.json. rows: matching rows of the frame-angle
    table (time and angle shown are the stored values for that frame).
    """
    cells = ""
    for index, (frame, row) in enumerate(zip(frames, rows)):
        uri = image_uri(f"movement_frame_{index}.jpg")
        if not uri:
            continue
        cells += f"""
        <div class="ov-frame">
          <img alt="Recorded video frame, {frame['phase'].lower()}"
               src="{uri}">
          {_pose_overlay(frame, three_only=True, arc=row['angle'] > 25)}
          <div class="tagrow"><span class="n">{index + 1}</span>
            <span class="ph">{frame['phase']}</span></div>
          <div class="val"><b>{row['angle']:.0f}°</b>
            <span>{row['time']:.2f} s · frame {frame['frame_number']}</span>
          </div>
        </div>"""
    key = f"""
    <div class="ov-keyline">
      <span><i style="width:11px;height:11px;border-radius:50%;
        background:{style.ACCENT}"></i>Shoulder</span>
      <span><i style="width:11px;height:11px;border-radius:50%;
        background:#fff"></i>Elbow and hip</span>
      <span><i style="width:20px;height:3px;background:{style.ACCENT}"></i>
        Upper arm</span>
      <span><i style="width:20px;height:0;border-top:2px dashed #fff"></i>
        Shoulder-to-hip reference</span>
      <span>Landmark positions are the stored MediaPipe output for each
        frame.</span>
    </div>"""
    return f'<div class="ov-film">{cells}</div>{key}'


def feature_list(items):
    """items: (label, value text, unit)."""
    rows = "".join(
        f'<div class="ov-feat"><span>{label}</span><b>{value}'
        f"<small>{unit}</small></b></div>"
        for label, value, unit in items
    )
    return f'<div class="ov-featgrid">{rows}</div>'


# ------------------------------------------------------------- findings
def best_configuration(metrics, majority):
    """metrics: list of (label, value 0..1)."""
    cells = "".join(
        f'<div class="ov-metric"><span>{label}</span><b>'
        f"{value * 100:.1f}%</b>"
        f'<div class="ov-meter"><i style="--w:{value * 100:.1f}%"></i><u></u>'
        "</div></div>"
        for label, value in metrics
    )
    return f"""
    <div class="ov-best">
      <div class="who"><small>Best of six baseline configurations</small>
        <b>Logistic Regression with two features</b>
        <span class="ov-pill">Raising duration</span>
        <span class="ov-pill">Minimum arm angle</span>
        <p>Pooled Leave-One-Participant-Out results: every repetition is
          predicted by a model that never saw that participant.</p></div>
      <div class="ov-metrics">{cells}
        <div class="ov-metricnote"><u></u>The white mark is 50%. Labelling
          every repetition “correct” would already give
          {majority * 100:.1f}% accuracy, which is higher than this
          model's accuracy.</div>
      </div>
    </div>
    """


def takeaways(items):
    """items: (big value, unit text, title, body)."""
    cards = "".join(
        f'<div class="ov-take"><b class="k">{value}<small>{unit}</small></b>'
        f'<div class="tt">{title}</div><p>{body}</p></div>'
        for value, unit, title, body in items
    )
    return f'<div class="ov-takes">{cards}</div>'


def caution(title, body):
    return (f'<div class="ov-caution"><div class="ic">{icon("caution", 24)}'
            f"</div><div><b>{title}</b><span>{body}</span></div></div>")


# -------------------------------------------------------------- explore
def nav_preview(slug, title, text, chip=None):
    uri = image_uri(f"preview_{slug}.jpg")
    picture = f'<img alt="Preview of the {title} page" src="{uri}">' if uri \
        else ""
    chip = chip or ""
    return (f'<div class="ov-prev">{chip}{picture}</div>'
            f'<div class="ov-navtext"><b>{title}</b><p>{text}</p></div>')


# ---------------------------------------------------------- limitations
def limitations(items):
    """items: (icon name, title, body)."""
    cells = "".join(
        f'<div class="ov-limit"><div class="ic">{icon(name, 26)}</div>'
        f"<b>{title}</b><span>{body}</span></div>"
        for name, title, body in items
    )
    return f'<div class="ov-limits">{cells}</div>'
