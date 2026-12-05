"""
Build the images used by the Overview page.

Everything is written to app/assets/overview/. Nothing in data/ or src/ is
changed; the raw video and the processed CSV files are only read.

Three groups of images:

  hero        the project's own 3D simulation figure (CC0, see
              export_simulation_model.py) with the arm at 120 degrees, plus
              faint copies of the arm at lower angles. Illustration only.
              Input: .tools/overview/renders/ (made by
              .tools/logo/render_figures.py inside Blender).

  movement    four frames of one real recorded repetition, cropped to the
              person, with the stored MediaPipe landmark positions and the
              stored arm angle for each frame saved next to them in
              movement.json. The page draws the landmarks from that file.

  previews    cropped screenshots of the other pages, used as navigation
              previews. Input: .tools/overview/shots/<page>.png, a
              1440 x 1300 screenshot of each page of the running app.

Run from the project root:  python app/tools/build_overview_assets.py
Groups whose inputs are missing are skipped with a message.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "app" / "assets" / "overview"
PROCESSED = ROOT / "data" / "processed"
RENDERS = ROOT / ".tools" / "overview" / "renders"
SHOTS = ROOT / ".tools" / "overview" / "shots"

# The real repetition shown on the page (labelled correct in the dataset).
VIDEO_ID, REPETITION = "PM_012", 1
RAW_VIDEO = ROOT / "data" / "raw" / "selected_videos" / \
    f"{VIDEO_ID}-Camera17-30fps.mp4"

HERO_SOLID = 120
HERO_GHOSTS = (15, 40, 65, 90)

# page -> first row of the screenshot (1440 px wide) to show in the preview
PREVIEW_PAGES = {"movement_explorer": 240, "visual_simulation": 300,
                 "feature_analysis": 330, "model_laboratory": 230,
                 "participant_analysis": 640, "research_insights": 150}
PREVIEW_COLUMNS = (318, 1412)     # the page content, without the sidebar


def build_hero():
    if not (RENDERS / f"fig_dark_{HERO_SOLID}.png").exists():
        print("hero: renders not found, skipped")
        return
    joints = json.loads((RENDERS / "joints.json").read_text())
    width, height = joints["w"], joints["h"]
    read = lambda a: cv2.imread(str(RENDERS / f"fig_dark_{a}.png"),
                                cv2.IMREAD_UNCHANGED)
    solid = read(HERO_SOLID)
    ghosts = {a: read(a) for a in HERO_GHOSTS}

    # Crop: all poses left to right, from above the head to mid-thigh.
    union = solid[:, :, 3].copy()
    for image in ghosts.values():
        union = np.maximum(union, image[:, :, 3])
    columns = np.where(union.max(axis=0) > 8)[0]
    rows = np.where(union.max(axis=1) > 8)[0]
    hip_y = joints["joints"][str(HERO_SOLID)]["hip"][1]
    knee_y = joints["joints"][str(HERO_SOLID)]["knee_r"][1]
    pad = int(0.035 * height)
    x0, x1 = max(columns[0] - pad * 3, 0), min(columns[-1] + pad, width)
    y0 = max(rows[0] - pad * 2, 0)
    y1 = int(hip_y + 0.72 * (knee_y - hip_y))

    cv2.imwrite(str(OUT / "hero_figure.webp"), solid[y0:y1, x0:x1],
                [cv2.IMWRITE_WEBP_QUALITY, 90])

    # Ghosts: keep only what is not hidden behind the solid figure.
    hidden = cv2.erode(solid[:, :, 3], np.ones((5, 5), np.uint8)) > 250
    for angle, image in ghosts.items():
        image = image.copy()
        image[:, :, 3][hidden] = 0
        cv2.imwrite(str(OUT / f"hero_ghost_{angle}.webp"),
                    image[y0:y1, x0:x1], [cv2.IMWRITE_WEBP_QUALITY, 80])

    shifted = {
        angle: {name: [round(x - x0, 1), round(y - y0, 1)]
                for name, (x, y) in points.items()}
        for angle, points in joints["joints"].items()
    }
    (OUT / "hero.json").write_text(json.dumps({
        "width": int(x1 - x0), "height": int(y1 - y0),
        "solid": HERO_SOLID, "ghosts": list(HERO_GHOSTS),
        "joints": shifted,
    }, indent=1))
    print("hero:", x1 - x0, "x", y1 - y0)


def build_movement():
    if not RAW_VIDEO.exists():
        print("movement: raw video not found, skipped")
        return
    features = pd.read_csv(PROCESSED / "expanded_arm_abduction_features.csv")
    rep = features[(features.video_id == VIDEO_ID)
                   & (features.repetition_number == REPETITION)].iloc[0]
    angles = pd.read_csv(PROCESSED / "expanded_arm_abduction_frame_angles.csv")
    angles = angles[(angles.video_id == VIDEO_ID)
                    & (angles.repetition_number == REPETITION)]
    landmarks = pd.read_csv(
        PROCESSED / "expanded_arm_abduction_landmarks.csv",
        usecols=["video_id", "repetition_number", "frame_number",
                 "landmark_id", "x", "y", "visibility"])
    landmarks = landmarks[(landmarks.video_id == VIDEO_ID)
                          & (landmarks.repetition_number == REPETITION)]

    # Frames: start, half-way up, peak, half-way down (by smoothed angle).
    smoothed = angles.set_index("frame_number")["smoothed_angle_degrees"]
    start, peak = int(rep.start_frame), int(rep.peak_frame)
    half = (smoothed.loc[peak] + smoothed.min()) / 2
    rising = smoothed.loc[start:peak]
    falling = smoothed.loc[peak:]
    chosen = [
        ("Start", int(smoothed.index[0])),
        ("Raising", int((rising - half).abs().idxmin())),
        ("Peak", peak),
        ("Lowering", int((falling - half).abs().idxmin())),
    ]

    # One crop for all frames, around the person over the whole repetition.
    W, H = int(rep.video_width), int(rep.video_height)
    body = landmarks.dropna(subset=["x", "y"])
    bx0, bx1 = body.x.min() * W, body.x.max() * W
    by0, by1 = body.y.min() * H, body.y.max() * H
    box_h = (by1 - by0) * 1.16
    box_w = box_h * 0.78
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2 - (by1 - by0) * 0.02
    x0, y0 = int(cx - box_w / 2), int(max(cy - box_h / 2, 0))
    x1, y1 = int(x0 + box_w), int(min(y0 + box_h, H))

    capture = cv2.VideoCapture(str(RAW_VIDEO))
    frames = []
    for index, (phase, frame_number) in enumerate(chosen):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, image = capture.read()
        if not ok:
            raise SystemExit(f"could not read frame {frame_number}")
        crop = image[y0:y1, x0:x1]
        scale = 560 / crop.shape[0]
        crop = cv2.resize(crop, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"movement_frame_{index}.jpg"), crop,
                    [cv2.IMWRITE_JPEG_QUALITY, 84])
        points = landmarks[landmarks.frame_number == frame_number]
        row = angles[angles.frame_number == frame_number].iloc[0]
        frames.append({
            "phase": phase,
            "frame_number": frame_number,
            "landmarks": {
                int(p.landmark_id): [
                    round((p.x * W - x0) / (x1 - x0), 4),
                    round((p.y * H - y0) / (y1 - y0), 4)]
                for p in points.itertuples()
            },
            "aspect": round((x1 - x0) / (y1 - y0), 4),
        })
        del row
    capture.release()
    (OUT / "movement.json").write_text(json.dumps({
        "video_id": VIDEO_ID, "repetition_number": REPETITION,
        "frames": frames,
    }, indent=1))
    print("movement:", [f["frame_number"] for f in frames],
          "crop", x1 - x0, "x", y1 - y0)


def build_previews():
    made = []
    for page, top in PREVIEW_PAGES.items():
        source = SHOTS / f"{page}.png"
        if not source.exists():
            continue
        image = cv2.imread(str(source))
        x0, x1 = PREVIEW_COLUMNS
        image = image[top: top + int((x1 - x0) * 9 / 16), x0:x1]
        image = cv2.resize(image, (720, 405), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"preview_{page}.jpg"), image,
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
        made.append(page)
    print("previews:", ", ".join(made) or "no screenshots found, skipped")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_hero()
    build_movement()
    build_previews()
