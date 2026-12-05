# Visual Simulation (3D) — integration and test report

Date: 2026-11-15
Scope: integration of the MakeHuman-derived 3D model into the Visual
Simulation page, following the decisions approved after
`simulation_model_report_2.md`.

## Result

The 3D Visual Simulation page is integrated and working. All ten requested
tests were performed in Chrome and passed. Two things were found and fixed
along the way, and four things remain unverified (listed at the end).

## What was built

| Item | File |
|---|---|
| Page | `app/views/03_visual_simulation.py` (rewritten) |
| Component | `app/components/simulation_3d.py` and `simulation_3d.html` (new) |
| Three.js 0.187.0, MIT | `app/vendor/three/` (6 files, 2.3 MB, unmodified) |
| Primary model | `app/assets/simulation_human_outfit.glb` (clothed, 1.05 MB) |
| Fallback model | `app/assets/simulation_human.glb` (unclothed, unchanged, checksum `d68d755f…`) |

Approved decisions as implemented:

- **Clothed model as primary.** Your message named the file `simulation_human.glb`; that name belongs to the unclothed model, which you asked to keep. The clothed model is `simulation_human_outfit.glb`. The page loads that one, and uses the unclothed file only if the clothed one is missing.
- **Eased one-fifth clavicle share:** 0° at 25°, rising smoothly to 24° at 150°.
- **Range 10° to 150°.**
- **Bone rotations** use the world front-back axis through each bone's own head, as verified in the model report. The A-pose is corrected on load: left arm to 15°, right arm to the selected angle.
- **Three.js and the model are embedded in the page.** Nothing is fetched from a CDN.

Page contents: a large 3D view with drag-to-rotate and scroll-to-zoom; shoulder,
elbow and hip markers; upper-arm line, dashed reference line and angle arc; a
readout labelled "Simulated frontal-plane rotation"; the projected 2D angle for
the current view; slider and preset buttons; play, pause, reset, speed and
front-view controls; three hypothetical patterns; a synchronised graph; a feature
summary; and a second tab comparing two movements.

## Tests performed

All run in headless Chrome 1440 px wide against the running app, driving the
real controls. Raw outputs are in `reports/simulation_integration/`.

| # | Test | Result | Evidence |
|---|---|---|---|
| 1 | Existing pages still render and function | **Pass.** Overview, Movement Explorer, Feature Analysis, Model Laboratory, Participant Analysis, Research Insights and About each loaded with 0 errors and their charts and tables present. Movement Explorer frame seeking still exact (row 37 → video frame 217). | `test_other_pages.txt` |
| 2 | Simulation page loads the clothed model | **Pass.** `simulation_human_outfit.glb`, 53 bones, three meshes (body, t-shirt, shorts), Three.js r187. | `test_status.json` |
| 3 | Slider at 10°, 15°, 20°, 25°, 60°, 90°, 120°, 150° | **Pass.** At every value the readout matched, and the front-view angle measured from the model's joints equalled the slider value to within 0.000004°. Preset buttons also pass. | `test_main.json` |
| 4 | Shoulder transition smooth | **Pass.** 281 steps of 0.5° from 10° to 150°: largest change in shoulder movement between consecutive steps 0.006 mm; no jump at 25° or 30°. | `test_main.json` |
| 5 | Play, pause, reset, speed | **Pass.** Play advanced 0.97 s in 1 s; pause froze time and angle; reset returned to 0 s and 15°; 2× advanced 2.07 s and 0.5× advanced 0.50 s in 1 s; playback stopped at the end. | `test_main.json` |
| 6 | Animation, graph, readout and features synchronised | **Pass.** At a paused moment the model angle, the pattern value at that time and the readout were identical (64.74°). For all three patterns the graph samples equal the animation function (difference 0) and the feature table equals features recomputed from those samples. | `test_main.json`, `test_play_sync.json` |
| 7 | Camera rotation and zoom do not break overlays | **Pass.** A real pointer drag turned the view 62°. At 0°, 15°, 30°, 45° and 60° views and five arm angles, all three markers were drawn exactly on the joints. Zooming to 1.36× left the projected angle unchanged (85.5362° before and after). The simulated rotation never changed with the camera. Front view button restored 0° and zoom 1. | `test_camera_exact.json`, `test_camera.json`, `test_front_button.json` |
| 8 | No CDN | **Pass.** 129 network requests during page load, 0 to any host other than `localhost`. The simulation frame itself made no network requests. | `test_network.json` |
| 9 | No simulated values in research results | **Pass.** No file under `src/`, `data/` or `outputs/` has been modified since before the app work began. The experimental dataset still has 73 repetitions, 8 participants, 43 correct and 30 incorrect; the prediction file still has 438 rows. No research file mentions the simulation. The simulation runs only in the browser and writes nothing. | commands in this report's session |
| 10 | Works in Chrome at desktop resolution | **Pass** in headless Chrome at 1440 px. | screenshots |

Additional checks:

| Check | Result |
|---|---|
| Comparison tab | Both models followed their own pattern exactly at a paused moment. |
| Narrow window (820 px) | Layout stacks into one column; content scrolls inside the simulation frame. |
| WebGL unavailable | With WebGL disabled, the page shows "The 3D model could not be displayed" with guidance, disables the controls, and draws no substitute figure. |
| Viewing-angle effect | With the arm at 90°, the projected angle reads 90.0° from the front, 88.5° at a 30° view, 85.5° at 45° and 79.6° at 60°. |

## Screenshots

| File | Shows |
|---|---|
| `simulation_integration/01_page_initial.png` | Whole page on load |
| `simulation_integration/02_irregular_pattern_paused_midway.png` | Irregular pattern paused at 118° |
| `simulation_integration/03_camera_rotated_zoomed_90deg.png` | 90° seen from a 45° view, zoomed |
| `simulation_integration/04_front_view_150deg.png` | 150° from the front |
| `simulation_integration/05_compare_two_movements.png` | Comparison tab |
| `simulation_integration/06_narrow_width_820px.png` | 820 px wide window |
| `simulation_integration/07_webgl_unavailable_message.png` | Error message without WebGL |

## Problems found and fixed

1. **Branded sidebar missing on a direct link after a restart.** Opening any page other than the home page first, right after the server started, showed Streamlit's default menu instead of the project sidebar. This came from the earlier redesign, not from the 3D work: Streamlit treats a folder named `pages` specially. I renamed `app/pages/` to `app/views/` and updated the 12 path references. Every page now loads correctly as the first page after a cold start.
2. **A marker could be hidden by the angle label** when the arm pointed toward the camera. Markers are now drawn last.

Also corrected: my earlier check of the About page used the wrong address and
had actually loaded the Overview. It is now tested at its real address.

## Changes outside the simulation component

- `app/pages/` renamed to `app/views/` (fix 1), with path strings updated in `app/utils/style.py` and three pages.
- `README.md`: Visual Simulation row, folder listing and a short note about the model.
- `app/views/08_about.py`: "A drawn figure" changed to "A generic 3D figure".
- The old 2D component `app/components/arm_simulation.py` is no longer used by any page. It is left in place, not deleted.

Nothing in `src/`, `data/`, `outputs/` or the earlier reports, licence files and
backups was changed or removed.

## Not verified

1. **Headed Chrome with a real GPU.** All tests used headless Chrome with software rendering. Frame rate and visual smoothness on your machine were not measured.
2. **Other browsers.** Firefox, Edge and Safari were not tested.
3. **Touch input.** Pinch-zoom and touch rotation were not tested.
4. **Visual judgement of the shoulder in motion in the browser.** The transition was measured numerically; the earlier side-by-side animation was rendered in Blender, not in the page.

## Known limitations (documented on the page)

- The shoulder is a visual approximation without a shoulder blade.
- Between 10° and 25° the arm and chest surfaces overlap inside the armpit.
- The displayed value is a frontal-plane rotation, not a clinical or true 3D joint angle.
- The elbow stays straight; there is one body shape.
- The page embeds about 4.5 MB of code and model, so it takes a few seconds to appear.
- The server log shows a recurring internal web-server message ("Expected ASGI message") on page loads. It was present before the 3D work, has no visible effect, and its cause was not identified.
