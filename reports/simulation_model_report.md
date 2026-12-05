# 3D simulation model — pre-integration technical report

Date: 2026-11-15
Scope: the MakeHuman-derived model proposed for the Visual Simulation page.
Status: **candidate verified; not integrated.** No Streamlit page, research
script, processed dataset or experimental result was modified for this report.

## Summary

| Check | Result |
|---|---|
| 1. Licensing | Every asset in the GLB is MakeHuman/MPFB core, released CC0. No third-party assets found. Redistribution in a public repository is permitted. |
| 2. Clothing | No small CC0 pack gives both a plain top and shorts. A zero-download fitted-garment variant works as a proof of concept but needs cleaner hems. |
| 3. Shoulder rig | The right upper arm is fully independent. No clavicle strategy is anatomically accurate; a small clavicle share is the best compromise. Angles below about 24° make the arm pass through the hip. |
| 4. Three.js | Loads in Three.js 0.187.0 in Node and in Chrome (WebGL 2). Both bones are found by name and controllable. Front-view projected angle equals the commanded angle to within 0.000004°. |

## 1. Licensing

### What the GLB contains

| Component | Source file inside the MPFB 2.0.18 add-on | Licence evidence |
|---|---|---|
| Body surface and eyeballs | `data/3dobjs/base.obj` | File header: "This asset was explicitly released as CC0 in september 2020", copyright Data Collection AB, Joel Palmius, Jonas Hauquier |
| Body shape (neutral adult) | `data/targets/macrodetails/*.target.gz` | Covered by "targets and modifiers" in the MPFB licence, Section C (CC0) |
| Skeleton (53 bones) | `data/rigs/standard/rig.game_engine.json` | No licence text in the file; covered by "Rigs, poses and expressions" in Section C (CC0) |
| Skinning weights | `data/rigs/standard/weights.game_engine.json` | File field `"license": "CC0"` |
| Materials, textures, clothing, hair | none | The GLB has no textures and no external assets |

### Third-party assets and dependencies

- **None found in the model.** No asset pack was downloaded or used; everything came from the add-on itself.
- **Tools used to build it, not part of it:** Blender 4.2.9 (GPL) and the MPFB add-on code (GPL v3 or later). The MPFB licence, Section D, states that output contains no program logic and that "there is no limitation on what you can do with this combined output".
- The skeleton is named "game_engine" because its bone names follow a common game-engine convention. It is MakeHuman's own rig file, not an imported third-party rig.

### Licence references

- MPFB licence overview: https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md
  (Section B: code GPLv3; Section C: assets CC0 1.0; Section D: output unrestricted)
- MakeHuman licence page: https://static.makehumancommunity.org/about/license.html
  ("All core assets are shared under Creative Commons, CC0 … You do not need to pay anything, include any copyright notices nor give attribution.")
- CC0 1.0 text: https://creativecommons.org/publicdomain/zero/1.0/

### Can the GLB go in a public GitHub repository?

Yes. CC0 places no conditions on copying or redistribution, and no attribution is required. A one-line credit to MakeHuman in the README is good academic practice.

Caveats: I read the licence pages through a summarising tool rather than line by line, and this is a technical reading, not legal advice. The add-on download does not include the licence text itself, so the links above are the reference.

## 2. Clothing

The unclothed model is preserved unchanged (`app/assets/simulation_human.glb`, identical checksum before and after, plus a copy at `.tools/simulation_human_unclothed_backup.glb`).

| Option | Download | Licence | Effect on GLB | Assessment |
|---|---|---|---|---|
| A. Fitted garment marked on the body surface | none | CC0 (same mesh) | +9 KB (0.94 → 0.95 MB) | Prototype built. Reads as a one-piece athletic suit. Hems are jagged because they follow mesh faces. |
| B. Shirts 01 + Pants 01 packs | 24.5 MB + 21.9 MB = 46 MB | CC0 | Not measured; adds separate cloth meshes | Contains plain t-shirts and one pair of jeans shorts. A loose t-shirt would hide the shoulder, which is the joint being explained. |
| C. Pants 03 (shorts, swim trunks) | 48.8 MB | CC-BY, attribution required | Not measured | More shorts to choose from, but not CC0. |
| D. System asset pack | 268 MB | CC0 | Not measured | Held back as instructed. Contains suits, not sportswear. |

No CC0 pack contains a plain neutral top and plain shorts together.

Prototype of option A (`app/assets/simulation_human_clothed.glb`):

![Clothed variant at six angles](simulation_model/clothed_variant_six_angles.png)

The jagged hems and the strapless neckline are limitations of marking whole mesh faces. If option A is chosen, the cleaner way is to draw the garment in the browser by height on the body, which gives smooth hems and needs no second model file.

## 3. Shoulder rig

Angles are defined as the project defines them: the angle between shoulder → elbow and shoulder → hip, seen from the front. On this model the shoulder → hip line leans 8.6° inward from vertical, and the model's bind pose is 50.3°.

### Independence of the right upper arm

Rotating only `upperarm_r`, at every tested angle:

- vertices with no right-arm skinning weight moved **0.000 mm**;
- the left arm, pelvis and legs moved **0.000 mm**;
- in Three.js, the world matrix of every bone outside the right arm chain was unchanged (maximum difference 0).

Skin near the right shoulder that is blended between the arm and the chest does move, as it should (up to 51 mm at 150°).

### Shoulder and clavicle together

Three strategies, six angles. "Shoulder shift" is how far the shoulder joint moves. "Tightest" and "most stretched" are the smallest and largest edge-length ratios in the skin within 13 cm of the shoulder (1.00 = unchanged).

| Angle | A: upper arm only | B: clavicle takes 1/3 above 30° | C: clavicle takes 1/5 above 30° |
|---:|---|---|---|
| 0° | tightest 0.23 · stretched 1.87× · **174 arm–body intersections** | same as A | same as A |
| 30° | 0.50 · 1.16× | same as A | same as A |
| 60° | 0.93 · 1.39× | clavicle 10° · shift 26 mm · 0.84 · 2.20× | clavicle 6° · shift 16 mm · 0.90 · 1.85× |
| 90° | 0.73 · 2.72× | clavicle 20° · shift 52 mm · 0.70 · 4.24× | clavicle 12° · shift 31 mm · 0.70 · 3.60× |
| 120° | 0.48 · 3.93× | clavicle 30° · shift 77 mm · 0.55 · 6.39× | clavicle 18° · shift 47 mm · 0.55 · 5.41× |
| 150° | **0.24** · 4.88× | clavicle 40° · shift **102 mm** · 0.47 · **8.44×** | clavicle 24° · shift 62 mm · 0.41 · 7.08× |

Whole-body volume changed by less than 1.7% in every case. The achieved angle equalled the target in all 18 poses.

![Shoulder strategies at six angles](simulation_model/rig_shoulder_strategies.png)

### What the tests show

- **Sharing rotation with the clavicle is not automatically better.** It reduces pinching (tightest ratio 0.24 → 0.41–0.47 at 150°) but increases stretching (4.9× → 7.1–8.4×).
- **A (upper arm only):** clean up to about 90°. At 120° and 150° the shoulder cap collapses inward and the arm appears to grow out of the chest.
- **B (one third):** keeps the shoulder contour at high angles, but the shoulder joint rises 10 cm at 150°, which reads as an exaggerated shrug.
- **C (one fifth):** between the two; shoulder rise of 6 cm at 150°.
- **None is anatomically accurate.** The rig has no shoulder blade, so real shoulder mechanics cannot be reproduced. These are visual compromises.
- **0° is not a reachable pose.** The arm passes through the torso and hip. Intersections fall to zero at 24°. *(Corrected in `simulation_model_report_2.md`: the crossings are between the inner upper arm and the side of the chest, not the hip, and 10° is reachable.)* For comparison, the real participants' mean minimum angles range from 9° to 20°.
- No unrelated body part moves under any strategy.

## 4. Three.js compatibility

Tested with the locally downloaded Three.js 0.187.0 (MIT), files unpacked to `.tools/three/` only.

| Item | Result |
|---|---|
| GLB loads (Node, `GLTFLoader.parse`) | Yes: 1 skinned mesh, 14,677 vertices, 53 bones |
| GLB loads and renders (Chrome, WebGL 2) | Yes |
| Bone names | `clavicle_r` → `upperarm_r` → `lowerarm_r` → `hand_r`; hip is `thigh_r`. Names are unchanged by the loader. |
| Programmatic control | Both `upperarm_r` and `clavicle_r` rotate as commanded |
| Coordinate system | Y up, metres, feet at y = 0, figure faces +Z, right shoulder at x = −0.17 |

### Rotation notes for integration

- The bones' local axes are not aligned with anatomical axes. Rotations must be applied about a world axis through the bone's head, not by setting local Euler angles.
- Raising the right arm is a **negative** rotation about world +Z.
- The model loads in an A-pose (50.3°), not a rest pose, so both arms must be posed on load.

### Agreement between commanded and projected angle (front view)

| Commanded | Projected 2D, front view | Error | 3D angle between the two vectors |
|---:|---:|---:|---:|
| 0° | 0.000002° | 2.4 × 10⁻⁶ | 1.965° |
| 30° | 29.999999° | 5.9 × 10⁻⁷ | 30.060° |
| 60° | 60.000000° | 3.0 × 10⁻⁸ | 60.023° |
| 90° | 89.999999° | 1.3 × 10⁻⁶ | 90.006° |
| 120° | 119.999997° | 3.2 × 10⁻⁶ | 119.991° |
| 150° | 149.999996° | 3.7 × 10⁻⁶ | 149.963° |

The front-view projected angle matches the commanded rotation to numerical precision. The last column shows that the true 3D angle between the same two lines is slightly different (up to 2°), because the shoulder, elbow and hip are not at the same depth. The page should therefore call the commanded value "simulated frontal-plane rotation", not "3D joint angle".

### Effect of viewing angle on the projected measurement

Projected 2D angle when the camera is turned about the vertical axis (Node result; the 90° / 45° case was reproduced in Chrome at 85.34°):

| Commanded | 0° | 15° | 30° | 45° | 60° |
|---:|---:|---:|---:|---:|---:|
| 30° | 30.0 | 29.6 | 27.2 | 23.0 | 17.1 |
| 60° | 60.0 | 59.2 | 55.8 | 49.0 | 38.1 |
| 90° | 90.0 | 89.9 | 88.5 | 85.3 | 79.2 |
| 120° | 120.0 | 120.8 | 122.7 | 126.3 | 133.8 |
| 150° | 150.0 | 151.1 | 153.6 | 157.8 | 163.9 |

Below 90° the projection under-reads; above 90° it over-reads. At a 45° view a 60° raise measures 49°.

Front view and 45° view of the same 90° pose, rendered by Three.js in Chrome:

![Front view, 90°](simulation_model/threejs_browser_front_90.png)
![45° view, 90°](simulation_model/threejs_browser_yaw45_90.png)

## 5. Recommended next steps

1. **Adopt the model.** Licence and compatibility are clear.
2. **Decide the lower limit of the simulated range.** Options: start the slider at 25° (collision-free), or allow lower angles and accept visible overlap with the hip.
3. **Shoulder:** use strategy C, and state on the page that the shoulder is a visual approximation without a shoulder blade.
4. **Clothing:** choose between the unclothed mannequin, the fitted garment drawn in the browser, or downloading the 46 MB of CC0 packs to test real cloth meshes.
5. **Labelling:** name the two readouts "simulated frontal-plane rotation" and "projected 2D angle".
6. Only then integrate into the Visual Simulation page, keeping it separate from the real-data pages.

## Files

| File | Purpose |
|---|---|
| `app/assets/simulation_human.glb` | Candidate model, unclothed (0.94 MB) |
| `app/assets/simulation_human_clothed.glb` | Clothing prototype (0.95 MB) |
| `app/tools/export_simulation_model.py` | Regenerates both models |
| `reports/simulation_model/rig_metrics.json` | Raw rig measurements |
| `reports/simulation_model/threejs_node_test.json` | Raw Three.js test output |
| `.tools/` | Blender, add-on, Three.js, test scripts (1.8 GB, excluded from Git) |
