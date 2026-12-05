# 3D simulation model — follow-up investigation

Date: 2026-11-15
Follows: `simulation_model_report.md`
Status: **not integrated.** No Streamlit page, component, research script,
processed dataset or experimental result was modified.

## Final recommendation

| Question | Recommendation |
|---|---|
| Shoulder strategy | **D: one-fifth clavicle share, eased in** (same end value as strategy C, without C's kink at 30°) |
| Lower-angle limit | **10°**, reached by plain upper-arm rotation with no change to the model |
| Clothing | **CC0 t-shirt and shorts** from Shirts 01 and Pants 01, in flat colours |
| Final GLB size | **1.05 MB** clothed (0.94 MB unclothed) |
| Angle accuracy | Front-view projected angle equals the commanded angle to within 0.00003° from 10° to 150° |

## Correction to the first report

The first report said that below 24° "the arm passes through the hip". That
was wrong. The hand and forearm never touch the body in any test (the hand
clears the thigh by 12 mm at 10°). The surface crossings counted there are
between the **inner upper arm and the side of the chest**, in the armpit.
Section 2 below replaces that finding.

## 1. Shoulder animation, 25° to 150°

Files: `simulation_model/shoulder_animation_25_150.gif` (and `.mp4`),
stills in `simulation_model/shoulder_stills_90_120_150.png`,
per-degree data in `simulation_model/shoulder_sweep_25_150.json`.

Three strategies were animated side by side: **A** upper arm only, **C**
clavicle takes one fifth of the rotation above 30°, and **D**, which I added:
the same 24° of clavicle rotation at 150°, but eased in smoothly from 25°.

![Stills at 90, 120 and 150 degrees](simulation_model/shoulder_stills_90_120_150.png)

| | A: upper arm only | C: one fifth above 30° | D: one fifth, eased |
|---|---|---|---|
| Clavicle rotation at 90° / 120° / 150° | 0° / 0° / 0° | 12° / 18° / 24° | 12.7° / 20.5° / 24° |
| Shoulder joint rise at 90° / 120° / 150° | 0 / 0 / 0 mm | 31 / 47 / 62 mm | 33 / 53 / 62 mm |
| Tightest skin near shoulder at 90° / 120° / 150° (1.00 = unchanged) | 0.73 / 0.48 / **0.24** | 0.70 / 0.55 / 0.41 | 0.70 / 0.55 / 0.41 |
| Most stretched skin at 90° / 120° / 150° | 2.7× / 3.9× / 4.9× | 3.6× / 5.4× / **7.1×** | 3.7× / 5.6× / **7.1×** |
| Largest sudden change in motion between one degree and the next | 0.001 mm | **0.40 mm at 30–31°** | 0.02 mm |
| Achieved angle vs target, all 126 steps | equal to 4 decimals | equal to 4 decimals | equal to 4 decimals |

Findings:

- **Pinching.** A compresses the skin at the top of the shoulder to a quarter of its length at 150°, and the shoulder cap visibly collapses from 120° upward: the arm appears to leave the body near the base of the neck. C and D keep a rounded shoulder.
- **Shoulder elevation.** C and D raise the shoulder joint by 6 cm at 150°. In the animation this reads as a moderate lift, not a shrug. (The one-third share tested earlier raised it 10 cm.)
- **Stretching.** C and D stretch the armpit skin more than A (7.1× against 4.9× at 150°). It shows as a smooth hollow under the arm, not as a tear, but it is the cost of keeping the shoulder cap.
- **Abrupt transitions.** C has a kink where the clavicle switches on at 30°: the shoulder is still, then starts rising at 0.5 mm per degree. D removes it. A has none.
- At 90° the three are hard to tell apart.

**Recommendation: D.** It gives the better silhouette from 120° upward and
has no abrupt transition.

Limitations, all strategies:

- The rig has no shoulder blade and the skin is blended between bones by fixed weights. This is a visual approximation of shoulder movement and should not be described as anatomically accurate.
- The clavicle amounts were chosen by eye and by the measurements above, not taken from anatomical data.
- The armpit hollows unnaturally above about 130°.
- Speckle on the raised hand in the stills is render noise from the fast preview settings, not a model defect.

## 2. Lower-angle positioning

Data: `simulation_model/low_angle_tests.json`. Images:
`simulation_model/low_angle_poses.png`, `simulation_model/low_angle_10deg_side.png`.

![Low-angle poses](simulation_model/low_angle_poses.png)

| Pose | Forearm or hand touching body | Hand clearance from body | Upper arm / chest surface crossings | Achieved projected angle |
|---|---|---:|---:|---:|
| Initial A-pose (as exported) | no | 169 mm | 0 | 50.329° |
| 10° | no | 12 mm | 55 | 9.999988° |
| 15° | no | 34 mm | 37 | 14.999990° |
| 20° | no | 57 mm | 15 | 19.999991° |
| 25° | no | 79 mm | 0 | 24.999997° |

Findings:

- **10° is reachable without changing the model.** Plain rotation of the upper arm is enough; the A-pose itself does not need adjusting.
- **Nothing intersects the hip.** The hand and forearm stay clear of the torso and thigh at every tested angle.
- **Below 25° the inner upper arm overlaps the side of the chest.** This is skin-on-skin contact in the armpit, which on a real body compresses. On the model the two surfaces pass through each other. It is not visible from the front or the side, and the pose reads as an arm resting against the body.
- **Accuracy is unaffected.** The projected angle is solved after posing, so it equals the target to within 0.00003° at every low angle.
- **I tested a "relaxed hang"** (slight forward swing of the arm and a bent elbow, up to 15° and 45°). It did not reduce the overlap, added a visible crease at the elbow, and made the 3D angle drift from the projected one by up to 6°. I rejected it; no such adjustment is proposed.
- **Below 10° is not recommended.** Hand clearance from the thigh is down to 12 mm at 10°.

**Feasible lower limit: 10°.** Limitation to document: between 10° and 25°
the arm and chest surfaces overlap inside the armpit. This could become
visible from unusual camera angles (from below or behind).

## 3. Clothing: Shirts 01 and Pants 01

### Licences and dependencies

| | T-shirt | Shorts |
|---|---|---|
| Pack | Shirts 01, `shirts01_cc0.zip`, 24.5 MB | Pants 01, `pants01_cc0.zip`, 21.9 MB |
| Asset | `toigo_basic_tucked_t-shirt` | `cortu_jeans_shorts` |
| Author | MargaretToigo ("MRT") | Cortu Johnstone |
| Licence statement in the asset file | `# license CC0` | `# Cortu Johnstone - CC0` |
| Licence in the pack index | `"license": "CC0"` | `"license": "CC0"` |
| Source page | makehumancommunity.org/node/1203 | makehumancommunity.org/node/2800 |
| Dated | 2017-12-07 | 2021-01-06 |
| Files used | mesh (`.obj`) and fitting data (`.mhclo`) | mesh (`.obj`) and fitting data (`.mhclo`) |
| Files not used | 2 textures (1.0 MB) | 2 textures (7.7 MB) |

- No dependencies beyond the base mesh they are fitted to. Both declare `basemesh hm08`, the same base mesh the model uses.
- Textures are left out, so the garments carry flat colours. That keeps the file small and the look neutral.
- These are community-contributed assets hosted by MakeHuman. Their CC0 status rests on the authors' own declarations in the files.
- Nothing else in either pack is used. The other 12 assets were not inspected beyond their names.

### Size and preview

| Model | File | Size | Meshes |
|---|---|---:|---|
| Unclothed (unchanged) | `app/assets/simulation_human.glb` | 0.94 MB | body |
| Clothed | `app/assets/simulation_human_outfit.glb` | 1.05 MB | body, t-shirt (1,553 vertices), shorts (290 vertices) |

The clothed file is 0.11 MB larger. Body skin hidden under the shorts is
removed, as the asset specifies. The clothed model loads in Three.js 0.187.0
as three skinned meshes on one skeleton, with the same bone names and the
same angle accuracy.

![Clothed and unclothed comparison](simulation_model/clothing_comparison.png)

Observations:

- The garments follow the arm through the whole range without tearing or separating from the body.
- The sleeve covers the shoulder joint. The shoulder landmark marker will be drawn on top of it, so the calculation stays visible, but the bare shoulder contour does not.
- The t-shirt hem rides up slightly at 150°, as a real one would.
- The unclothed model's checksum is unchanged (`d68d755f…`), and a backup copy is in `.tools/`.

**Recommendation: the clothed model.** It looks more like a person doing an
exercise and less like an anatomical figure. The earlier painted-garment
prototype (`simulation_human_clothed.glb`) is superseded and can be deleted.

## 4. Licensing documentation

The licence documents were downloaded from the add-on's repository at the
exact release tag and read directly. Copies are in
`simulation_model/licences/`.

### Documents

| Document | Source | SHA-256 (first 16) |
|---|---|---|
| `LICENSE.md` | github.com/makehumancommunity/mpfb2, tag `v2.0.18` | `5cefb60680cb9efd` |
| `LICENSE.ASSETS.md` (full CC0 1.0 Universal text) | same | `f6089cba01cb570a` |
| `LICENSE.CODE.md` (GPL v3) | same | `26c03bc049c15fc5` |

### Statements, quoted from `LICENSE.md`

Section C, "The license for the bundled assets":

> The assets are defined as any data contributing to the output from MPFB.
> This includes:
> * The base mesh and proxies
> * Targets and modifiers
> * Textures
> * Clothes (any MHCLO-based asset)
> * Rigs, poses and expressions
> * JSON data with mesh information
>
> These assets have been released under CC0 1.0 Universal. In summary this means
> that to the fullest extent possible, it is the intention of the MakeHuman
> team that anyone can do whatever they want with it.

Section D, "Concerning the output from MPFB":

> It is the opinion of the MakeHuman team that no output from MPFB
> contains any trace of program logic. […] As the assets have been released
> under CC0, there is no limitation on what you can do with this combined output.
>
> To make it clear, the MakeHuman team makes no claim whatsoever over output
> such as:
> * Exports to files (FBX, OBJ, DAE, MHX2...)
> * Graphical data generated via scripting or plugins
> * Renderings
> * Screenshots
> * Saved model files

### Per component

| Component | File in MPFB 2.0.18 | SHA-256 (first 16) | Licence basis |
|---|---|---|---|
| Base mesh | `data/3dobjs/base.obj` | `8e761e6624b8f545` | File header: "This asset was explicitly released as CC0 in september 2020", copyright Data Collection AB, Joel Palmius, Jonas Hauquier. Also Section C, "The base mesh and proxies". |
| Skinning weights | `data/rigs/standard/weights.game_engine.json` | `9f4a773e74ce5ba0` | File fields `"license": "CC0"`, `"name": "MakeHuman weights"`, `"version": 110`. |
| Skeleton | `data/rigs/standard/rig.game_engine.json` | `b324ddb4b707721c` | No licence text inside the file (it contains only the 53 bone definitions). Covered by Section C, "Rigs, poses and expressions". |
| Shape targets | `data/targets/macrodetails/*.target.gz` (96 files) | covered by the add-on archive hash | No licence text inside the files (they contain only vertex offsets). Covered by Section C, "Targets and modifiers". |
| Exported model | `app/assets/simulation_human.glb` | `d68d755f0c737b90` | Section D: no claim over "Exports to files" or "Graphical data generated via scripting". |
| Add-on archive | `add-on-mpfb-v2.0.18.zip` | `c075b3e9b94b8e55` | Matches the checksum published by extensions.blender.org. |

### What this does and does not establish

- The base mesh and the weights carry their own explicit CC0 statements.
- The skeleton and shape targets have no statement inside the files; their CC0 status comes from the repository's `LICENSE.md`, which names both categories.
- The exported GLB can be redistributed, including in a public GitHub repository, with no attribution required.
- This is a technical reading of the documents, not legal advice.

## 5. Remaining technical limitations

1. The shoulder is a visual approximation without a shoulder blade.
2. Arm and chest surfaces overlap inside the armpit between 10° and 25°.
3. The commanded value is a frontal-plane rotation. The true 3D angle between the same two lines differs by up to 2°, because the joints are at different depths.
4. The elbow stays straight and the forearm does not rotate, unlike a real arm.
5. One body shape only: a neutral adult of average build.
6. The previews here are Blender renders. The in-browser view will be lit and shaded differently.
7. Garment CC0 status relies on the contributors' declarations.
8. Three.js adds about 2.3 MB to the project.

## Files added by this investigation

| File | Purpose |
|---|---|
| `app/assets/simulation_human_outfit.glb` | Clothed candidate model |
| `app/tools/export_simulation_model.py` | Now also builds the clothed model (`--outfit`) |
| `reports/simulation_model/shoulder_animation_25_150.gif`, `.mp4` | Animation, three strategies |
| `reports/simulation_model/shoulder_stills_90_120_150.png` | Stills |
| `reports/simulation_model/shoulder_sweep_25_150.json` | Per-degree measurements |
| `reports/simulation_model/low_angle_poses.png`, `low_angle_10deg_side.png`, `low_angle_tests.json` | Low-angle tests |
| `reports/simulation_model/clothing_comparison.png` | Clothed vs unclothed |
| `reports/simulation_model/threejs_node_test_outfit.json` | Three.js check of the clothed model |
| `reports/simulation_model/licences/` | Licence documents for MPFB 2.0.18 |
