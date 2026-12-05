"""
Generate the 3D human used by the Visual Simulation page.

This script runs INSIDE Blender (it is not part of the Streamlit app and is
not part of the research pipeline). It uses MPFB, the MakeHuman plugin for
Blender, to build a neutral adult from MakeHuman's CC0 base mesh, attaches
a standard skeleton, removes the invisible helper geometry and exports one
untextured .glb file.

The model is a generic, simulated figure. It is not derived from, fitted
to, or measured from any REHAB24-6 participant.

Run from the project root:

    source .tools/env.sh
    "$BLENDER" --background --python app/tools/export_simulation_model.py

Add "-- --clothed" to export the variant with a fitted top and shorts:

    "$BLENDER" --background --python app/tools/export_simulation_model.py -- --clothed

Add "-- --outfit" to export the variant wearing a CC0 t-shirt and shorts
from the MakeHuman "Shirts 01" and "Pants 01" asset packs (unpacked under
.tools/packs/; textures are not used, garments get flat colours):

    "$BLENDER" --background --python app/tools/export_simulation_model.py -- --outfit

Requirements: Blender 4.2 LTS with the MPFB 2 extension installed.
Output: app/assets/simulation_human.glb            (unclothed)
        app/assets/simulation_human_clothed.glb    (with --clothed)
        app/assets/simulation_human_outfit.glb     (with --outfit)
"""

import sys

from pathlib import Path

import bmesh
import bpy
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLOTHED = "--clothed" in sys.argv
OUTFIT = "--outfit" in sys.argv
OUTPUT = PROJECT_ROOT / "app" / "assets" / (
    "simulation_human_outfit.glb" if OUTFIT
    else "simulation_human_clothed.glb" if CLOTHED
    else "simulation_human.glb"
)

PACKS = PROJECT_ROOT / ".tools" / "packs"
# (asset file, flat colour) — both assets are marked CC0 in their .mhclo.
GARMENTS = [
    (PACKS / "shirts01/clothes/toigo_basic_tucked_t-shirt"
           / "toigo_basic_tucked_t-shirt.mhclo", (0.16, 0.24, 0.38, 1.0)),
    (PACKS / "pants01/clothes/cortu_jeans_shorts"
           / "cortu_jeans_shorts.mhclo", (0.07, 0.10, 0.17, 1.0)),
]

RIG = "game_engine"

# Body surface plus the two eyeball helpers, so the eye sockets are not
# left hollow. Everything else in the base mesh is construction geometry.
KEEP_GROUPS = ["body", "helper-l-eye", "helper-r-eye"]


def clear_scene():
    for collection in (bpy.data.objects, bpy.data.meshes,
                       bpy.data.armatures, bpy.data.materials):
        for item in list(collection):
            collection.remove(item)


def remove_helper_geometry(basemesh):
    """Delete every vertex that is not part of the visible body."""
    for modifier in list(basemesh.modifiers):
        if modifier.type == "MASK":
            basemesh.modifiers.remove(modifier)

    keep_indices = {
        basemesh.vertex_groups[name].index
        for name in KEEP_GROUPS if name in basemesh.vertex_groups
    }
    mesh = basemesh.data
    # Body skin that a garment asks to hide ("Delete.<garment>" groups).
    hidden_indices = {
        group.index for group in basemesh.vertex_groups
        if group.name.startswith("Delete.")
    }
    doomed = [
        vertex.index for vertex in mesh.vertices
        if not any(group.group in keep_indices and group.weight > 0
                   for group in vertex.groups)
        or any(group.group in hidden_indices and group.weight > 0
               for group in vertex.groups)
    ]

    editable = bmesh.new()
    editable.from_mesh(mesh)
    editable.verts.ensure_lookup_table()
    bmesh.ops.delete(editable, geom=[editable.verts[i] for i in doomed],
                     context="VERTS")
    editable.to_mesh(mesh)
    editable.free()
    mesh.update()


def weight_eyes_to_head(basemesh, armature):
    """Eyeball helpers carry no bone weights; attach them to the head."""
    head = next((b.name for b in armature.data.bones
                 if b.name.lower() == "head"), None)
    if head is None:
        return
    group = basemesh.vertex_groups.get(head) or basemesh.vertex_groups.new(
        name=head)
    bone_names = {bone.name for bone in armature.data.bones}
    bone_groups = {g.index for g in basemesh.vertex_groups
                   if g.name in bone_names}
    unweighted = [
        vertex.index for vertex in basemesh.data.vertices
        if not any(g.group in bone_groups and g.weight > 0
                   for g in vertex.groups)
    ]
    if unweighted:
        group.add(unweighted, 1.0, "REPLACE")


def drop_non_bone_groups(basemesh, armature):
    """Keep only skinning weights so the exported file stays small."""
    bone_names = {bone.name for bone in armature.data.bones}
    for group in list(basemesh.vertex_groups):
        if group.name not in bone_names:
            basemesh.vertex_groups.remove(group)


def paint_garments(basemesh, armature):
    """
    Mark a fitted sleeveless top and shorts on the body surface.

    No clothing geometry is added: body faces inside the garment regions
    get a second material, like close-fitting sportswear. Regions are
    chosen from the skinning weights (which bone moves a vertex most) and
    from joint heights, so they follow the body, not fixed coordinates.
    """
    bones = armature.data.bones
    height = lambda name: bones[name].head_local.z
    waist = height("spine_01")
    neckline = height("clavicle_r") - 0.012
    hip, knee = height("thigh_r"), height("calf_r")
    hem = knee + 0.55 * (hip - knee)

    names = {g.index: g.name for g in basemesh.vertex_groups}
    torso = {"spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r",
             "neck_01"}
    lower = {"pelvis", "thigh_l", "thigh_r", "spine_01"}

    in_garment = []
    for vertex in basemesh.data.vertices:
        skin = [g for g in vertex.groups if names[g.group] in bones]
        if not skin:
            in_garment.append(False)
            continue
        dominant = names[max(skin, key=lambda g: g.weight).group]
        z = vertex.co.z
        top = dominant in torso and waist <= z <= neckline
        shorts = dominant in lower and hem <= z <= waist
        in_garment.append(top or shorts)

    body = bpy.data.materials.new("Body")
    garment = bpy.data.materials.new("Garment")
    body.diffuse_color = (0.62, 0.66, 0.72, 1.0)
    garment.diffuse_color = (0.10, 0.16, 0.27, 1.0)
    for material in (body, garment):
        material.use_nodes = True
        shader = material.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = material.diffuse_color
        shader.inputs["Roughness"].default_value = 0.65
    basemesh.data.materials.append(body)
    basemesh.data.materials.append(garment)
    for polygon in basemesh.data.polygons:
        polygon.material_index = int(
            all(in_garment[index] for index in polygon.vertices))
    painted = sum(p.material_index for p in basemesh.data.polygons)
    zs = [v.co.z for v in basemesh.data.vertices]
    print("GARMENT", "faces", painted, "of", len(basemesh.data.polygons),
          "| waist", round(waist, 3), "neckline", round(neckline, 3),
          "hem", round(hem, 3), "| mesh z", round(min(zs), 3),
          round(max(zs), 3))


def flat_material(name, colour):
    material = bpy.data.materials.new(name)
    material.diffuse_color = colour
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = colour
    shader.inputs["Roughness"].default_value = 0.7
    return material


def add_outfit(basemesh):
    """Fit the CC0 garments to the body; weights are copied from the skin."""
    garments = []
    for mhclo, colour in GARMENTS:
        if not mhclo.exists():
            raise FileNotFoundError(f"Clothing asset not found: {mhclo}")
        garment = HumanService.add_mhclo_asset(
            str(mhclo), basemesh, asset_type="Clothes", subdiv_levels=0,
            material_type="NONE", set_up_rigging=True,
            interpolate_weights=True,
        )
        garment.data.materials.clear()
        garment.data.materials.append(
            flat_material(mhclo.stem, colour))
        for polygon in garment.data.polygons:
            polygon.use_smooth = True
        garments.append(garment)
    return garments


def main():
    clear_scene()

    # Default macro settings: neutral gender, average age, weight,
    # muscle, height and proportions.
    basemesh = HumanService.create_human(
        mask_helpers=True, detailed_helpers=True, extra_vertex_groups=True,
        feet_on_ground=True, scale=0.1,
    )
    armature = HumanService.add_builtin_rig(basemesh, RIG,
                                            import_weights=True)
    if armature is None:
        armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")

    garments = add_outfit(basemesh) if OUTFIT else []

    # Freeze the body shape so the mesh can be edited and exported.
    TargetService.bake_targets(basemesh)

    weight_eyes_to_head(basemesh, armature)
    remove_helper_geometry(basemesh)
    if not CLOTHED:
        drop_non_bone_groups(basemesh, armature)

    basemesh.data.materials.clear()
    for polygon in basemesh.data.polygons:
        polygon.use_smooth = True
    if CLOTHED:
        paint_garments(basemesh, armature)
        drop_non_bone_groups(basemesh, armature)
    if OUTFIT:
        basemesh.data.materials.append(
            flat_material("Body", (0.62, 0.66, 0.72, 1.0)))

    basemesh.name = "SimulationHuman"
    armature.name = "SimulationRig"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    basemesh.select_set(True)
    armature.select_set(True)
    for garment in garments:
        garment.select_set(True)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.export_scene.gltf(
        filepath=str(OUTPUT), export_format="GLB", use_selection=True,
        export_animations=False, export_skins=True, export_morph=False,
        export_materials="EXPORT" if (CLOTHED or OUTFIT) else "NONE", export_yup=True, export_apply=False,
    )

    print("EXPORTED", OUTPUT, OUTPUT.stat().st_size, "bytes")
    for garment in garments:
        print("GARMENT_MESH", garment.name, len(garment.data.vertices),
              "vertices")
    print("VERTICES", len(basemesh.data.vertices),
          "FACES", len(basemesh.data.polygons))
    print("HEIGHT_M", round(basemesh.dimensions.z, 3))
    print("BONES", len(armature.data.bones),
          sorted(b.name for b in armature.data.bones))


if __name__ == "__main__":
    main()
