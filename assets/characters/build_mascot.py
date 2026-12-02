"""Build the reusable, headless-friendly Story Tellers mascot rig and preview.

Run with Blender's Python, not the system Python:
    blender --background --python assets/characters/build_mascot.py
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = Path(__file__).resolve().parent
BLEND_PATH = ASSET_DIR / "mascot_rig.blend"
PREVIEW_PATH = ASSET_DIR / "mascot_turntable.mp4"
FPS = 30


# Palette is intentionally compact so silhouette and brand colors remain readable.
PALETTE = {
    "ink": (0.018, 0.024, 0.032, 1.0),
    "cream": (0.91, 0.84, 0.69, 1.0),
    "white": (0.98, 0.96, 0.88, 1.0),
    "charcoal": (0.075, 0.09, 0.105, 1.0),
    "terracotta": (0.63, 0.19, 0.12, 1.0),
    "teal": (0.045, 0.31, 0.32, 1.0),
    "leather": (0.25, 0.105, 0.047, 1.0),
    "brass": (0.92, 0.54, 0.12, 1.0),
    "eye": (0.045, 0.11, 0.13, 1.0),
}


def make_material(name: str, color: tuple[float, float, float, float], *, roughness: float = 0.72,
                  emission: float = 0.0) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    nodes = material.node_tree.nodes
    principled = nodes.get("Principled BSDF")
    if principled:
        principled.inputs["Base Color"].default_value = color
        principled.inputs["Roughness"].default_value = roughness
        if "Emission Color" in principled.inputs:
            principled.inputs["Emission Color"].default_value = color
            principled.inputs["Emission Strength"].default_value = emission
        elif "Emission" in principled.inputs:
            principled.inputs["Emission"].default_value = color
            principled.inputs["Emission Strength"].default_value = emission
    return material


def add_sphere(name: str, location: tuple[float, float, float], scale: tuple[float, float, float],
               material: bpy.types.Material, bone: str | None = None, *, outline: bool = True,
               segments: int = 20, rings: int = 12) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.shade_smooth()
    obj.data.materials.append(material)
    if outline:
        obj.data.materials.append(INK)
        solidify = obj.modifiers.new("Hand-drawn ink edge", "SOLIDIFY")
        solidify.thickness = 0.018
        solidify.offset = 1.0
        solidify.use_flip_normals = True
        solidify.material_offset = 1
        solidify.material_offset_rim = 1
    if bone:
        parent_to_bone(obj, bone)
    return obj


def parent_to_bone(obj: bpy.types.Object, bone_name: str) -> None:
    """Bone-parent while preserving the mesh's authored world-space placement."""
    world_matrix = obj.matrix_world.copy()
    obj.parent = RIG
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone = RIG.data.bones.get(bone_name)
    if bone is None:
        raise ValueError(f"Mascot rig is missing required bone {bone_name!r}")
    obj.matrix_parent_inverse = (RIG.matrix_world @ bone.matrix_local).inverted()
    obj.matrix_world = world_matrix


def add_limb(name: str, start: Vector, end: Vector, radius: float,
             material: bpy.types.Material, bone_name: str) -> bpy.types.Object:
    midpoint = (start + end) * 0.5
    direction = end - start
    obj = add_sphere(name, tuple(midpoint), (radius, radius, direction.length * 0.58),
                     material, None, segments=16, rings=10)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
    parent_to_bone(obj, bone_name)
    return obj


def create_armature() -> bpy.types.Object:
    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
    rig = bpy.context.object
    rig.name = "MascotRig"
    rig.data.name = "MascotRigData"
    edit = rig.data.edit_bones
    edit.remove(edit["Bone"])
    bones = {
        "Root": ((0, 0, 0.05), (0, 0, 0.3), None),
        "Pelvis": ((0, 0, 0.85), (0, 0, 1.05), "Root"),
        "Spine": ((0, 0, 1.0), (0, 0, 1.4), "Pelvis"),
        "Chest": ((0, 0, 1.35), (0, 0, 1.62), "Spine"),
        "Neck": ((0, 0, 1.58), (0, 0, 1.78), "Chest"),
        "Head": ((0, 0, 1.72), (0, 0, 2.22), "Neck"),
        "Backpack_Bounce": ((0, 0.20, 1.13), (0, 0.20, 1.43), "Spine"),
        "Scarf_Bounce": ((0, 0.0, 1.62), (0, 0.18, 1.72), "Neck"),
    }
    for side, sign in (("L", 1), ("R", -1)):
        bones.update({
            f"Shoulder.{side}": ((sign * 0.28, 0, 1.55), (sign * 0.48, 0, 1.53), "Chest"),
            f"UpperArm.{side}": ((sign * 0.46, 0, 1.53), (sign * 0.52, 0, 1.22), f"Shoulder.{side}"),
            f"Forearm.{side}": ((sign * 0.52, 0, 1.22), (sign * 0.48, -0.02, 0.96), f"UpperArm.{side}"),
            f"Hand.{side}": ((sign * 0.48, -0.02, 0.96), (sign * 0.48, -0.02, 0.84), f"Forearm.{side}"),
            f"Thigh.{side}": ((sign * 0.17, 0, 0.92), (sign * 0.19, 0, 0.56), "Pelvis"),
            f"Shin.{side}": ((sign * 0.19, 0, 0.56), (sign * 0.19, 0, 0.19), f"Thigh.{side}"),
            f"Foot.{side}": ((sign * 0.19, 0, 0.19), (sign * 0.19, -0.18, 0.10), f"Shin.{side}"),
        })
    for name, (head, tail, parent) in bones.items():
        bone = edit.new(name)
        bone.head, bone.tail = head, tail
        if parent:
            bone.parent = edit[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.show_in_front = True
    rig.hide_render = True
    return rig


def create_face() -> None:
    head = (0, 0, 2.02)
    add_sphere("Mascot_Head", head, (0.43, 0.34, 0.39), CREAM, "Head", segments=32, rings=20)
    # Face components sit on the camera-facing (-Y) hemisphere.
    for side, x in (("L", -0.15), ("R", 0.15)):
        add_sphere(f"Eye_{side}", (x, -0.309, 2.055), (0.073, 0.046, 0.105), EYE, "Head", outline=False)
        add_sphere(f"EyeGlint_{side}", (x - 0.018, -0.351, 2.09), (0.021, 0.012, 0.027), WHITE, "Head", outline=False)
        brow = add_sphere(f"Brow_{side}", (x, -0.321, 2.205), (0.115, 0.035, 0.033), CHARCOAL, "Head", outline=False)
        brow.rotation_euler[1] = -0.10 if side == "L" else 0.10
        add_sphere(f"Eyelid_{side}", (x, -0.343, 2.055), (0.079, 0.018, 0.012), CREAM, "Head", outline=False)
    mouth = add_sphere("Mouth", (0, -0.338, 1.91), (0.095, 0.032, 0.045), CHARCOAL, "Head", outline=False)
    # Expression keys are carried on the mouth mesh and driven by the action library.
    basis = mouth.shape_key_add(name="Basis")
    smile = mouth.shape_key_add(name="Smile")
    open_mouth = mouth.shape_key_add(name="Open")
    frown = mouth.shape_key_add(name="Frown")
    for index, vertex in enumerate(basis.data):
        co = vertex.co.copy()
        smile.data[index].co.z = co.z + 0.18 * abs(co.x)
        open_mouth.data[index].co.z = co.z * 1.75
        open_mouth.data[index].co.x = co.x * 0.72
        frown.data[index].co.z = co.z - 0.18 * abs(co.x)
    mouth["expression_control"] = "Smile/Open/Frown shape keys"


def create_character() -> None:
    add_sphere("Torso_Vest", (0, 0, 1.36), (0.34, 0.23, 0.43), TERRACOTTA, "Chest")
    add_sphere("Vest_Panel", (0, -0.215, 1.39), (0.20, 0.035, 0.28), TEAL, "Chest", outline=False)
    add_sphere("Belt", (0, 0, 1.02), (0.30, 0.22, 0.08), LEATHER, "Pelvis")
    for side, sign in (("L", -1), ("R", 1)):
        shoulder = Vector((sign * 0.40, 0, 1.53))
        elbow = Vector((sign * 0.53, -0.01, 1.23))
        wrist = Vector((sign * 0.49, -0.04, 0.97))
        add_limb(f"ArmUpper_{side}", shoulder, elbow, 0.095, CHARCOAL, f"UpperArm.{side}")
        add_limb(f"ArmFore_{side}", elbow, wrist, 0.075, CHARCOAL, f"Forearm.{side}")
        add_sphere(f"Hand_{side}", tuple(wrist), (0.10, 0.09, 0.09), CREAM, f"Hand.{side}")
        hip = Vector((sign * 0.17, 0, 0.91))
        knee = Vector((sign * 0.19, 0, 0.55))
        ankle = Vector((sign * 0.19, 0, 0.19))
        add_limb(f"LegUpper_{side}", hip, knee, 0.105, CHARCOAL, f"Thigh.{side}")
        add_limb(f"LegLower_{side}", knee, ankle, 0.078, CHARCOAL, f"Shin.{side}")
        add_sphere(f"Boot_{side}", (sign * 0.19, -0.12, 0.13), (0.13, 0.23, 0.09), LEATHER, f"Foot.{side}")
    add_sphere("Backpack_Main", (0, 0.24, 1.35), (0.32, 0.19, 0.40), LEATHER, "Backpack_Bounce")
    add_sphere("Backpack_Flap", (0, 0.255, 1.57), (0.27, 0.205, 0.11), TERRACOTTA, "Backpack_Bounce")
    add_sphere("Rolled_Map", (0.28, 0.20, 1.54), (0.075, 0.25, 0.07), CREAM, "Backpack_Bounce")
    lantern = add_sphere("Lantern_Glow", (-0.24, 0.19, 1.20), (0.09, 0.075, 0.13), BRASS, "Backpack_Bounce")
    lantern["audio_reactive"] = True
    add_sphere("Scarf", (0, 0.08, 1.67), (0.22, 0.10, 0.07), TEAL, "Scarf_Bounce")
    create_face()


def add_camera_and_lights() -> None:
    bpy.ops.object.camera_add(location=(3.8, -7.5, 2.65))
    camera = bpy.context.object
    camera.name = "MascotPreviewCamera"
    camera.data.lens = 48
    camera.rotation_euler = (Vector((0, 0, 1.15)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = camera
    for name, location, energy, size, color in (
        ("Key_Softbox", (4, -4, 6), 520, 4.0, (1.0, 0.78, 0.59)),
        ("Fill_Softbox", (-4, -2, 3), 280, 3.5, (0.48, 0.78, 1.0)),
        ("Rim_Softbox", (0, 3, 4.5), 650, 3.0, (1.0, 0.38, 0.17)),
    ):
        bpy.ops.object.light_add(type="AREA", location=location)
        light = bpy.context.object
        light.name = name
        light.data.energy = energy
        light.data.shape = "DISK"
        light.data.size = size
        light.data.color = color
        light.rotation_euler = (Vector((0, 0, 1.3)) - light.location).to_track_quat("-Z", "Y").to_euler()
    world = bpy.context.scene.world or bpy.data.worlds.new("MascotWorld")
    bpy.context.scene.world = world
    world.color = (0.035, 0.055, 0.075)


def configure_render(scene: bpy.types.Scene, *, preview: bool) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8 if preview else 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 360 if preview else 720
    scene.render.resolution_y = 640 if preview else 1280
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "FFMPEG" if preview else "PNG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1


def animate_turntable() -> None:
    camera = bpy.data.objects["MascotPreviewCamera"]
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, FPS * 3
    center = Vector((0, 0, 1.18))
    for frame in range(1, scene.frame_end + 1, 3):
        angle = 0.20 + (frame - 1) / (scene.frame_end - 1) * math.radians(42)
        camera.location = (math.sin(angle) * 7.5, -math.cos(angle) * 7.5, 2.7)
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.keyframe_insert(data_path="location", frame=frame)
        camera.keyframe_insert(data_path="rotation_euler", frame=frame)
    for curve in camera.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "BEZIER"


def build() -> Path:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras,
                       bpy.data.lights, bpy.data.armatures):
        for datablock in list(datablocks):
            if datablock.users == 0:
                datablocks.remove(datablock)
    global INK, CREAM, WHITE, CHARCOAL, TERRACOTTA, TEAL, LEATHER, BRASS, EYE, RIG
    INK = make_material("Ink | deep charcoal", PALETTE["ink"], roughness=1)
    CREAM = make_material("Porcelain | warm cream", PALETTE["cream"])
    WHITE = make_material("Eye glint | ivory", PALETTE["white"], roughness=0.25)
    CHARCOAL = make_material("Flexible limbs | charcoal", PALETTE["charcoal"])
    TERRACOTTA = make_material("Signature | terracotta", PALETTE["terracotta"])
    TEAL = make_material("Signature | deep teal", PALETTE["teal"])
    LEATHER = make_material("Backpack | worn leather", PALETTE["leather"])
    BRASS = make_material("Lantern | brass glow", PALETTE["brass"], roughness=0.3, emission=0.8)
    EYE = make_material("Eyes | soft black", PALETTE["eye"], roughness=0.22)
    RIG = create_armature()
    create_character()
    add_camera_and_lights()
    scene = bpy.context.scene
    configure_render(scene, preview=True)
    animate_turntable()
    scene.render.filepath = str(PREVIEW_PATH)
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    bpy.ops.render.render(animation=True)
    if not PREVIEW_PATH.is_file() or PREVIEW_PATH.stat().st_size < 10_000:
        raise RuntimeError(f"Blender did not produce the expected preview at {PREVIEW_PATH}")
    return BLEND_PATH


if __name__ == "__main__":
    result = build()
    print(f"Mascot rig saved: {result}")
    print(f"Turntable preview saved: {PREVIEW_PATH}")
