import argparse
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from blender_scene import add_area_light, add_cube, add_sphere, add_torus, material


SETS = ("Studio", "Space", "History", "Lab")
ACTIONS = ("Idle", "Talking", "Walking", "Surprised")


def verify_library():
    for name in ("Character", "Lighting", *(f"Set_{name}" for name in SETS)):
        if bpy.data.collections.get(name) is None:
            raise RuntimeError(f"Asset library is missing collection {name}.")
    for name in ACTIONS:
        action = bpy.data.actions.get(name)
        if action is None or action.frame_range[1] <= action.frame_range[0]:
            raise RuntimeError(f"Asset library is missing animated action {name}.")
    mouth = bpy.data.objects.get("CharacterMouth")
    if mouth is None or mouth.data.shape_keys is None:
        raise RuntimeError("Character is missing mouth shape keys.")
    for name in ("Closed", "Open_Mid", "Open_Wide"):
        if mouth.data.shape_keys.key_blocks.get(name) is None:
            raise RuntimeError(f"Character is missing mouth key {name}.")
    unpacked = [
        image.name for image in bpy.data.images
        if image.source == "FILE" and not image.packed_file
    ]
    if unpacked:
        raise RuntimeError(f"Unpacked image textures: {unpacked}")
    print("[Assets] Verified rig, four actions, mouth keys, four sets and packed textures.")


def move_to_collection(objects, collection):
    for obj in objects:
        for owner in list(obj.users_collection):
            owner.objects.unlink(obj)
        collection.objects.link(obj)


def attach_to_bone(obj, rig, bone):
    world = obj.matrix_world.copy()
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone.name
    obj.matrix_world = world


def add_face(rig):
    head = next((bone for bone in rig.data.bones if "head" in bone.name.lower()), None)
    if head is None:
        raise RuntimeError("Authored rig does not expose a head bone for lip-sync.")
    head_points = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        group = obj.vertex_groups.get(head.name)
        if group is None:
            continue
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        head_points.extend(
            evaluated.matrix_world @ evaluated.data.vertices[vertex.index].co
            for vertex in obj.data.vertices
            if any(item.group == group.index and item.weight > 0.5 for item in vertex.groups)
        )
    if not head_points:
        raise RuntimeError("Cannot locate the authored head surface for facial features.")
    left, right = min(p.x for p in head_points), max(p.x for p in head_points)
    bottom, top = min(p.z for p in head_points), max(p.z for p in head_points)
    front = min(p.y for p in head_points) - 0.008
    width, height = right - left, top - bottom
    center = Vector(((left + right) / 2, front, bottom + height * 0.34))
    radius = width * 0.17
    vertices = [(0, 0, 0)] + [
        (radius * math.cos(index * math.tau / 20), 0,
         radius * 0.08 * math.sin(index * math.tau / 20))
        for index in range(20)
    ]
    faces = [(0, index + 1, (index + 1) % 20 + 1) for index in range(20)]
    mesh = bpy.data.meshes.new("MouthMesh")
    mesh.from_pydata(vertices, [], faces)
    mouth = bpy.data.objects.new("CharacterMouth", mesh)
    bpy.context.collection.objects.link(mouth)
    mouth.location = center
    mesh.materials.append(material("Mouth interior", (0.025, 0.008, 0.018, 1)))
    mouth.shape_key_add(name="Closed")
    for name, opening in (("Open_Mid", 0.45), ("Open_Wide", 0.9)):
        key = mouth.shape_key_add(name=name)
        for index, point in enumerate(key.data):
            if index:
                point.co.z = radius * opening * math.sin((index - 1) * math.tau / 20)
    bpy.context.view_layer.update()
    attach_to_bone(mouth, rig, head)
    eye_white = material("Eye whites", (0.95, 0.95, 0.9, 1))
    pupil_material = material("Pupils", (0.015, 0.02, 0.03, 1))
    for side in (-1, 1):
        x = center.x + side * width * 0.22
        z = bottom + height * 0.63
        eye = add_sphere(
            f"Eye {side}", (x, front, z),
            (width * 0.15, width * 0.08, height * 0.13), eye_white, 1,
        )
        pupil = add_sphere(
            f"Pupil {side}", (x, front - width * 0.075, z),
            (width * 0.065, width * 0.025, height * 0.07), pupil_material, 1,
        )
        bpy.context.view_layer.update()
        attach_to_bone(eye, rig, head)
        attach_to_bone(pupil, rig, head)


def bake_gesture(rig, source, name, surprised=False):
    scene = bpy.context.scene
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    start, end = source.frame_range
    for frame in range(1, 49):
        rig.animation_data.action = source
        scene.frame_set(int(start + (frame - 1) % max(1, end - start)))
        poses = {bone.name: bone.matrix_basis.copy() for bone in rig.pose.bones}
        rig.animation_data.action = action
        for bone in rig.pose.bones:
            bone.matrix_basis = poses[bone.name]
            if "head" in bone.name.lower():
                angle = (
                    -0.22 * math.sin(math.pi * (frame - 1) / 47)
                    if surprised else 0.07 * math.sin(frame * math.tau / 24)
                )
                bone.matrix_basis = bone.matrix_basis @ Matrix.Rotation(angle, 4, "X")
            if "upperarm" in bone.name.lower().replace("_", ""):
                side = -1 if bone.head.x < 0 else 1
                angle = side * (
                    0.45 if surprised else 0.12 * math.sin(frame * math.tau / 36)
                )
                bone.matrix_basis = bone.matrix_basis @ Matrix.Rotation(angle, 4, "Z")
            bone.keyframe_insert("location", frame=frame, group=bone.name)
            rotation = "rotation_quaternion" if bone.rotation_mode == "QUATERNION" else "rotation_euler"
            bone.keyframe_insert(rotation, frame=frame, group=bone.name)
            bone.keyframe_insert("scale", frame=frame, group=bone.name)
    return action


def build_library(source_path):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    character = bpy.data.collections.new("Character")
    bpy.context.scene.collection.children.link(character)
    with bpy.data.libraries.load(source_path, link=False) as (source, target):
        target.objects = source.objects
        target.actions = source.actions
    imported = [obj for obj in target.objects if obj is not None]
    move_to_collection(imported, character)
    rigs = [obj for obj in imported if obj.type == "ARMATURE"]
    if len(rigs) != 1:
        raise RuntimeError("Expected one armature in the pinned character source.")
    rig = rigs[0]
    rig.name = "CharacterRig"
    rig.animation_data_clear()
    rig.animation_data_create()
    source_idle = bpy.data.actions.get("idle")
    source_walk = bpy.data.actions.get("walk")
    if source_idle is None or source_walk is None:
        raise RuntimeError("Authored character does not contain idle/walk actions.")
    for source_action, name in ((source_idle, "Idle"), (source_walk, "Walking")):
        action = source_action.copy()
        action.name = name
        action.use_fake_user = True
    bake_gesture(rig, source_idle, "Talking")
    bake_gesture(rig, source_idle, "Surprised", surprised=True)
    rig.animation_data.action = bpy.data.actions["Idle"]
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    for obj in imported:
        for modifier in obj.modifiers:
            if modifier.type == "SUBSURF":
                modifier.levels = 0
                modifier.render_levels = 0
    previous_objects = set(bpy.data.objects)
    add_face(rig)
    move_to_collection(set(bpy.data.objects) - previous_objects, character)

    skin = material("Warm handmade clay", (0.75, 0.38, 0.18, 1), textured=True)
    shirt = material("Blue clay shirt", (0.035, 0.25, 0.5, 1), textured=True)
    trousers = material("Indigo clay trousers", (0.035, 0.065, 0.16, 1))
    for obj in imported:
        if obj.type == "MESH":
            obj.data.materials.clear()
            obj.data.materials.append(skin)
            obj.data.materials.append(shirt)
            obj.data.materials.append(trousers)
            for polygon in obj.data.polygons:
                polygon.use_smooth = True
                if 0.94 < polygon.center.z < 1.4 and abs(polygon.center.x) < 0.24:
                    polygon.material_index = 1
                elif 0.2 < polygon.center.z <= 0.94:
                    polygon.material_index = 2

    anchor = bpy.data.objects.new("CharacterRoot", None)
    character.objects.link(anchor)
    bounds = [
        obj.matrix_world @ Vector(corner)
        for obj in imported if obj.type == "MESH" for corner in obj.bound_box
    ]
    bottom = min(point.z for point in bounds)
    height = max(point.z for point in bounds) - bottom
    scale = 2.8 / max(height, 0.01)
    for obj in imported:
        if obj.parent is None:
            obj.parent = anchor
    anchor.scale = (scale,) * 3
    anchor.location.z = -bottom * scale

    colors = (
        (0.1, 0.23, 0.32, 1), (0.06, 0.08, 0.2, 1),
        (0.5, 0.3, 0.12, 1), (0.1, 0.35, 0.27, 1),
    )
    accent = material("Gold clay accents", (0.95, 0.65, 0.12, 1))
    for index, name in enumerate(SETS):
        collection = bpy.data.collections.new(f"Set_{name}")
        bpy.context.scene.collection.children.link(collection)
        previous_objects = set(bpy.data.objects)
        clay = material(f"{name} clay", colors[index], textured=True)
        add_cube(f"{name} floor", (0, 0, -0.18), (12, 12, 0.3), clay)
        add_cube(f"{name} backdrop", (0, 3.8, 3), (12, 0.3, 7), clay)
        if name == "Space":
            add_sphere("Planet", (1.7, 2.6, 3.3), (0.8,) * 3, accent, 2)
            add_torus("Planet rings", (1.7, 2.6, 3.3), 1.1, 0.06, accent, (0.3, 0.2, 0))
        elif name == "History":
            for x in (-2.4, 2.4):
                add_cube("Temple pillar", (x, 2.8, 1.5), (0.7, 0.7, 3), accent)
            add_cube("Temple lintel", (0, 2.8, 3.2), (5.8, 1, 0.5), accent)
        elif name == "Lab":
            add_cube("Lab table", (1.8, 2.2, 1), (2.1, 1.2, 0.2), accent)
            for x in (1.3, 2.2):
                add_sphere("Experiment flask", (x, 2.2, 1.5), (0.25, 0.25, 0.4), accent, 2)
        else:
            add_torus("Studio arch", (0, 3.3, 2), 2.7, 0.13, accent, (math.pi / 2, 0, 0))
        move_to_collection(set(bpy.data.objects) - previous_objects, collection)
        collection.hide_render = name != "Studio"

    lighting = bpy.data.collections.new("Lighting")
    bpy.context.scene.collection.children.link(lighting)
    previous_objects = set(bpy.data.objects)
    add_area_light("Soft key", (-4, -5, 6), (0, 0, 1.4), (1, 0.84, 0.7), 600, 5)
    add_area_light("Soft fill", (4, -2, 4), (0, 0, 1.4), (0.65, 0.8, 1), 250, 4)
    add_area_light("Warm rim", (0, 3, 5), (0, 0, 1.4), (1, 0.7, 0.4), 450, 3)
    for index, location in enumerate(((0, -8, 2.3), (-1.6, -8, 2.4), (1.6, -8, 2.2))):
        bpy.ops.object.camera_add(location=location)
        camera = bpy.context.object
        camera.name = f"PortraitCamera{index}"
        camera.rotation_euler = (Vector((0, 0, 1.5)) - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.lens = 58
    move_to_collection(set(bpy.data.objects) - previous_objects, lighting)
    bpy.ops.file.pack_all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.verify_only:
        bpy.ops.wm.open_mainfile(filepath=args.output)
    else:
        build_library(args.source)
    verify_library()
    if not args.verify_only:
        bpy.ops.wm.save_as_mainfile(filepath=args.output, compress=True)


if __name__ == "__main__":
    main()
