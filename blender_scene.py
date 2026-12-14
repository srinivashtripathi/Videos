import argparse
import json
import math
import random
import sys

import bpy
from mathutils import Vector


PALETTE = {
    "cyan": (0.02, 0.72, 0.95, 1),
    "blue": (0.06, 0.2, 0.72, 1),
    "gold": (1.0, 0.48, 0.06, 1),
    "purple": (0.46, 0.12, 0.86, 1),
    "white": (0.82, 0.93, 1.0, 1),
}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=int, default=5)
    values = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return parser.parse_args(values)


def material(name, color):
    mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = color
    return mat


def assign_material(obj, mat):
    obj.data.materials.append(mat)
    obj.color = mat.diffuse_color
    return obj


def smooth(obj):
    if obj.type == "MESH":
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
    return obj


def add_sphere(name, location, scale, mat, subdivisions=2):
    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=subdivisions,
        radius=1,
        location=location,
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    assign_material(obj, mat)
    return smooth(obj)


def add_torus(name, location, major_radius, minor_radius, mat, rotation=(0, 0, 0)):
    bpy.ops.mesh.primitive_torus_add(
        major_segments=64,
        minor_segments=12,
        major_radius=major_radius,
        minor_radius=minor_radius,
        location=location,
        rotation=rotation,
    )
    obj = bpy.context.object
    obj.name = name
    assign_material(obj, mat)
    return smooth(obj)


def add_cube(name, location, scale, mat, bevel=0.15):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    assign_material(obj, mat)
    if bevel:
        modifier = obj.modifiers.new("Soft machined edges", "BEVEL")
        modifier.width = bevel
        modifier.segments = 3
    return obj


def animate_rotation(obj, end_frame, axis=2, turns=1):
    obj.rotation_euler[axis] = 0
    obj.keyframe_insert(data_path="rotation_euler", frame=1)
    obj.rotation_euler[axis] = math.tau * turns
    obj.keyframe_insert(data_path="rotation_euler", frame=end_frame)
    if obj.animation_data and obj.animation_data.action:
        for curve in getattr(obj.animation_data.action, "fcurves", ()):
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"


def animate_orbit(obj, end_frame, radius, height, phase):
    for frame, angle in (
        (1, phase),
        (end_frame // 2, phase + math.pi),
        (end_frame, phase + math.tau),
    ):
        obj.location = (
            radius * math.cos(angle),
            radius * math.sin(angle),
            height + 0.45 * math.sin(angle * 2),
        )
        obj.keyframe_insert(data_path="location", frame=frame)
    if obj.animation_data and obj.animation_data.action:
        for curve in getattr(obj.animation_data.action, "fcurves", ()):
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"


def add_text(text, location, size, mat):
    bpy.ops.object.text_add(location=location, rotation=(math.pi / 2, 0, 0))
    obj = bpy.context.object
    obj.name = "3D subject label"
    obj.data.body = text
    obj.data.align_x = "CENTER"
    obj.data.size = size
    obj.data.extrude = 0.015
    obj.data.bevel_depth = 0.006
    assign_material(obj, mat)
    obj.location.z -= 1.2
    obj.keyframe_insert(data_path="location", frame=1)
    obj.location.z += 0.3
    obj.keyframe_insert(data_path="location", frame=32)
    return obj


def focus_for_prompt(prompt):
    text = prompt.lower()
    groups = (
        (("gravity", "spacetime", "space-time", "planet", "orbit", "galaxy", "black hole", "earth"), "GRAVITY"),
        (("atom", "electron", "proton", "molecule", "quantum", "chemical"), "ATOMIC"),
        (("brain", "neuron", "memory", "mind"), "NEURAL"),
        (("ocean", "water", "wave", "ice", "sea"), "OCEAN"),
        (("dinosaur", "fossil", "extinction"), "PREHISTORY"),
        (("pyramid", "temple", "ancient", "history", "empire"), "HISTORY"),
        (("number", "equation", "geometry", "mathematics", "math"), "MATHEMATICS"),
    )
    for keywords, label in groups:
        if any(keyword in text for keyword in keywords):
            return label, keywords[0]
    return "SCIENCE", "science"


def build_subject(kind, mats, end_frame):
    cyan, blue, gold, purple, white = mats
    if kind == "gravity":
        primary = add_sphere("Planet", (0, 0, 0), (2.6, 2.6, 2.6), blue, 4)
        add_torus("Orbital path", (0, 0, 0), 4.1, 0.045, cyan, (math.pi / 2, 0, 0))
        add_torus("Gravity lens", (0, 0, 0), 3.2, 0.08, gold)
        moon = add_sphere("Orbiting moon", (4.1, 0, 0), (0.48, 0.48, 0.48), white, 3)
        animate_orbit(moon, end_frame, 4.1, 0, 0)
        add_sphere("Far moon", (-3.4, 0.4, 1.1), (0.23, 0.23, 0.23), gold, 2)
    elif kind == "atomic":
        primary = add_sphere("Atomic nucleus", (0, 0, 0), (0.95, 0.95, 0.95), gold, 3)
        for index, rotation in enumerate(((0, 0, 0), (0.9, 0.7, 0.5), (1.5, 0.2, 1.2))):
            orbit = add_torus(
                f"Electron orbital {index + 1}",
                (0, 0, 0),
                3.1 + index * 0.35,
                0.035,
                (cyan, purple, white)[index],
                rotation,
            )
            animate_rotation(orbit, end_frame, axis=2, turns=1)
            electron = add_sphere(
                f"Electron {index + 1}",
                (3.1 + index * 0.35, 0, 0),
                (0.22, 0.22, 0.22),
                (cyan, purple, white)[index],
            )
            animate_orbit(electron, end_frame, 3.1 + index * 0.35, 0, index * 1.7)
    elif kind == "neural":
        primary = add_sphere("Neuron core", (0, 0, 0), (1.35, 1.35, 1.35), purple, 3)
        random.seed(41)
        for index in range(14):
            angle = math.tau * index / 14
            start = (1.2 * math.cos(angle), 1.2 * math.sin(angle), 0)
            end = (4.1 * math.cos(angle), 4.1 * math.sin(angle), random.uniform(-1.3, 1.3))
            node = add_sphere(f"Neural node {index}", end, (0.24, 0.24, 0.24), cyan, 1)
            animate_rotation(node, end_frame, axis=2, turns=0.1)
            direction = Vector(end) - Vector(start)
            midpoint = (Vector(end) + Vector(start)) / 2
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=12,
                radius=0.045,
                depth=direction.length,
                location=midpoint,
            )
            strand = bpy.context.object
            strand.name = "Neural connection"
            strand.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
            assign_material(strand, gold if index % 3 == 0 else blue)
        primary.scale.z = 1.15
    elif kind == "ocean":
        primary = add_sphere("Ocean world", (0, 0, 0), (2.7, 2.7, 2.7), cyan, 4)
        for index in range(4):
            ring = add_torus(
                f"Wave ring {index}",
                (0, 0, 0.25 * index - 0.4),
                3.2 + index * 0.5,
                0.05 + index * 0.01,
                (blue, cyan, white, gold)[index],
                (0.2 * index, 0.1 * index, 0),
            )
            animate_rotation(ring, end_frame, axis=2, turns=0.18)
    elif kind == "history":
        primary = add_cube("Ancient monument base", (0, 0, -0.5), (4.8, 3.0, 1.0), gold)
        for level in range(4):
            size = 3.6 - level * 0.72
            block = add_cube(
                f"Monument tier {level + 1}",
                (0, 0, level * 0.78),
                (size, size * 0.82, 0.9),
                (gold, white, cyan, purple)[level],
                bevel=0.08,
            )
            block.rotation_euler.z = level * 0.12
        primary.rotation_euler.z = 0.08
    elif kind == "mathematics":
        primary = add_torus("Geometric core", (0, 0, 0), 2.25, 0.42, cyan)
        cube = add_cube("Rotating polyhedron", (0, 0, 0), (2.4, 2.4, 2.4), purple)
        cube.rotation_euler = (0.45, 0.5, 0.25)
        animate_rotation(cube, end_frame, axis=2, turns=1)
        add_sphere("Center point", (0, 0, 0), (0.75, 0.75, 0.75), gold, 3)
    else:
        primary = add_sphere("Scientific subject", (0, 0, 0), (2.3, 2.3, 2.3), blue, 3)
        for index, color in enumerate((cyan, gold, purple)):
            ring = add_torus(
                f"Motion ring {index}",
                (0, 0, 0),
                3.2 + index * 0.55,
                0.055,
                color,
                (math.pi / 2, index * 0.45, index * 0.7),
            )
            animate_rotation(ring, end_frame, axis=index % 3, turns=1 if index % 2 == 0 else -1)

    animate_rotation(primary, end_frame, axis=2, turns=0.25)
    return primary


def create_scene(scene_data, output_path, duration):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    prompt = scene_data.get("image_prompt", "")
    motion = scene_data.get("motion_prompt", "")
    label, kind = focus_for_prompt(f"{prompt} {motion}")
    end_frame = max(72, int(duration * 24))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 720
    scene.render.resolution_y = 1280
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = end_frame
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = output_path
    scene.render.film_transparent = False
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"

    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "MATERIAL"
    shading.background_type = "WORLD"
    shading.show_shadows = True
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    if hasattr(shading, "cavity_ridge_factor"):
        shading.cavity_ridge_factor = 1.4
    if hasattr(shading, "cavity_valley_factor"):
        shading.cavity_valley_factor = 1.2
    if hasattr(shading, "show_specular_highlight"):
        shading.show_specular_highlight = True
    studio_lights = list(bpy.context.preferences.studio_lights)
    if studio_lights:
        preferred = next((light.name for light in studio_lights if light.name == "paint.sl"), None)
        shading.studio_light = preferred or studio_lights[0].name

    scene.world.color = (0.004, 0.008, 0.025)
    mats = [material(name, color) for name, color in PALETTE.items()]
    build_subject(kind, mats, end_frame)

    random.seed(2026)
    stars = []
    for index in range(42):
        x = random.uniform(-8, 8)
        z = random.uniform(-11, 11)
        y = random.uniform(3.5, 7)
        star = add_sphere(
            f"Background star {index}",
            (x, y, z),
            (0.035, 0.035, 0.035),
            mats[4] if index % 4 else mats[2],
            1,
        )
        stars.append(star)
    bpy.ops.object.select_all(action="DESELECT")
    for star in stars:
        star.select_set(True)
    bpy.context.view_layer.objects.active = stars[0]
    bpy.ops.object.join()

    add_text(label, (0, -5.2, -4.4), 0.72, mats[4])

    bpy.ops.object.camera_add(location=(0, -19, 3.2))
    camera = bpy.context.object
    camera.name = "Animated portrait camera"
    target = Vector((0, 0, -0.4))
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = 47
    scene.camera = camera
    camera.keyframe_insert(data_path="location", frame=1)
    camera.location.x = 0.35
    camera.location.y = -17.8
    camera.keyframe_insert(data_path="location", frame=end_frame)
    if camera.animation_data and camera.animation_data.action:
        for curve in getattr(camera.animation_data.action, "fcurves", ()):
            for point in curve.keyframe_points:
                point.interpolation = "BEZIER"

    scene.render.use_file_extension = True
    scene.frame_set(1)
    bpy.ops.render.render(animation=True)


def main():
    args = arguments()
    with open(args.input_json, encoding="utf-8") as scene_file:
        scene_data = json.load(scene_file)
    create_scene(scene_data, args.output, args.duration)


if __name__ == "__main__":
    main()
