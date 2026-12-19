"""Blender headless renderer for 3D explainer episodes."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLENDER_EXE = "blender"


def render_episode(episode_json: Path, output_dir: Path, resolution: tuple[int, int] = (1080, 1920),
                   fps: int = 30, engine: str = "CYCLES", device: str = "CPU",
                   samples: int = 64, denoising: bool = True) -> Path:
    """Render an episode using Blender headless."""

    episode = json.loads(episode_json.read_text(encoding="utf-8"))
    episode_id = episode["episode_id"]

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / f"{episode_id}_frames"
    frames_dir.mkdir(exist_ok=True)

    # Generate Blender Python script
    script = generate_blender_script(episode, frames_dir, resolution, fps, engine, device, samples, denoising)

    script_path = output_dir / f"render_{episode_id}.py"
    script_path.write_text(script, encoding="utf-8")

    # Run Blender
    cmd = [
        BLENDER_EXE, "-b", "-P", str(script_path),
        "--", "--engine", engine, "--device", device,
        "--samples", str(samples), "--denoising", str(denoising).lower()
    ]

    print(f"[Renderer] Running Blender for {episode_id}...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

    if result.returncode != 0:
        print(f"[Renderer] Blender failed:\n{result.stderr}")
        raise RuntimeError(f"Blender rendering failed with code {result.returncode}")

    print(f"[Renderer] Frames written to {frames_dir}")
    return frames_dir


def generate_blender_script(episode: dict, frames_dir: Path, resolution: tuple[int, int],
                            fps: int, engine: str, device: str, samples: int, denoising: bool) -> str:
    """Generate the Blender Python script for rendering."""

    width, height = resolution
    max_end = max(beat["start"] + beat["duration"] for beat in episode["beats"])
    total_frames = int(max_end * fps) + 1

    assets_code = ""
    for asset in episode["assets"]:
        assets_code += f'''
# Load asset: {asset["id"]}
bpy.ops.import_scene.gltf(filepath="{asset["uri"]}")
'''

    beat_code = ""
    for beat in episode["beats"]:
        start_frame = int(beat["start"] * fps)
        end_frame = int((beat["start"] + beat["duration"]) * fps)

        beat_code += f'''
# Beat: {beat["id"]} (frames {start_frame}-{end_frame})
def beat_{beat["id"]}(frame):
    if {start_frame} <= frame < {end_frame}:
'''
        for action in beat["actions"]:
            action_code = generate_action_code(action, beat, fps)
            beat_code += f"        {action_code}\n"

    utility_functions = '''
def get_object(name):
    return bpy.data.objects.get(name)

def get_part(obj, part_name):
    if obj and part_name in obj.children:
        return obj.children[part_name]
    return bpy.data.objects.get(part_name)

def show_parts(parent_name, part_names):
    parent = get_object(parent_name)
    if not parent:
        return
    for part_name in part_names:
        part = get_part(parent, part_name)
        if part:
            part.hide_viewport = False
            part.hide_render = False

def hide_parts(parent_name, part_names):
    parent = get_object(parent_name)
    if not parent:
        return
    for part_name in part_names:
        part = get_part(parent, part_name)
        if part:
            part.hide_viewport = True
            part.hide_render = True

def highlight_parts(parent_name, part_names):
    parent = get_object(parent_name)
    if not parent:
        return
    mat = bpy.data.materials.new(name="HighlightMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Emission Color"].default_value = (1, 1, 0, 1)
        bsdf.inputs["Emission Strength"].default_value = 2.0
    for part_name in part_names:
        part = get_part(parent, part_name)
        if part and part.data.materials:
            part.data.materials[0] = mat

def explode_parts(parent_name, part_names):
    parent = get_object(parent_name)
    if not parent:
        return
    for i, part_name in enumerate(part_names):
        part = get_part(parent, part_name)
        if part:
            part.keyframe_insert(data_path="location", frame=bpy.context.scene.frame_current)
            offset = [(i - len(part_names)/2) * 2, 0, i * 0.5]
            part.location = (part.location[0] + offset[0], part.location[1] + offset[1], part.location[2] + offset[2])
            part.keyframe_insert(data_path="location", frame=bpy.context.scene.frame_current + 30)

def cutaway_plane(parent_name, plane, part_names):
    parent = get_object(parent_name)
    if not parent:
        return
    plane_obj = bpy.data.objects.new("CutawayPlane", None)
    bpy.context.collection.objects.link(plane_obj)
    if plane == "sagittal":
        plane_obj.rotation_euler = (0, 1.5708, 0)
    elif plane == "coronal":
        plane_obj.rotation_euler = (1.5708, 0, 0)
    plane_obj.scale = (10, 10, 10)

    for part_name in part_names:
        part = get_part(parent, part_name)
        if part:
            mod = part.modifiers.new(name="Cutaway", type='BOOLEAN')
            mod.object = plane_obj
            mod.operation = 'DIFFERENCE'
            mod.solver = 'EXACT'

def move_parts(parent_name, part_names, position, duration):
    parent = get_object(parent_name)
    if not parent:
        return
    frames = int(duration * bpy.context.scene.render.fps)
    for part_name in part_names:
        part = get_part(parent, part_name)
        if part:
            part.keyframe_insert(data_path="location", frame=bpy.context.scene.frame_current)
            part.location = position
            part.keyframe_insert(data_path="location", frame=bpy.context.scene.frame_current + frames)

def rotate_parts(parent_name, part_names, rotation):
    parent = get_object(parent_name)
    if not parent:
        return
    for part_name in part_names:
        part = get_part(parent, part_name)
        if part:
            part.keyframe_insert(data_path="rotation_euler", frame=bpy.context.scene.frame_current)
            part.rotation_euler = rotation
            part.keyframe_insert(data_path="rotation_euler", frame=bpy.context.scene.frame_current + 30)

def create_particle_path(parent_name, from_part, to_part):
    parent = get_object(parent_name)
    if not parent:
        return
    from_obj = get_part(parent, from_part)
    to_obj = get_part(parent, to_part)
    if not from_obj or not to_obj:
        return
    curve_data = bpy.data.curves.new(name="ParticlePath", type='CURVE')
    curve_data.dimensions = '3D'
    spline = curve_data.splines.new('BEZIER')
    spline.bezier_points.add(1)
    spline.bezier_points[0].co = from_obj.location
    spline.bezier_points[1].co = to_obj.location
    spline.bezier_points[0].handle_right_type = 'AUTO'
    spline.bezier_points[1].handle_left_type = 'AUTO'

    path_obj = bpy.data.objects.new("ParticlePath", curve_data)
    bpy.context.collection.objects.link(path_obj)

    sphere = bpy.data.objects.new("Particle", bpy.data.meshes.new("SphereMesh"))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05)
    sphere = bpy.context.active_object
    sphere.parent = path_obj
    constraint = sphere.constraints.new('FOLLOW_PATH')
    constraint.target = path_obj
    constraint.use_curve_follow = True
    constraint.keyframe_insert(data_path="offset_factor", frame=bpy.context.scene.frame_current)
    constraint.offset_factor = 1.0
    constraint.keyframe_insert(data_path="offset_factor", frame=bpy.context.scene.frame_current + 60)

def create_label(anchor_name, text):
    anchor = bpy.data.objects.get(anchor_name)
    if not anchor:
        return
    bpy.ops.object.text_add(location=anchor.location + (0, 0, 1))
    txt = bpy.context.active_object
    txt.data.body = text
    txt.data.size = 0.3
    txt.data.align_x = 'CENTER'
    mat = bpy.data.materials.new(name=f"LabelMat_{text}")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (1, 1, 1, 1)
    txt.data.materials.append(mat)
    txt.parent = anchor

def set_camera_preset(preset):
    camera = bpy.context.scene.camera
    if not camera:
        return
    presets = {
        "wide": {"location": (0, -10, 5), "rotation": (1.1, 0, 0)},
        "nozzle_closeup": {"location": (0, -2, 0.5), "rotation": (1.3, 0, 0)},
        "mouthpiece_view": {"location": (0, -1, 1), "rotation": (1.0, 0, 0)},
        "lungs_view": {"location": (0, -3, 2), "rotation": (0.8, 0, 0)},
        "orbit_view": {"location": (8, -8, 6), "rotation": (0.9, 0, 0.7)},
        "northern_summer": {"location": (6, -6, 8), "rotation": (0.6, 0, 0.5)},
        "northern_winter": {"location": (-6, 6, 8), "rotation": (0.6, 0, -0.5)},
        "close_earth_sun": {"location": (3, -3, 4), "rotation": (0.8, 0, 0.3)},
        "wide_orbit": {"location": (12, -12, 10), "rotation": (0.7, 0, 0.5)},
        "wide_cell": {"location": (0, -8, 3), "rotation": (1.2, 0, 0)},
    }
    if preset in presets:
        p = presets[preset]
        camera.location = p["location"]
        camera.rotation_euler = p["rotation"]
        camera.keyframe_insert(data_path="location", frame=bpy.context.scene.frame_current)
        camera.keyframe_insert(data_path="rotation_euler", frame=bpy.context.scene.frame_current)
'''

    script = f'''import bpy
import math
import sys

# Scene setup
bpy.context.scene.render.resolution_x = {width}
bpy.context.scene.render.resolution_y = {height}
bpy.context.scene.render.fps = {fps}
bpy.context.scene.frame_start = 0
bpy.context.scene.frame_end = {total_frames}

# Render engine settings
bpy.context.scene.render.engine = '{engine}'
if '{engine}' == 'CYCLES':
    bpy.context.scene.cycles.device = '{device}'
    bpy.context.scene.cycles.samples = {samples}
    if {str(denoising).lower()}:
        bpy.context.scene.cycles.use_denoising = True

# Clear default objects
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# World background
world = bpy.data.worlds.new("World")
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.05, 0.05, 0.1, 1.0)
bg.inputs[1].default_value = 1.0
bpy.context.scene.world = world

# Camera
bpy.ops.object.camera_add(location=(0, -10, 5), rotation=(1.1, 0, 0))
camera = bpy.context.active_object
camera.data.lens = 35
bpy.context.scene.camera = camera

# Key light
bpy.ops.object.light_add(type='SUN', location=(5, -5, 10), rotation=(0.5, 0.3, 0))
light = bpy.context.active_object
light.data.energy = 3.0

# Fill light
bpy.ops.object.light_add(type='AREA', location=(-5, 5, 5), rotation=(-0.5, -0.3, 0))
fill = bpy.context.active_object
fill.data.energy = 1.0
fill.data.size = 5.0

{assets_code}

# Beat actions
{beat_code}

# Utility functions
{utility_functions}

# Frame handler
def frame_handler(scene):
    frame = scene.frame_current
'''

    for beat in episode["beats"]:
        script += f"    beat_{beat['id']}(frame)\n"

    script += '''
bpy.app.handlers.frame_change_pre.append(frame_handler)

# Output settings
bpy.context.scene.render.image_settings.file_format = 'PNG'
bpy.context.scene.render.filepath = r"%s" % (r"%s/frame_####.png" % (sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "."))
''' % (frames_dir, frames_dir)

    return script


def generate_action_code(action: dict, beat: dict, fps: int) -> str:
    """Generate Blender Python code for an action."""
    action_type = action["type"]
    target = action.get("target", "")
    parts = action.get("parts", [])

    if action_type == "show":
        return f'show_parts("{target}", {parts})'
    elif action_type == "hide":
        return f'hide_parts("{target}", {parts})'
    elif action_type == "highlight":
        return f'highlight_parts("{target}", {parts})'
    elif action_type == "explode":
        return f'explode_parts("{target}", {parts})'
    elif action_type == "cutaway":
        plane = action.get("plane", "sagittal")
        return f'cutaway_plane("{target}", "{plane}", {parts})'
    elif action_type == "move":
        pos = action.get("position", [0, 0, 0])
        duration = action.get("duration", beat["duration"])
        return f'move_parts("{target}", {parts}, {pos}, {duration})'
    elif action_type == "rotate":
        rot = action.get("rotation", [0, 0, 0])
        return f'rotate_parts("{target}", {parts}, {rot})'
    elif action_type == "particle_path":
        from_obj = action.get("from", "")
        to_obj = action.get("to", "")
        return f'create_particle_path("{target}", "{from_obj}", "{to_obj}")'
    elif action_type == "label":
        text = action.get("text", "")
        anchor = action.get("anchor", "")
        return f'create_label("{anchor}", "{text}")'
    elif action_type == "camera":
        preset = action.get("preset", "")
        return f'set_camera_preset("{preset}")'
    return "pass"