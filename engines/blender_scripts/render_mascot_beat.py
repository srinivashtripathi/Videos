"""Render a single mascot beat from a .blend file using Blender in background mode.

Example:
 blender --background assets/characters/mascot_rig.blend --python engines/blender_scripts/render_mascot_beat.py -- \
   --directive beat.json --output mascot_beat.mp4 --duration 4 --emotion shocked --action point_visual --transparent
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import mascot_actions  # noqa: E402

EMOTION_DEFAULT = "neutral"
ACTION_DEFAULT = "idle_explain"
CAMERA_DEFAULT = "explainer_medium"
CAMERA_PRESETS = {"hook_closeup", "explainer_medium", "action_track", "orbit_hero"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    blender_args = sys.argv[sys.argv.index("--") + 1:] if argv is None and "--" in sys.argv else (argv or [])
    parser = argparse.ArgumentParser(description="Headless vertical mascot beat renderer")
    parser.add_argument("--directive", type=Path, help="Optional JSON beat directive")
    parser.add_argument("--output", type=Path, default=Path("mascot_beat.mp4"))
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--emotion", default=EMOTION_DEFAULT)
    parser.add_argument("--action", default=ACTION_DEFAULT)
    parser.add_argument("--camera", default=CAMERA_DEFAULT)
    parser.add_argument("--rms-json", type=Path)
    parser.add_argument("--transparent", action="store_true")
    parser.add_argument("--resolution", type=int, default=720, help="Output width; height is 16:9 vertical")
    parser.add_argument("--cycles-samples", type=int, default=16)
    return parser.parse_args(blender_args)


def load_directive(path: Path | None) -> dict[str, Any]:
    if not path:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as error:
        print(f"[Mascot] Directive unavailable ({error}); using safe defaults.")
        return {}


def _set_look_at(obj: bpy.types.Object, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def setup_camera(preset: str, duration: float, fps: int) -> str:
    camera = bpy.data.objects.get("MascotPreviewCamera")
    if camera is None:
        bpy.ops.object.camera_add(location=(0, -5, 2.4))
        camera = bpy.context.object
        camera.name = "MascotPreviewCamera"
    scene = bpy.context.scene
    scene.camera = camera
    camera.data.lens = 52
    center = Vector((0, 0, 1.2))
    positions = {
        "hook_closeup": ((0, -3.25, 2.12), 62),
        "explainer_medium": ((0.15, -5.7, 2.25), 48),
        "action_track": ((-1.6, -5.1, 1.65), 46),
        "orbit_hero": ((2.5, -5.3, 2.15), 50),
    }
    preset = preset if preset in CAMERA_PRESETS else CAMERA_DEFAULT
    location, lens = positions[preset]
    camera.location = location
    camera.data.lens = lens
    _set_look_at(camera, center)
    end_frame = max(2, round(duration * fps))
    camera.keyframe_insert(data_path="location", frame=1)
    camera.keyframe_insert(data_path="rotation_euler", frame=1)
    if preset in {"hook_closeup", "orbit_hero", "action_track"}:
        start = camera.location.copy()
        if preset == "hook_closeup":
            finish = start + Vector((0, 0.25, 0.04))
        elif preset == "orbit_hero":
            finish = Vector((-2.5, -5.3, 2.15))
        else:
            finish = start + Vector((0.55, 0.0, 0.08))
        camera.location = finish
        _set_look_at(camera, center)
        camera.keyframe_insert(data_path="location", frame=end_frame)
        camera.keyframe_insert(data_path="rotation_euler", frame=end_frame)
        if camera.animation_data and camera.animation_data.action:
            for curve in camera.animation_data.action.fcurves:
                for key in curve.keyframe_points:
                    key.interpolation = "BEZIER"
                    key.handle_left_type = "AUTO_CLAMPED"
                    key.handle_right_type = "AUTO_CLAMPED"
    # EyeTarget is constrained to the mascot head so it follows the active camera target.
    target = bpy.data.objects.get("EyeTarget")
    if target is None:
        target = bpy.data.objects.new("EyeTarget", None)
        bpy.context.collection.objects.link(target)
    target.location = center
    rig = bpy.data.objects.get("MascotRig")
    if rig:
        for name in ("Eye_L", "Eye_R"):
            eye = bpy.data.objects.get(name)
            if eye and not any(c.type == "DAMPED_TRACK" for c in eye.constraints):
                constraint = eye.constraints.new("DAMPED_TRACK")
                constraint.name = "Look toward EyeTarget"
                constraint.target = target
                constraint.track_axis = "TRACK_Y"
    return preset


def configure_scene(output: Path, duration: float, fps: int, width: int, samples: int,
                    transparent: bool) -> None:
    scene = bpy.context.scene
    width = max(180, int(width))
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(4, min(32, int(samples)))
    scene.cycles.use_denoising = True
    scene.render.resolution_x = width
    scene.render.resolution_y = round(width * 16 / 9)
    scene.render.resolution_percentage = 100
    scene.render.fps = max(1, int(fps))
    scene.frame_start = 1
    scene.frame_end = max(2, round(duration * fps))
    scene.render.film_transparent = transparent
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.image_settings.color_depth = "8"
    output.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(output.resolve())
    scene.render.image_settings.file_format = "FFMPEG"
    if transparent:
        scene.render.ffmpeg.format = "WEBM"
        scene.render.ffmpeg.codec = "VP9"
        scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    else:
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.use_file_extension = True
    scene.view_settings.view_transform = "Standard"


def add_backdrop(enabled: bool) -> None:
    scene = bpy.context.scene
    if not enabled:
        scene.render.film_transparent = True
        return
    # A simple world-color sky is deterministic and does not rely on external assets.
    world = scene.world or bpy.data.worlds.new("MascotBackdrop")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (0.10, 0.23, 0.31, 1)
        background.inputs["Strength"].default_value = 0.7


def apply_props(props: Any) -> None:
    if not isinstance(props, list):
        return
    # Props are opt-in simple primitives; no generated directive content is executed as Python.
    for index, item in enumerate(props[:5]):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "spark")).lower()
        location = item.get("location", [0.8, 0.0, 2.0])
        if not isinstance(location, list) or len(location) != 3:
            location = [0.8, 0.0, 2.0]
        if kind in {"sphere", "spark", "orb"}:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, location=tuple(float(v) for v in location))
            obj = bpy.context.object
            obj.name = f"DirectiveProp_{index + 1}"
            obj.scale = (0.12, 0.12, 0.12)
            material = bpy.data.materials.new(f"DirectivePropMaterial_{index + 1}")
            material.diffuse_color = (0.2, 0.8, 1.0, 1)
            obj.data.materials.append(material)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    directive = load_directive(args.directive)
    duration = max(0.1, float(directive.get("duration", args.duration)))
    fps = max(1, int(directive.get("fps", args.fps)))
    emotion = str(directive.get("emotion", args.emotion))
    action = str(directive.get("action", args.action))
    camera = str(directive.get("camera_preset", directive.get("camera", args.camera)))
    emotion = mascot_actions.apply_emotion(emotion, 1)
    action = mascot_actions.animate_action(action, duration, fps=fps,
                                           rms_curve=mascot_actions.read_rms(args.rms_json, round(duration * fps)))
    camera = setup_camera(camera, duration, fps)
    transparent = bool(directive.get("transparent", args.transparent))
    configure_scene(args.output, duration, fps, args.resolution, args.cycles_samples, transparent)
    add_backdrop(bool(directive.get("ghibli_sky", False)))
    apply_props(directive.get("props"))
    bpy.context.scene.frame_set(1)
    print(f"[Mascot] Render {duration:.2f}s | emotion={emotion} action={action} camera={camera} transparent={transparent}")
    bpy.ops.render.render(animation=True)
    if not args.output.is_file() or args.output.stat().st_size < 2048:
        print(f"[Mascot] Render output missing or too small: {args.output}", file=sys.stderr)
        return 2
    print(f"[Mascot] Saved {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # Blender CLI should fail clearly for unrecoverable render errors, but argument
        # and directive mistakes are normalized to the documented safe defaults above.
        print(f"[Mascot] Rendering failed: {error}", file=sys.stderr)
        raise
