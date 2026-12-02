"""Reusable keyframe-based mascot actions, expression controls, and RMS response.

This module is imported inside Blender's Python runtime.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import bpy

FPS_DEFAULT = 30
EMOTIONS = {"neutral", "curious", "shocked", "scared", "happy", "smug", "mind_blown"}
ACTIONS = {"idle_explain", "sprint_run", "point_visual", "dramatic_reveal", "look_behind_panic"}


def _object(name: str) -> bpy.types.Object | None:
    return bpy.data.objects.get(name)


def _bone(name: str) -> bpy.types.PoseBone | None:
    rig = bpy.data.objects.get("MascotRig")
    return rig.pose.bones.get(name) if rig and rig.pose else None


def _key(obj: bpy.types.Object | None, frame: int, data_path: str = "rotation_euler") -> None:
    if obj:
        obj.keyframe_insert(data_path=data_path, frame=frame, group="Mascot Actions")


def _key_bone(name: str, frame: int, *, location: bool = False) -> None:
    bone = _bone(name)
    if bone:
        bone.keyframe_insert(data_path="location" if location else "rotation_euler", frame=frame, group="Mascot Actions")


def _set_bone_rotation(name: str, xyz: tuple[float, float, float], frame: int) -> None:
    bone = _bone(name)
    if bone:
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = xyz
        _key_bone(name, frame)


def apply_emotion(emotion: str, frame: int = 1) -> str:
    """Set facial controls using transform keys and the mouth's expression shape keys."""
    emotion = emotion if emotion in EMOTIONS else "neutral"
    expressions: dict[str, tuple[float, float, float, float]] = {
        "neutral": (0.0, 0.0, 0.0, 0.0),
        "curious": (0.0, 0.12, 0.0, 0.0),
        "shocked": (0.0, 0.0, 1.0, 0.0),
        "scared": (0.0, 0.0, 0.8, 0.0),
        "happy": (1.0, 0.0, 0.0, 0.0),
        "smug": (0.55, 0.0, 0.0, 0.0),
        "mind_blown": (0.0, 0.0, 1.0, 0.0),
    }
    smile, frown, open_mouth, _ = expressions[emotion]
    mouth = _object("Mouth")
    if mouth and mouth.data.shape_keys:
        for key_name, value in (("Smile", smile), ("Frown", frown), ("Open", open_mouth)):
            key = mouth.data.shape_keys.key_blocks.get(key_name)
            if key:
                key.value = value
                key.keyframe_insert(data_path="value", frame=frame, group="Mascot Expressions")
    for side in ("L", "R"):
        eye = _object(f"Eye_{side}")
        brow = _object(f"Brow_{side}")
        lid = _object(f"Eyelid_{side}")
        if eye:
            factor = 1.45 if emotion in {"shocked", "scared", "mind_blown"} else 1.0
            eye.scale = (0.073 * factor, 0.046, 0.105 * factor)
            _key(eye, frame, "scale")
        if brow:
            brow.rotation_euler[1] = (-0.38 if side == "L" else 0.10) if emotion == "curious" else (0.15 if emotion in {"shocked", "scared"} else 0.0)
            _key(brow, frame)
        if lid:
            lid.scale.z = 0.01 if emotion in {"happy", "smug"} else 0.012
            _key(lid, frame, "scale")
    head = _bone("Head")
    if head:
        head.rotation_mode = "XYZ"
        head.rotation_euler.y = {"curious": 0.12, "shocked": -0.09, "scared": -0.12, "happy": 0.03,
                                 "smug": 0.08, "mind_blown": -0.15}.get(emotion, 0.0)
        _key_bone("Head", frame)
    return emotion


def _key_all_bezier() -> None:
    rig = bpy.data.objects.get("MascotRig")
    objects = [rig] if rig else []
    objects += [obj for obj in bpy.data.objects if obj.animation_data]
    for obj in objects:
        if not obj.animation_data or not obj.animation_data.action:
            continue
        for curve in obj.animation_data.action.fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "BEZIER"
                point.handle_left_type = "AUTO_CLAMPED"
                point.handle_right_type = "AUTO_CLAMPED"


def _set_action_pose(action: str, frame: int, t: float, rms: float) -> None:
    root = _bone("Root")
    spine = _bone("Spine")
    chest = _bone("Chest")
    backpack = _bone("Backpack_Bounce")
    scarf = _bone("Scarf_Bounce")
    phase = t * (13.0 if action == "sprint_run" else 3.0)
    if root:
        root.location.z = 0.08 * (0.5 + 0.5 * math.sin(phase * 2)) if action in {"sprint_run", "dramatic_reveal"} else 0.012 * math.sin(phase)
        root.keyframe_insert(data_path="location", frame=frame, group="Mascot Actions")
    if spine:
        spine.rotation_mode = "XYZ"
        spine.rotation_euler.x = {"sprint_run": 0.23, "point_visual": 0.02, "dramatic_reveal": -0.12,
                                  "look_behind_panic": 0.06}.get(action, 0.015 * math.sin(phase))
        if action == "dramatic_reveal":
            spine.rotation_euler.y = 0.12 * math.exp(-3.2 * t) * math.sin(11 * t)
        spine.keyframe_insert(data_path="rotation_euler", frame=frame, group="Mascot Actions")
    for side, sign in (("L", 1), ("R", -1)):
        arm = _bone(f"UpperArm.{side}")
        fore = _bone(f"Forearm.{side}")
        thigh = _bone(f"Thigh.{side}")
        shin = _bone(f"Shin.{side}")
        if action == "sprint_run":
            swing = math.sin(phase + (0 if side == "L" else math.pi))
            if arm:
                arm.rotation_mode = "XYZ"
                arm.rotation_euler.x = 0.85 * swing
                arm.rotation_euler.y = sign * 0.08
                _key_bone(f"UpperArm.{side}", frame)
            if fore:
                fore.rotation_mode = "XYZ"
                fore.rotation_euler.x = -0.48 - 0.22 * swing
                _key_bone(f"Forearm.{side}", frame)
            if thigh:
                thigh.rotation_mode = "XYZ"
                thigh.rotation_euler.x = 0.78 * math.sin(phase + (math.pi if side == "L" else 0))
                _key_bone(f"Thigh.{side}", frame)
            if shin:
                shin.rotation_mode = "XYZ"
                shin.rotation_euler.x = max(0, 0.72 * math.sin(phase + (math.pi if side == "L" else 0)))
                _key_bone(f"Shin.{side}", frame)
        elif action == "point_visual" and side == "L":
            if arm:
                arm.rotation_mode = "XYZ"
                arm.rotation_euler = (0.35, -0.12, -0.92)
                _key_bone(f"UpperArm.{side}", frame)
            if fore:
                fore.rotation_mode = "XYZ"
                fore.rotation_euler.x = -0.18
                _key_bone(f"Forearm.{side}", frame)
        elif action == "idle_explain":
            if arm:
                arm.rotation_mode = "XYZ"
                arm.rotation_euler.x = 0.12 * math.sin(phase + (0 if side == "L" else math.pi)) + 0.08 * rms
                arm.rotation_euler.z = sign * (0.08 + 0.05 * math.sin(phase))
                _key_bone(f"UpperArm.{side}", frame)
        if action == "look_behind_panic" and chest:
            chest.rotation_mode = "XYZ"
            chest.rotation_euler.z = 0.16 * math.exp(-4 * max(0, t - 0.22))
    if backpack:
        backpack.rotation_mode = "XYZ"
        backpack.rotation_euler.x = 0.20 * math.sin(phase - 0.65) if action == "sprint_run" else 0.025 * math.sin(phase - 0.4)
        backpack.keyframe_insert(data_path="rotation_euler", frame=frame, group="Secondary Motion")
    if scarf:
        scarf.rotation_mode = "XYZ"
        scarf.rotation_euler.x = 0.28 * math.sin(phase - 0.9) if action in {"sprint_run", "dramatic_reveal"} else 0.04 * math.sin(phase - 0.4)
        scarf.keyframe_insert(data_path="rotation_euler", frame=frame, group="Secondary Motion")
    head = _bone("Head")
    if head:
        head.rotation_mode = "XYZ"
        if action == "dramatic_reveal":
            head.rotation_euler.x = -0.22 * math.exp(-3.0 * t) * math.sin(10 * t)
        elif action == "look_behind_panic":
            head.rotation_euler.z = (0.55 if t < 0.25 else 0.55 * math.exp(-3.0 * (t - 0.25)))
        else:
            head.rotation_euler.x = 0.035 * math.sin(phase) - 0.06 * rms
        head.keyframe_insert(data_path="rotation_euler", frame=frame, group="Audio Reactive")
    mouth = _object("Mouth")
    if mouth and mouth.data.shape_keys:
        key = mouth.data.shape_keys.key_blocks.get("Open")
        if key:
            key.value = max(key.value, min(0.65, rms * 0.8))
            key.keyframe_insert(data_path="value", frame=frame, group="Audio Reactive")
    lantern = _object("Lantern_Glow")
    if lantern and lantern.data.materials:
        material = lantern.data.materials[0]
        principled = material.node_tree.nodes.get("Principled BSDF") if material.use_nodes else None
        if principled:
            socket = principled.inputs.get("Emission Strength")
            if socket:
                socket.default_value = 0.45 + 1.8 * rms


def animate_action(action: str, duration: float, *, fps: int = FPS_DEFAULT,
                   rms_curve: list[float] | None = None) -> str:
    """Bake a procedural action to Bezier keyframes and return the selected action."""
    action = action if action in ACTIONS else "idle_explain"
    fps = max(1, int(fps))
    duration = max(0.1, float(duration))
    frame_count = max(2, round(duration * fps))
    rms = rms_curve or []
    for index in range(frame_count + 1):
        frame = index + 1
        t = index / fps
        sample = rms[min(index, len(rms) - 1)] if rms else 0.0
        try:
            sample = max(0.0, min(1.0, float(sample)))
        except (TypeError, ValueError):
            sample = 0.0
        _set_action_pose(action, frame, t, sample)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = frame_count + 1
    scene.render.fps = fps
    _key_all_bezier()
    return action


def read_rms(path: str | Path | None, expected_frames: int) -> list[float]:
    if not path:
        return []
    try:
        raw: Any = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("rms", raw.get("values", []))
        if not isinstance(raw, list):
            return []
        values = [max(0.0, min(1.0, float(value))) for value in raw]
        if not values:
            return []
        if expected_frames <= 0:
            return values
        return [values[min(len(values) - 1, int(i * len(values) / expected_frames))] for i in range(expected_frames)]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        print(f"[Mascot] Could not read RMS curve ({error}); rendering without audio reactivity.")
        return []
