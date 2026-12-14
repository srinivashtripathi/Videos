import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sculta_renderer import (
    SceneSourceValidationError,
    _self_test,
    render_sculta_scene,
    validate_scene_sources,
)


VALID_SCENE = {
    "scene_index": 1,
    "sculta_geometry": (
        'stage = box(3,3,0.12,z0=-0.12) | mat("stage",color=(0.12,0.18,0.30),roughness=0.9)\n'
        'hero = sphere(0.4) | move(0,0,0.5) | mat("clay",color=(0.82,0.36,0.18),roughness=0.88)'
    ),
    "bonedry_motion": (
        'rig = assembly | rig_from_parts(root="stage",name="story")\n'
        '  | joint("hero_hinge",parent="stage",child="hero",type="hinge",'
        'anchor=(0,0,0.5),axis=(0,0,1))\n'
        'clip = rig | animate(name="beat",duration=1,fps=2,loop=false)\n'
        '  | actuate("hero_hinge",from=0,to=30) | lint(swept_collision=false)'
    ),
}


def png_header(width, height):
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    )


class FakeMcpClient:
    instances = []

    def __init__(self, command, cwd, timeout=600):
        self.command = command
        self.cwd = Path(cwd)
        self.engine = command[0]
        self.render_count = 0
        self.instances.append(self)

    def call(self, name, **arguments):
        if self.engine == "sculta" and name == "eval":
            (self.cwd / arguments["out"][0]).write_bytes(b"cad")
        elif self.engine == "hullyeah" and name == "export":
            (self.cwd / arguments["path"]).write_bytes(b"visual")
        elif self.engine == "bonedry" and name == "eval":
            (self.cwd / arguments["out"][0]).write_bytes(b"motion")
        elif self.engine == "jolteon" and name == "eval" and "render(" in arguments["code"]:
            self.render_count += 1
        elif self.engine == "jolteon" and name == "export":
            path = self.cwd / arguments["path"]
            path.write_bytes(
                png_header(480, 854) + self.render_count.to_bytes(4, "big")
            )
        return "{}"

    def close(self):
        pass


class ScultaRendererTests(unittest.TestCase):
    def setUp(self):
        FakeMcpClient.instances = []

    def test_validates_safe_sculta_parts_and_bonedry_motion(self):
        validate_scene_sources(VALID_SCENE, duration=1, fps=2)

    def test_smoke_scene_exercises_a_jointed_character_instead_of_a_single_block(self):
        with patch("sculta_renderer.render_sculta_scene", return_value="smoke.mp4") as render:
            result = _self_test("smoke.mp4")

        scene = render.call_args.args[0]
        validate_scene_sources(scene, duration=2, fps=2)
        self.assertEqual(result, "smoke.mp4")
        self.assertEqual(render.call_args.kwargs["duration"], 2)
        self.assertEqual(render.call_args.kwargs["fps"], 2)
        for part in ("body", "head", "left_arm", "right_arm", "left_leg", "right_leg"):
            self.assertIn(f"{part} =", scene["sculta_geometry"])

    def test_rejects_file_access_and_unknown_sculta_operations(self):
        scene = dict(VALID_SCENE)
        scene["sculta_geometry"] = scene["sculta_geometry"].replace(
            "sphere(0.4)", 'sphere(0.4) | import("secrets")'
        )
        with self.assertRaisesRegex(SceneSourceValidationError, "operations are not allowed"):
            validate_scene_sources(scene, duration=1, fps=2)

        scene["sculta_geometry"] = scene["sculta_geometry"].replace(
            'import("secrets")', "unsupported()"
        )
        with self.assertRaisesRegex(SceneSourceValidationError, "unsupported Sculta-Pipe"):
            validate_scene_sources(scene, duration=1, fps=2)

    def test_rejects_parts_not_connected_to_stage(self):
        scene = dict(VALID_SCENE)
        scene["sculta_geometry"] += (
            '\nextra = sphere(0.1) | mat("extra",color=(1,0,0),roughness=0.8)'
        )
        with self.assertRaisesRegex(SceneSourceValidationError, "connected by a joint"):
            validate_scene_sources(scene, duration=1, fps=2)

    def test_rejects_non_hinge_or_unactuated_motion(self):
        scene = dict(VALID_SCENE)
        scene["bonedry_motion"] = scene["bonedry_motion"].replace(
            'type="hinge"', 'type="fixed"'
        )
        with self.assertRaisesRegex(SceneSourceValidationError, "actuate at least one hinge"):
            validate_scene_sources(scene, duration=1, fps=2)

    def test_renderer_runs_engine_stack_and_encodes_portrait_video(self):
        helpers = {
            "condition": "| condition()",
            "lights": "lights()",
            "command_for": lambda engine: [engine],
            "bind_clip": lambda visual, motion, output: (
                {"hero": {"translation": [(0, 0, 0)] * 3, "rotation": [(0, 0, 0, 1)] * 3}},
                {},
                [0, 0.5, 1],
            ),
            "pose_code": lambda tracks, children, frame: f"hero | move(0,0,{frame})",
            "validate_animated_asset": lambda cad, animated: None,
        }

        def fake_ffmpeg(command, **kwargs):
            Path(command[-1]).write_bytes(b"m" * 30000)
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("sculta_renderer._load_engine_helpers", return_value=helpers),
                patch("sculta_renderer.McpProcessClient", FakeMcpClient),
                patch("sculta_renderer.shutil.which", return_value="ffmpeg"),
                patch("sculta_renderer.subprocess.run", side_effect=fake_ffmpeg) as run,
            ):
                result = render_sculta_scene(VALID_SCENE, str(output_path), duration=1, fps=2)

            self.assertEqual(result, str(output_path.resolve()))
            self.assertEqual(output_path.read_bytes(), b"m" * 30000)
            self.assertEqual(
                {client.engine for client in FakeMcpClient.instances},
                {"sculta", "hullyeah", "bonedry", "jolteon"},
            )
            encode = run.call_args.args[0]
            self.assertEqual(encode[encode.index("-framerate") + 1], "2")
            self.assertIn("fps=24,scale=720:1280:flags=lanczos", encode)
            self.assertEqual(encode[encode.index("-frames:v") + 1], "24")
            self.assertEqual(list(Path(directory).iterdir()), [output_path])

    def test_renderer_fails_before_starting_engines_for_invalid_source(self):
        with (
            patch("sculta_renderer._load_engine_helpers") as helpers,
            patch("sculta_renderer.McpProcessClient") as client,
        ):
            with self.assertRaisesRegex(SceneSourceValidationError, "missing Sculta-Pipe"):
                render_sculta_scene({"bonedry_motion": "clip"}, "scene.mp4")

        helpers.assert_not_called()
        client.assert_not_called()

    def test_missing_ffmpeg_is_reported(self):
        with (
            patch("sculta_renderer.shutil.which", return_value=None),
            patch("sculta_renderer._load_engine_helpers") as helpers,
        ):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg is required"):
                render_sculta_scene(VALID_SCENE, "scene.mp4", duration=1, fps=2)

        helpers.assert_not_called()


if __name__ == "__main__":
    unittest.main()
