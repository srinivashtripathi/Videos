import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from blender_renderer import (
    _studio_hdri_path,
    prepare_blender_scene,
    render_blender_scene,
    render_prepared_scene,
)


def available_tool(name):
    return {"blender": "blender", "ffmpeg": "ffmpeg"}.get(name)


class BlenderRendererTests(unittest.TestCase):
    def test_renderer_prepares_scene_renders_jpegs_and_encodes_video(self):
        rendered_blender_commands = []

        def fake_run(command, **kwargs):
            if command[0] == "blender" and "--build-only" in command:
                prepared_scene = Path(command[command.index("--output") + 1])
                prepared_scene.write_bytes(b"b" * 2048)
                rendered_blender_commands.append(command)
            elif command[0] == "blender":
                frame_prefix = command[command.index("--output") + 1]
                frame_count = int(command[command.index("--end") + 1])
                for frame_number in range(1, frame_count + 1):
                    Path(f"{frame_prefix}{frame_number:04d}.jpg").write_bytes(b"jpeg")
                rendered_blender_commands.append(command)
            else:
                Path(command[-1]).write_bytes(b"m" * 30000)
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("blender_renderer.shutil.which", side_effect=available_tool),
                patch("blender_renderer._studio_hdri_path", return_value=None),
                patch("blender_renderer.subprocess.run", side_effect=fake_run) as run,
                patch.dict(os.environ, {"BLENDER_EXECUTABLE": ""}),
            ):
                result = render_blender_scene(
                    {
                        "image_prompt": "A planet",
                        "motion_prompt": "An orbiting moon",
                        "scene_index": 4,
                    },
                    str(output_path),
                    duration=3,
                )

            self.assertEqual(result, str(output_path.resolve()))
            self.assertEqual(output_path.read_bytes(), b"m" * 30000)
            self.assertEqual(len(rendered_blender_commands), 2)
            self.assertIn("--build-only", rendered_blender_commands[0])
            self.assertIn(
                "blender_render_worker.py",
                rendered_blender_commands[1][
                    rendered_blender_commands[1].index("--python") + 1
                ],
            )
            self.assertEqual(
                [call.kwargs["timeout"] for call in run.call_args_list],
                [180, 600, 300],
            )
            encode_command = run.call_args_list[-1].args[0]
            self.assertIn("libx264", encode_command)
            self.assertEqual(
                encode_command[encode_command.index("-framerate") + 1], "12"
            )
            self.assertIn("fps=24,scale=720:1280:flags=lanczos", encode_command)
            self.assertEqual(
                encode_command[encode_command.index("-frames:v") + 1], "72"
            )
            self.assertEqual(list(Path(directory).iterdir()), [output_path])

    def test_prepared_scene_retries_without_changing_frame_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            blend_path = Path(directory) / "scene.blend"
            blend_path.write_bytes(b"prepared scene")
            output_prefix = str(Path(directory) / "frame_")
            calls = []

            def fake_run(command, **kwargs):
                calls.append((command, kwargs))
                if len(calls) == 1:
                    return SimpleNamespace(returncode=1, stderr="Cycles failed", stdout="")
                prefix = command[command.index("--output") + 1]
                for frame_number in range(1, 3):
                    Path(f"{prefix}{frame_number:04d}.jpg").write_bytes(b"jpeg")
                return SimpleNamespace(returncode=0, stderr="", stdout="")

            with (
                patch("blender_renderer.shutil.which", side_effect=available_tool),
                patch("blender_renderer.subprocess.run", side_effect=fake_run),
                patch.dict(os.environ, {"BLENDER_EXECUTABLE": ""}),
            ):
                frames = render_prepared_scene(
                    str(blend_path), output_prefix, frame_count=2, timeout=480
                )

            self.assertEqual(len(calls), 2)
            self.assertEqual(
                [calls[i][0][calls[i][0].index("--resolution") + 1] for i in range(2)],
                ["100", "100"],
            )
            self.assertEqual([Path(frame).name for frame in frames], ["frame_0001.jpg", "frame_0002.jpg"])
            self.assertTrue(all(call[1]["timeout"] == 480 for call in calls))

    def test_frame_chunk_preserves_completed_frames_and_retries_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            blend_path = Path(directory) / "scene.blend"
            blend_path.write_bytes(b"prepared scene")
            prefix = str(Path(directory) / "frame_")
            Path(f"{prefix}0013.jpg").write_bytes(b"existing frame")
            calls = []

            def fake_run(command, **kwargs):
                calls.append(command)
                self.assertEqual(command[command.index("--start") + 1], "13")
                self.assertEqual(command[command.index("--end") + 1], "15")
                self.assertEqual(command[command.index("--threads") + 1], "0")
                Path(f"{prefix}0014.jpg").write_bytes(b"partial frame")
                if len(calls) == 1:
                    raise subprocess.TimeoutExpired(command, timeout=600)
                self.assertEqual(Path(f"{prefix}0013.jpg").read_bytes(), b"existing frame")
                self.assertEqual(Path(f"{prefix}0014.jpg").read_bytes(), b"partial frame")
                Path(f"{prefix}0015.jpg").write_bytes(b"last frame")
                return SimpleNamespace(returncode=0, stderr="", stdout="")

            with (
                patch("blender_renderer._blender_executable", return_value="blender"),
                patch("blender_renderer.subprocess.run", side_effect=fake_run),
            ):
                frames = render_prepared_scene(
                    str(blend_path), prefix, 60, start_frame=13, end_frame=15
                )
            self.assertEqual(len(calls), 2)
            self.assertEqual([Path(frame).name for frame in frames], [
                "frame_0013.jpg", "frame_0014.jpg", "frame_0015.jpg",
            ])
            self.assertFalse(Path(f"{prefix}0012.jpg").exists())

    def test_invalid_frame_range_does_not_launch_blender(self):
        with tempfile.TemporaryDirectory() as directory:
            blend_path = Path(directory) / "scene.blend"
            blend_path.write_bytes(b"scene")
            with (
                patch("blender_renderer._blender_executable", return_value="blender"),
                patch("blender_renderer.subprocess.run") as run,
            ):
                with self.assertRaisesRegex(ValueError, "Frame range"):
                    render_prepared_scene(
                        str(blend_path), str(Path(directory) / "frame_"), 60,
                        start_frame=40, end_frame=61,
                    )
            run.assert_not_called()

    def test_prepared_scene_fails_when_blender_omits_expected_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            blend_path = Path(directory) / "scene.blend"
            blend_path.write_bytes(b"prepared scene")
            with (
                patch("blender_renderer.shutil.which", side_effect=available_tool),
                patch(
                    "blender_renderer.subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stderr="", stdout=""),
                ) as run,
                patch.dict(os.environ, {"BLENDER_EXECUTABLE": ""}),
            ):
                with self.assertRaisesRegex(RuntimeError, "without expected frames"):
                    render_prepared_scene(
                        str(blend_path), str(Path(directory) / "frame_"), frame_count=2
                    )

            self.assertEqual(run.call_count, 2)

    def test_scene_preparation_fails_explicitly_and_cleans_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.blend"
            with (
                patch("blender_renderer.shutil.which", side_effect=available_tool),
                patch("blender_renderer._studio_hdri_path", return_value=None),
                patch(
                    "blender_renderer.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=1, stderr="scene setup failed", stdout=""
                    ),
                ),
                patch.dict(os.environ, {"BLENDER_EXECUTABLE": ""}),
            ):
                with self.assertRaisesRegex(RuntimeError, "scene setup failed"):
                    prepare_blender_scene({"image_prompt": "A planet"}, str(output_path))

            self.assertFalse(output_path.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_renderer_checks_ffmpeg_before_starting_blender(self):
        with (
            patch("blender_renderer.shutil.which", return_value=None),
            patch("blender_renderer.subprocess.run") as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg is required"):
                render_blender_scene({"image_prompt": "A planet"}, "scene.mp4")

        run.assert_not_called()

    def test_renderer_fails_explicitly_when_blender_is_missing(self):
        def missing_blender(name):
            return "ffmpeg" if name == "ffmpeg" else None

        with (
            patch("blender_renderer.shutil.which", side_effect=missing_blender),
            patch.dict(os.environ, {"BLENDER_EXECUTABLE": ""}),
        ):
            with self.assertRaisesRegex(RuntimeError, "Blender is required"):
                render_blender_scene({"image_prompt": "A planet"}, "scene.mp4")

    def test_studio_hdri_is_downloaded_once_and_verified(self):
        payload = b"validated environment map"
        expected_digest = hashlib.md5(payload).hexdigest()
        response = SimpleNamespace(content=payload, raise_for_status=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("blender_renderer.tempfile.gettempdir", return_value=directory),
                patch("blender_renderer.STUDIO_HDRI_MD5", expected_digest),
                patch("blender_renderer._STUDIO_HDRI_LOOKED_UP", False),
                patch("blender_renderer._STUDIO_HDRI_CACHED_PATH", None),
                patch("blender_renderer.requests.get", return_value=response) as get,
            ):
                path = Path(_studio_hdri_path())
                cached_path = _studio_hdri_path()

            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(cached_path, str(path))
            get.assert_called_once()

    def test_invalid_studio_hdri_falls_back_to_area_lighting(self):
        response = SimpleNamespace(content=b"not the expected asset", raise_for_status=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("blender_renderer.tempfile.gettempdir", return_value=directory),
                patch("blender_renderer._STUDIO_HDRI_LOOKED_UP", False),
                patch("blender_renderer._STUDIO_HDRI_CACHED_PATH", None),
                patch("blender_renderer.requests.get", return_value=response),
                patch("builtins.print") as print_message,
            ):
                self.assertIsNone(_studio_hdri_path())

            print_message.assert_called_once()


if __name__ == "__main__":
    unittest.main()
