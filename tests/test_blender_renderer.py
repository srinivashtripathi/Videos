import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from blender_renderer import _studio_hdri_path, render_blender_scene


class BlenderRendererTests(unittest.TestCase):
    def test_renderer_encodes_blender_frames_and_moves_video_into_place(self):
        rendered_scene_data = []

        def fake_blender(command, **kwargs):
            input_path = Path(command[command.index("--input-json") + 1])
            rendered_scene_data.append(json.loads(input_path.read_text(encoding="utf-8")))
            frame_prefix = command[command.index("--output") + 1]
            for frame_number in range(1, 61):
                Path(f"{frame_prefix}{frame_number:04d}.png").write_bytes(b"png")
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        def fake_ffmpeg(command, **kwargs):
            Path(command[-1]).write_bytes(b"m" * 30000)
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        def fake_run(command, **kwargs):
            return fake_blender(command, **kwargs) if command[0] == "blender" else fake_ffmpeg(command, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("blender_renderer.shutil.which", side_effect=["blender", "ffmpeg"]),
                patch(
                    "blender_renderer._studio_hdri_path",
                    return_value="C:\\assets\\studio_small_03_1k.hdr",
                ),
                patch(
                    "blender_renderer.subprocess.run",
                    side_effect=fake_run,
                ) as run,
            ):
                result = render_blender_scene(
                    {
                        "image_prompt": "A planet",
                        "motion_prompt": "An orbiting moon",
                        "scene_index": 4,
                    },
                    str(output_path),
                    duration=5,
                )

            self.assertEqual(result, str(output_path.resolve()))
            self.assertEqual(output_path.read_bytes(), b"m" * 30000)
            self.assertEqual(run.call_args_list[0].kwargs["timeout"], 600)
            self.assertEqual(run.call_args_list[1].kwargs["timeout"], 300)
            self.assertIn("--background", run.call_args_list[0].args[0])
            self.assertIn("--python-exit-code", run.call_args_list[0].args[0])
            self.assertIn("libx264", run.call_args_list[1].args[0])
            self.assertEqual(
                run.call_args_list[1].args[0][
                    run.call_args_list[1].args[0].index("-framerate") + 1
                ],
                "12",
            )
            self.assertIn("fps=24,scale=720:1280:flags=lanczos", run.call_args_list[1].args[0])
            self.assertEqual(
                run.call_args_list[1].args[0][
                    run.call_args_list[1].args[0].index("-frames:v") + 1
                ],
                "120",
            )
            self.assertEqual(rendered_scene_data[0]["scene_index"], 4)
            self.assertEqual(
                rendered_scene_data[0]["hdri_path"],
                "C:\\assets\\studio_small_03_1k.hdr",
            )
            self.assertEqual(list(Path(directory).iterdir()), [output_path])

    def test_renderer_fails_explicitly_when_blender_is_missing(self):
        with patch("blender_renderer.shutil.which", side_effect=[None]):
            with self.assertRaisesRegex(RuntimeError, "Blender is required"):
                render_blender_scene({"image_prompt": "A planet"}, "scene.mp4")

    def test_renderer_fails_explicitly_when_ffmpeg_is_missing(self):
        with patch("blender_renderer.shutil.which", side_effect=["blender", None]):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg is required"):
                render_blender_scene({"image_prompt": "A planet"}, "scene.mp4")

    def test_renderer_reports_blender_errors_and_cleans_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("blender_renderer.shutil.which", side_effect=["blender", "ffmpeg"]),
                patch("blender_renderer._studio_hdri_path", return_value=None),
                patch(
                    "blender_renderer.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=1,
                        stderr="render failure",
                        stdout="",
                    ),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "render failure"):
                    render_blender_scene({"image_prompt": "A planet"}, str(output_path))

            self.assertFalse(output_path.with_name("scene.scene.json").exists())
            self.assertFalse(output_path.with_name("scene.part.mp4").exists())

    def test_renderer_reports_eevee_timeout_without_retrying_cycles(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("blender_renderer.shutil.which", side_effect=["blender", "ffmpeg"]),
                patch("blender_renderer._studio_hdri_path", return_value=None),
                patch(
                    "blender_renderer.subprocess.run",
                    side_effect=subprocess.TimeoutExpired("blender", 600, stderr="slow frame"),
                ) as run,
            ):
                with self.assertRaisesRegex(RuntimeError, "600-second scene render limit"):
                    render_blender_scene({"image_prompt": "A planet"}, str(output_path))

            run.assert_called_once()
            self.assertFalse(output_path.with_name("scene.scene.json").exists())
            self.assertFalse(output_path.with_name("scene.part.mp4").exists())

    def test_renderer_retries_failed_eevee_scene_with_cycles_cpu(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append({**kwargs, "env": kwargs.get("env", {}).copy()})
            if command[0] == "blender" and len([call for call in calls if call.get("env")]) == 1:
                return SimpleNamespace(returncode=1, stderr="Eevee EGL failure", stdout="")
            if command[0] == "blender":
                frame_prefix = command[command.index("--output") + 1]
                for frame_number in range(1, 61):
                    Path(f"{frame_prefix}{frame_number:04d}.png").write_bytes(b"png")
                return SimpleNamespace(returncode=0, stderr="", stdout="")
            Path(command[-1]).write_bytes(b"m" * 30000)
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("blender_renderer.shutil.which", side_effect=["blender", "ffmpeg"]),
                patch("blender_renderer._studio_hdri_path", return_value=None),
                patch("blender_renderer.subprocess.run", side_effect=fake_run),
                patch.dict(os.environ, {"BLENDER_RENDER_ENGINE": "EEVEE"}),
            ):
                render_blender_scene({"image_prompt": "A planet"}, str(output_path))

            self.assertEqual(calls[0]["env"]["BLENDER_RENDER_ENGINE"], "EEVEE")
            self.assertEqual(calls[1]["env"]["BLENDER_RENDER_ENGINE"], "CYCLES")
            self.assertTrue(output_path.is_file())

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
