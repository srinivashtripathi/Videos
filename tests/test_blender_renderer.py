import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from blender_renderer import render_blender_scene


class BlenderRendererTests(unittest.TestCase):
    def test_renderer_encodes_blender_frames_and_moves_video_into_place(self):
        rendered_scene_data = []

        def fake_blender(command, **kwargs):
            input_path = Path(command[command.index("--input-json") + 1])
            rendered_scene_data.append(json.loads(input_path.read_text(encoding="utf-8")))
            frame_prefix = command[command.index("--output") + 1]
            for frame_number in range(1, 121):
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
            self.assertEqual(run.call_args_list[0].kwargs["timeout"], 900)
            self.assertEqual(run.call_args_list[1].kwargs["timeout"], 300)
            self.assertIn("--background", run.call_args_list[0].args[0])
            self.assertIn("--python-exit-code", run.call_args_list[0].args[0])
            self.assertIn("libx264", run.call_args_list[1].args[0])
            self.assertEqual(rendered_scene_data[0]["scene_index"], 4)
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


if __name__ == "__main__":
    unittest.main()
