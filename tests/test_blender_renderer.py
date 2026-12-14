import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from blender_renderer import render_blender_scene


class BlenderRendererTests(unittest.TestCase):
    def test_renderer_runs_blender_and_moves_completed_video_into_place(self):
        def fake_blender(command, **kwargs):
            output_path = Path(command[command.index("--output") + 1])
            output_path.write_bytes(b"b" * 30000)
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("blender_renderer.shutil.which", return_value="blender"),
                patch("blender_renderer.subprocess.run", side_effect=fake_blender) as run,
            ):
                result = render_blender_scene(
                    {"image_prompt": "A planet", "motion_prompt": "An orbiting moon"},
                    str(output_path),
                    duration=5,
                )

            self.assertEqual(result, str(output_path.resolve()))
            self.assertEqual(output_path.read_bytes(), b"b" * 30000)
            self.assertEqual(run.call_args.kwargs["timeout"], 900)
            self.assertIn("--background", run.call_args.args[0])
            self.assertIn("--python-exit-code", run.call_args.args[0])

    def test_renderer_fails_explicitly_when_blender_is_missing(self):
        with patch("blender_renderer.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Blender is required"):
                render_blender_scene({"image_prompt": "A planet"}, "scene.mp4")

    def test_renderer_reports_blender_errors_and_cleans_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("blender_renderer.shutil.which", return_value="blender"),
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
