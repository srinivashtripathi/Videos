import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import assemble_render_package
import engine
import render_scene_job


class RenderPackageTests(unittest.TestCase):
    def test_build_render_package_includes_metadata_audio_and_rendered_scenes(self):
        with tempfile.TemporaryDirectory() as directory:
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                audio_path = Path(directory) / "voice.mp3"
                audio_path.write_bytes(b"audio")
                formula_video = Path(directory) / "formula.mp4"
                formula_video.write_bytes(b"formula video")
                package_dir = Path(directory) / "render_package"
                data = {
                    "script": "A short science story.",
                    "youtube_title": "A science story #Shorts",
                    "scenes": [
                        {"image_prompt": "A small planet"},
                        {"image_prompt": "A formula", "math_formula": "E=mc^2"},
                    ],
                }

                def prepare_scene(scene, output_path, duration):
                    Path(output_path).write_bytes(b"prepared Blender scene")

                with (
                    patch(
                        "blender_renderer.prepare_blender_scene",
                        side_effect=prepare_scene,
                    ) as prepare,
                    patch.object(
                        engine.MediaEngine,
                        "generate_animated_scene",
                        return_value=("video", str(formula_video)),
                    ) as render_formula,
                ):
                    engine.save_youtube_metadata(data, "science")
                    manifest_path = engine.build_render_package(
                        data, "science", str(audio_path), 60.0, str(package_dir)
                    )

                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
                self.assertEqual(manifest["audio_file"], "voiceover.mp3")
                self.assertEqual(manifest["subtitle_file"], "subs_hi.srt")
                self.assertEqual(manifest["fps"], 12)
                self.assertEqual(
                    [scene["scene_index"] for scene in manifest["scenes"]], [1, 2]
                )
                self.assertTrue((package_dir / "voiceover.mp3").is_file())
                self.assertTrue((package_dir / "video_meta.json").is_file())
                self.assertTrue((package_dir / "subs_hi.srt").is_file())
                self.assertTrue((package_dir / "scene_1.blend").is_file())
                self.assertTrue((package_dir / "scene_2.mp4").is_file())
                prepare.assert_called_once()
                render_formula.assert_called_once()
            finally:
                os.chdir(previous_directory)

    def test_assembly_encodes_only_missing_scene_clips_from_complete_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            package_dir = Path(directory) / "render_package"
            frames_dir = Path(directory) / "frames"
            package_dir.mkdir()
            frames_dir.mkdir()
            (package_dir / "voiceover.mp3").write_bytes(b"audio")
            (package_dir / "subs_hi.srt").write_text("", encoding="utf-8")
            (package_dir / "scene_2.mp4").write_bytes(b"formula video")
            (frames_dir / "scene_1_frame_0001.jpg").write_bytes(b"frame")
            (frames_dir / "scene_1_frame_0002.jpg").write_bytes(b"frame")
            manifest = {
                "fps": 2,
                "scene_duration": 1,
                "audio_file": "voiceover.mp3",
                "subtitle_file": "subs_hi.srt",
                "scenes": [{"scene_index": 1}, {"scene_index": 2, "math_formula": "x"}],
            }
            (package_dir / "render_package.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            arguments = [
                "assemble_render_package.py",
                "--package-dir",
                str(package_dir),
                "--frames-dir",
                str(frames_dir),
                "--output",
                str(Path(directory) / "final.mp4"),
            ]

            def encode(prefix, output, duration, fps):
                Path(output).write_bytes(b"rendered scene")
                return output

            with (
                patch("sys.argv", arguments),
                patch(
                    "assemble_render_package.encode_scene_frames",
                    side_effect=encode,
                ) as encode_frames,
                patch("assemble_render_package.Assembler.render") as render,
            ):
                assemble_render_package.main()

            encode_frames.assert_called_once()
            self.assertEqual(encode_frames.call_args.args[2:], (1,))
            self.assertEqual(encode_frames.call_args.kwargs["fps"], 2)
            self.assertEqual(
                [asset[0] for asset in render.call_args.args[1]], ["video", "video"]
            )
            self.assertEqual(
                [Path(asset[1]).name for asset in render.call_args.args[1]],
                ["scene_1.mp4", "scene_2.mp4"],
            )

    def test_assembly_fails_when_rendered_scene_frames_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            package_dir = Path(directory) / "render_package"
            frames_dir = Path(directory) / "frames"
            package_dir.mkdir()
            frames_dir.mkdir()
            manifest = {
                "fps": 2,
                "scene_duration": 1,
                "audio_file": "voiceover.mp3",
                "subtitle_file": "subs_hi.srt",
                "scenes": [{"scene_index": 1}],
            }
            (package_dir / "render_package.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with (
                patch(
                    "sys.argv",
                    [
                        "assemble_render_package.py",
                        "--package-dir",
                        str(package_dir),
                        "--frames-dir",
                        str(frames_dir),
                    ],
                ),
                patch("assemble_render_package.Assembler.render") as render,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "missing 2 of 2 frames"):
                    assemble_render_package.main()

            render.assert_not_called()

    def test_render_job_skips_formula_scenes_prepared_during_story_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            package_dir = Path(directory) / "render_package"
            package_dir.mkdir()
            (package_dir / "scene_1.mp4").write_bytes(b"formula video")
            (package_dir / "render_package.json").write_text(
                json.dumps(
                    {
                        "scenes": [
                            {"scene_index": 1, "math_formula": "E=mc^2"}
                        ],
                        "fps": 12,
                        "scene_duration": 5,
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch(
                    "sys.argv",
                    [
                        "render_scene_job.py",
                        "--package-dir",
                        str(package_dir),
                        "--scene-index",
                        "1",
                    ],
                ),
                patch("render_scene_job.render_prepared_scene") as render_scene,
            ):
                render_scene_job.main()

            render_scene.assert_not_called()


if __name__ == "__main__":
    unittest.main()
