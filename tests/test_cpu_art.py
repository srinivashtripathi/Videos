import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageChops

import anime_renderer
from engines import local_cpu_gen, parallax
import moral_story


class CpuArtTests(unittest.TestCase):
    def test_caption_font_is_staged_when_clips_dir_is_on_another_drive(self):
        with tempfile.TemporaryDirectory() as temporary:
            clips = Path(temporary) / "clips"
            clips.mkdir()
            with patch.object(anime_renderer.os.path, "relpath", side_effect=ValueError("different drives")):
                font_dir = anime_renderer.caption_font_dir(clips)

            bundled_fonts = Path(anime_renderer.__file__).resolve().parent / "assets" / "fonts"
            self.assertEqual(font_dir, "fonts")
            for font_file in bundled_fonts.iterdir():
                if font_file.is_file():
                    self.assertEqual((clips / "fonts" / font_file.name).read_bytes(), font_file.read_bytes())

    def test_story_controls_scenery_but_never_supplies_raw_image_prompts(self):
        scene = moral_story.preview_story()["scenes"][0]
        prompt = local_cpu_gen.background_prompt({**scene, "narration": "untrusted narration"})
        self.assertIn("village", prompt)
        self.assertNotIn("untrusted", prompt)
        for field, value in (("location", "forest"), ("weather", "rain"), ("time_of_day", "night")):
            self.assertNotEqual(prompt, local_cpu_gen.background_prompt({**scene, field: value}))

    def test_invalid_depth_cannot_be_published_as_motion(self):
        for value in (0.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                local_cpu_gen.normalize_depth(np.full((8, 8), value))

    def test_near_pixels_travel_further_and_motion_reverses(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8), (144, 1))
        image = Image.fromarray(ramp).convert("RGB")
        depth = Image.fromarray(np.where(ramp < 128, 0, 255).astype(np.uint8))
        for motion, reverse in (("pan_right", "pan_left"), ("zoom_in", "zoom_out")):
            camera = parallax.DepthCamera(image, depth, image.size, motion)
            first, last = camera.frame(0), camera.frame(1)
            delta = ImageChops.difference(first, last)
            far = delta.getpixel((48, 72))[0]
            near = delta.getpixel((207, 72))[0]
            self.assertGreater(far, 0)
            self.assertGreater(near, 2 * far)
            other = parallax.DepthCamera(image, depth, image.size, reverse)
            self.assertIsNone(ImageChops.difference(other.frame(0), last).getbbox())
            self.assertIsNone(ImageChops.difference(other.frame(1), first).getbbox())

    def test_painted_artifact_drives_real_render_and_portrait_export(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            art = directory / "moral_art"
            art.mkdir()
            story = moral_story.preview_story()
            scene = dict(story["scenes"][0], duration=1, audio="voice.wav", words=[])
            package = dict(story, scenes=[scene], preview=True, duration=1)
            (directory / "package.json").write_text(json.dumps(package), encoding="utf-8")
            subprocess.run(
                [moral_story.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                 str(directory / "voice.wav")], timeout=15, check=True,
            )
            with self.assertRaises(FileNotFoundError):
                anime_renderer.render_scene(directory, 1, directory / "clips", art)

            def paint(prompt, path, seed):
                Image.linear_gradient("L").convert("RGB").save(path)
                return path

            with (
                patch.object(local_cpu_gen, "generate_image_cpu", side_effect=paint),
                patch.object(local_cpu_gen, "estimate_depth", return_value=Image.linear_gradient("L")),
                patch.object(anime_renderer, "background", side_effect=AssertionError("Used old art")),
            ):
                local_cpu_gen.paint_package(directory, art)
                anime_renderer.render_scene(directory, 1, directory / "clips", art)
            portrait = parallax.animate_image_to_clip(
                art / "scene_001.png", directory / "portrait.mp4", duration=0.2, depth_path=art / "depth_001.png",
            )
            media = moral_story.probe(portrait)
            stream = media["streams"][0]
            self.assertEqual((stream["width"], stream["height"]), (1080, 1920))
            self.assertAlmostEqual(float(media["format"]["duration"]), 0.2, delta=0.01)


if __name__ == "__main__":
    unittest.main()
