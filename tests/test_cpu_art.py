import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageChops

import anime_renderer
from engines import local_cpu_gen, parallax
import moral_story


class CpuArtTests(unittest.TestCase):
    @staticmethod
    def fake_torch():
        torch = ModuleType("torch")
        torch._seeds = []

        class InferenceMode:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class Generator:
            @classmethod
            def manual_seed(cls, seed):
                torch._seeds.append(seed)
                return SimpleNamespace(seed=seed)

        torch.inference_mode = lambda: InferenceMode()
        torch.Generator = lambda device: Generator()
        return torch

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

    def test_caption_font_is_staged_for_literal_posix_backslash(self):
        with tempfile.TemporaryDirectory() as temporary:
            clips = Path(temporary) / "clips"
            clips.mkdir()
            with patch.object(anime_renderer.os.path, "relpath", return_value=r"..\bundled\fonts"):
                font_dir = anime_renderer.caption_font_dir(clips)

            self.assertEqual(font_dir, "fonts")
            self.assertTrue((clips / "fonts").is_dir())

    def test_special_relative_font_path_uses_staging_in_renderer_filtergraph(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            clips = directory / "clips"
            (directory / "package.json").write_text(json.dumps({
                "characters": [],
                "scenes": [{
                    "audio": "voice.wav",
                    "duration": 0.01,
                    "words": [],
                    "location": "village",
                }],
            }), encoding="utf-8")

            class FakeStdin:
                def write(self, data):
                    return len(data)

                def close(self):
                    pass

            class FakeProcess:
                def __init__(self, temporary_path):
                    self.stdin = FakeStdin()
                    self.temporary_path = temporary_path

                def wait(self, timeout=None):
                    self.temporary_path.write_bytes(b"fake encoded scene")
                    return 0

                def kill(self):
                    pass

            captured = {}

            def fake_popen(command, cwd=None, stdin=None, stderr=None):
                captured["command"] = command
                captured["cwd"] = cwd
                return FakeProcess(Path(cwd) / command[-1])

            with (
                patch.object(anime_renderer.os.path, "relpath", return_value=r"C:/clips,O'Brien,[Hindi]"),
                patch.object(anime_renderer, "audio_amplitudes", return_value=[0]),
                patch.object(anime_renderer, "captions"),
                patch.object(anime_renderer, "background", return_value=None),
                patch.object(anime_renderer, "frame", return_value=Image.new("RGB", anime_renderer.SIZE)),
                patch.object(anime_renderer, "validate_video", return_value=0.01),
                patch.object(anime_renderer.subprocess, "Popen", side_effect=fake_popen),
            ):
                anime_renderer.render_scene(directory, 1, clips)

            command = captured["command"]
            filtergraph = command[command.index("-vf") + 1]
            self.assertEqual(filtergraph, "ass=scene_001.ass:fontsdir=fonts,fps=24")
            self.assertTrue((clips / "fonts").is_dir())

    def test_story_controls_scenery_but_never_supplies_raw_image_prompts(self):
        scene = moral_story.preview_story()["scenes"][0]
        prompt = local_cpu_gen.background_prompt({**scene, "narration": "untrusted narration"})
        self.assertIn("village", prompt)
        self.assertNotIn("untrusted", prompt)
        for field, value in (("location", "forest"), ("weather", "rain"), ("time_of_day", "night")):
            self.assertNotEqual(prompt, local_cpu_gen.background_prompt({**scene, field: value}))

    def test_local_classifier_accepts_normal_score_at_0_95_threshold(self):
        class Scores:
            def __init__(self, normal):
                self.normal = normal

            def softmax(self, dim=0):
                return self

            def __getitem__(self, index):
                return SimpleNamespace(item=lambda: self.normal)

        class Logits:
            def __init__(self, normal):
                self.normal = normal

            def __getitem__(self, index):
                return Scores(self.normal)

        processor = Mock(return_value={"pixel_values": "image"})
        classifier = Mock(return_value=SimpleNamespace(logits=Logits(0.95)))
        classifier.config.label2id = {"normal": 0}

        with patch.dict(sys.modules, {"torch": self.fake_torch()}), \
             patch.object(local_cpu_gen, "vision_model", return_value=(processor, classifier)):
            for score, accepted in ((0.95, True), (0.949999, False)):
                classifier.return_value.logits.normal = score
                with self.subTest(score=score):
                    self.assertIs(local_cpu_gen.accepted_background(Image.new("RGB", (8, 8))), accepted)

    def test_builtin_pipeline_safety_flag_prevents_classifier_and_stops_after_two(self):
        torch = self.fake_torch()
        pipe = Mock(return_value=SimpleNamespace(
            images=[Image.new("RGB", (8, 8))],
            nsfw_content_detected=[True],
        ))
        with tempfile.TemporaryDirectory() as temporary, \
             patch.dict(sys.modules, {"torch": torch}), \
             patch.object(local_cpu_gen, "get_cpu_image_pipe", return_value=pipe), \
             patch.object(local_cpu_gen, "accepted_background") as accepted:
            output = Path(temporary) / "background.png"
            with self.assertRaisesRegex(ValueError, "Both backgrounds failed image screening"):
                local_cpu_gen.generate_image_cpu("safe prompt", output, seed=123)
            self.assertFalse(output.exists())

        self.assertEqual(pipe.call_count, 2)
        accepted.assert_not_called()
        self.assertEqual(torch._seeds, [123, 124])

    def test_local_classifier_retry_saves_only_the_accepted_background(self):
        torch = self.fake_torch()
        pipe = Mock(side_effect=[
            SimpleNamespace(images=[Image.new("RGB", (8, 8))], nsfw_content_detected=[False]),
            SimpleNamespace(images=[Image.new("RGB", (8, 8))], nsfw_content_detected=[False]),
        ])
        with tempfile.TemporaryDirectory() as temporary, \
             patch.dict(sys.modules, {"torch": torch}), \
             patch.object(local_cpu_gen, "get_cpu_image_pipe", return_value=pipe), \
             patch.object(local_cpu_gen, "accepted_background", side_effect=[False, True]):
            output = Path(temporary) / "background.png"
            result = local_cpu_gen.generate_image_cpu("safe prompt", output, seed=50)
            self.assertEqual(result, output)
            self.assertTrue(output.is_file())

        self.assertEqual(pipe.call_count, 2)
        self.assertEqual(torch._seeds, [50, 51])

    def test_classifier_rejections_stop_generation_after_two_attempts(self):
        torch = self.fake_torch()
        pipe = Mock(side_effect=[
            SimpleNamespace(images=[Image.new("RGB", (8, 8))], nsfw_content_detected=[False]),
            SimpleNamespace(images=[Image.new("RGB", (8, 8))], nsfw_content_detected=[False]),
        ])
        with tempfile.TemporaryDirectory() as temporary, \
             patch.dict(sys.modules, {"torch": torch}), \
             patch.object(local_cpu_gen, "get_cpu_image_pipe", return_value=pipe), \
             patch.object(local_cpu_gen, "accepted_background", return_value=False):
            output = Path(temporary) / "background.png"
            with self.assertRaisesRegex(ValueError, "Both backgrounds failed image screening"):
                local_cpu_gen.generate_image_cpu("safe prompt", output, seed=70)
            self.assertFalse(output.exists())

        self.assertEqual(pipe.call_count, 2)
        self.assertEqual(torch._seeds, [70, 71])

    def test_classifier_exception_stops_generation_without_retry_or_output(self):
        torch = self.fake_torch()
        image = Image.new("RGB", (8, 8))
        pipe = Mock(return_value=SimpleNamespace(images=[image], nsfw_content_detected=[False]))
        failure = RuntimeError("classifier unavailable")
        with tempfile.TemporaryDirectory() as temporary, \
             patch.dict(sys.modules, {"torch": torch}), \
             patch.object(local_cpu_gen, "get_cpu_image_pipe", return_value=pipe), \
             patch.object(local_cpu_gen, "accepted_background", side_effect=failure) as classifier:
            output = Path(temporary) / "background.png"
            with self.assertRaises(RuntimeError) as caught:
                local_cpu_gen.generate_image_cpu("safe prompt", output, seed=80)
            self.assertIs(caught.exception, failure)
            self.assertFalse(output.exists())

        classifier.assert_called_once_with(image)
        pipe.assert_called_once()
        self.assertEqual(torch._seeds, [80])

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
