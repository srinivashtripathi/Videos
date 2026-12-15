import asyncio
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import anime_renderer
import moral_story
from PIL import ImageChops


def production_story():
    data = moral_story.preview_story()
    templates = deepcopy(data["scenes"])
    data["scenes"] = []
    for index in range(32):
        scene = deepcopy(templates[index % 3])
        scene["narration"] = f"उस दिन दृश्य {index} " + " ".join(["उसने सच्चाई की राह पर चलने का कठिन फैसला किया।"] * 3)
        data["scenes"].append(scene)
    return data


class MoralStoryTests(unittest.TestCase):
    def test_long_form_story_accepts_consistent_cast_and_varied_scenes(self):
        data = production_story()
        self.assertIs(moral_story.validate_story(data), data)

    def test_duration_floor_is_more_than_six_minutes_not_a_word_count_proxy(self):
        for duration in (60, 300, 360, 365.99, 601, math.nan, math.inf):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                moral_story.validate_duration(duration)
        for duration in (366, 420, 600):
            moral_story.validate_duration(duration)

    def test_unsupported_visuals_and_missing_cast_fail_before_paid_narration(self):
        for field, value in (("location", "spaceship"), ("camera", "unknown"), ("prop", "dragon")):
            data = production_story()
            data["scenes"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                moral_story.validate_story(data)
        data = production_story()
        data["scenes"][0]["actors"][0]["character"] = "stranger"
        with self.assertRaises(ValueError):
            moral_story.validate_story(data)

    def test_duplicate_narration_and_repeated_direction_are_rejected(self):
        data = production_story()
        data["scenes"][1]["narration"] = data["scenes"][0]["narration"]
        with self.assertRaisesRegex(ValueError, "repeats narration"):
            moral_story.validate_story(data)
        data = production_story()
        narration = data["scenes"][1]["narration"]
        data["scenes"][1] = {**deepcopy(data["scenes"][0]), "narration": narration}
        with self.assertRaisesRegex(ValueError, "visual direction"):
            moral_story.validate_story(data)

    def test_short_metadata_and_short_production_scripts_are_rejected(self):
        data = production_story()
        data["title"] += " #Shorts"
        with self.assertRaises(ValueError):
            moral_story.validate_story(data)
        with self.assertRaises(ValueError):
            moral_story.validate_story(moral_story.preview_story())

    def test_preview_never_calls_claude_and_resumes_existing_timing(self):
        async def fake_synthesis(*_args):
            return {"audio": "test.mp3", "duration": 3, "words": [{"text": "test", "start": 0, "end": 1}]}

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(moral_story, "generate_story", side_effect=AssertionError("Claude called")),
            patch.object(moral_story, "synthesize", side_effect=fake_synthesis),
        ):
            directory = Path(temporary)
            asyncio.run(moral_story.prepare(directory, preview=True))
            asyncio.run(moral_story.prepare(directory, preview=True, resume=True))
            package = json.loads((directory / "package.json").read_text(encoding="utf-8"))
            self.assertTrue(package["preview"])
            self.assertEqual(len(package["scenes"]), 3)
            with self.assertRaises(FileExistsError):
                asyncio.run(moral_story.prepare(directory, preview=True))

    def test_short_production_audio_never_creates_publishable_package(self):
        async def short_synthesis(*_args):
            return {"audio": "test.mp3", "duration": 2, "words": []}

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(moral_story, "generate_story", return_value=production_story()),
            patch.object(moral_story, "synthesize", side_effect=short_synthesis),
        ):
            directory = Path(temporary)
            with self.assertRaisesRegex(ValueError, "Narration"):
                asyncio.run(moral_story.prepare(directory))
            self.assertFalse((directory / "package.json").exists())
            self.assertTrue((directory / "story.json").exists())

    def test_locations_expressions_and_moving_characters_change_actual_frames(self):
        data = moral_story.preview_story()
        cast = {c["id"]: c for c in data["characters"]}
        scene = data["scenes"][0]
        start = anime_renderer.frame(scene, cast, 0, 5)
        later = anime_renderer.frame(scene, cast, 3, 5)
        self.assertIsNotNone(ImageChops.difference(start, later).getbbox())
        changed = {**scene, "location": "forest"}
        self.assertIsNotNone(ImageChops.difference(start, anime_renderer.frame(changed, cast, 0, 5)).getbbox())
        actor = scene["actors"][0]
        a, _ = anime_renderer.actor_image(cast[actor["character"]], actor, .3, 2)
        b, _ = anime_renderer.actor_image(cast[actor["character"]], {**actor, "emotion": "angry"}, .3, 2)
        self.assertIsNotNone(ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox())


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required.")
class AnimeAssemblyTests(unittest.TestCase):
    def test_real_encoding_captions_audio_and_duration_gate(self):
        with tempfile.TemporaryDirectory(prefix="anime test ") as temporary:
            directory = Path(temporary)
            audio = directory / "voice.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                 str(audio)], check=True, capture_output=True, timeout=15,
            )
            story = moral_story.preview_story()
            scene = {**story["scenes"][0], "audio": audio.name, "duration": 1,
                     "words": [{"text": "सच्चाई की जीत", "start": 0, "end": .9}]}
            package = {"characters": story["characters"], "scenes": [scene], "duration": 1, "preview": True}
            path = directory / "package.json"
            path.write_text(json.dumps(package), encoding="utf-8")
            clips = directory / "clips"
            anime_renderer.render_scene(directory, 1, clips)
            output = directory / "final.mp4"
            anime_renderer.assemble(directory, clips, output)
            self.assertAlmostEqual(anime_renderer.validate_video(output), 1, delta=.15)
            package["preview"] = False
            path.write_text(json.dumps(package), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "long-form"):
                anime_renderer.assemble(directory, clips, output)
            (clips / "scene_001.mp4").unlink()
            with self.assertRaises(subprocess.CalledProcessError):
                anime_renderer.assemble(directory, clips, output)


if __name__ == "__main__":
    unittest.main()
