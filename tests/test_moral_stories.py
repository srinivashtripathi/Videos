import asyncio
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import anime_renderer
import moral_story
import text_models
from PIL import ImageChops


def production_story():
    data = moral_story.preview_story()
    templates = deepcopy(data["scenes"])
    data["scenes"] = []
    for index in range(32):
        scene = deepcopy(templates[index % 3])
        scene["narration"] = f"उस दिन दृश्य {index} " + " ".join(["उसने सच्चाई की राह पर चलने का कठिन फैसला किया।"] * 2)
        scene["dialogue"] = [{
            "character": "asha" if index % 2 == 0 else "dev",
            "text": f"मैं दृश्य {index} में सही मदद चुनूँगा।",
        }]
        scene["story_beat"] = moral_story.STORY_BEATS[min(index // 4, 7)]
        scene["location"] = moral_story.LOCATIONS[index % len(moral_story.LOCATIONS)]
        scene["camera"] = ("wide", "medium", "close")[index % 3]
        scene["time_of_day"] = ("day", "sunset", "night")[index % 3]
        scene["weather"] = ("clear", "rain")[index % 2]
        scene["prop"] = moral_story.PROPS[index % len(moral_story.PROPS)]
        speaker = scene["dialogue"][0]["character"]
        scene["actors"] = [{
            "character": speaker, "side": "left", "emotion": moral_story.EMOTIONS[index % 6],
            "action": moral_story.ACTIONS[index % len(moral_story.ACTIONS)],
        }]
        data["scenes"].append(scene)
    return data


class MoralStoryTests(unittest.TestCase):
    def test_probe_limits_metadata_scan_and_keeps_full_decode_available(self):
        stderr = (
            "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'sample.mp4':\n"
            "  Duration: 00:00:02.00, start: 0.000000, bitrate: 128 kb/s\n"
            "  Stream #0:0: Video: h264, 1280x720\n"
            "  Stream #0:1: Audio: aac, 48000 Hz\n"
        )
        response = SimpleNamespace(
            returncode=0, args=["ffmpeg"], stdout="", stderr=stderr,
        )
        with patch("moral_story.subprocess.run", return_value=response) as run:
            metadata = moral_story.probe("sample.mp4")
            metadata_command = run.call_args.args[0]
            audio = moral_story.probe("sample.mp4", decode=True)
            audio_command = run.call_args.args[0]

        self.assertEqual(metadata["format"]["duration"], "2.0")
        self.assertEqual(len(metadata["streams"]), 2)
        self.assertEqual(metadata_command[-5:], ["-t", "0", "-f", "null", "-"])
        self.assertEqual(audio, metadata)
        self.assertNotIn("-t", audio_command)

    def test_long_form_story_accepts_consistent_cast_and_varied_scenes(self):
        data = production_story()
        self.assertIs(moral_story.validate_story(data), data)

    def test_duration_floor_is_more_than_six_minutes_not_a_word_count_proxy(self):
        for duration in (60, 300, 360, 419.99, 480.01, 601, math.nan, math.inf):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                moral_story.validate_duration(duration)
        for duration in (420, 450, 480):
            moral_story.validate_duration(duration)
        for duration, expected in ((420, 420), (480.1, 480), (482, 480)):
            moral_story.validate_encoded_duration(duration, expected)
        for duration in (419.99, 482.01, math.nan):
            with self.assertRaises(ValueError):
                moral_story.validate_encoded_duration(duration, 480)

    def test_encoded_duration_allows_codec_tolerance_without_weakening_package_bounds(self):
        for duration, expected in ((420, 420), (480, 480), (480.1, 480)):
            with self.subTest(duration=duration):
                moral_story.validate_encoded_duration(duration, expected)
        for duration, expected in (
            (419.5, 420), (417.99, 420), (482.01, 480),
            (math.nan, 420), (math.inf, 480),
        ):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                moral_story.validate_encoded_duration(duration, expected)

    def test_every_character_has_a_unique_voice_and_spoken_line(self):
        data = production_story()
        self.assertEqual(
            {character["voice_profile"] for character in data["characters"]},
            set(moral_story.VOICE_PROFILES) & {"warm", "clear"},
        )
        self.assertEqual(
            len(set(moral_story.VOICE_PROFILES.values())), len(moral_story.VOICE_PROFILES),
        )
        self.assertEqual(
            {scene["dialogue"][0]["character"] for scene in data["scenes"]},
            {character["id"] for character in data["characters"]},
        )
        data["characters"][1]["voice_profile"] = data["characters"][0]["voice_profile"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            moral_story.validate_story(data)

    def test_kimi_truncation_retries_with_a_larger_output_budget(self):
        story = production_story()
        for character in story["characters"]:
            del character["voice_profile"]
        bodies = [
            {"choices": [{"finish_reason": "length", "message": {"content": ""}}],
             "usage": {"completion_tokens": 32768}},
            {"choices": [{"finish_reason": "stop",
                          "message": {"content": json.dumps(story, ensure_ascii=False)}}],
             "usage": {"completion_tokens": 12000}},
        ]
        responses = [self.stream_response(body["choices"][0]["message"]["content"],
                                          body["choices"][0]["finish_reason"])
                     for body in bodies]
        with patch.object(text_models.requests, "post", side_effect=responses) as post, patch.dict(
            os.environ, {"NVIDIA_API_KEY": "test-key"}, clear=True,
        ):
            story = moral_story.generate_story("A gentle teamwork story")
        self.assertEqual(len(story["scenes"]), 32)
        self.assertEqual([character["voice_profile"] for character in story["characters"]], ["warm", "clear"])
        self.assertEqual(post.call_args_list[0].args[0], text_models.NVIDIA_URL)
        self.assertEqual(post.call_args_list[0].kwargs["headers"]["Authorization"], "Bearer test-key")
        calls = [call.kwargs["json"] for call in post.call_args_list]
        self.assertEqual([call["max_tokens"] for call in calls], [32768, 49152])
        self.assertEqual(calls[0]["model"], "moonshotai/kimi-k3.1-pro")
        self.assertTrue(calls[0]["stream"])
        self.assertEqual(calls[0]["reasoning_effort"], "low")

    def test_story_generation_requires_a_secret_before_network_access(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
            text_models.requests, "post",
        ) as post:
            with self.assertRaisesRegex(RuntimeError, "NVIDIA_API_KEY"):
                moral_story.generate_story("a story")
        post.assert_not_called()

    def test_kimi_only_resume_keeps_saved_outline(self):
        response = self.stream_response(json.dumps(production_story(), ensure_ascii=False))
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"}, clear=True), \
             patch("text_models.requests.post", return_value=response) as post:
            path = Path(directory)
            (path / "outline.json").write_text(json.dumps({
                "topic": "garden", "variation": "saved-id", "outline": "दो मित्र और बीज",
            }, ensure_ascii=False), encoding="utf-8")
            moral_story.generate_story("garden", directory=path, resume_outline=True)
            prompt = post.call_args.kwargs["json"]["messages"][0]["content"]
            self.assertIn("दो मित्र और बीज", prompt)
            self.assertIn("saved-id", prompt)

    def test_kimi_k25_token_budget_is_capped(self):
        response = self.stream_response("ok")
        model = text_models.TextModel("Kimi", text_models.NVIDIA_URL, "moonshotai/kimi-k2.5", "key")
        with patch("text_models.requests.post", return_value=response) as post:
            self.assertEqual(model.complete("test", 49152), "ok")
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 32768)

    @staticmethod
    def completion(text):
        response = MoralStoryTests.stream_response(text)
        response.json = lambda: {"choices": [{"message": {"content": text}}]}
        return response

    @staticmethod
    def stream_response(text, finish_reason="stop"):
        events = [
            {"choices": [{"delta": {"reasoning_content": "private reasoning"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": text}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": finish_reason}]},
        ]
        lines = [line for event in events for line in ("data: " + json.dumps(event), "")]
        lines.extend(["data: [DONE]", ""])
        return SimpleNamespace(status_code=200, iter_lines=lambda **kwargs: iter(lines), close=lambda: None)

    def test_kimi_rejects_incomplete_or_failed_streams(self):
        cases = [
            ['data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}', ""],
            ['data: {"error":{"message":"unavailable"}}', ""],
            ['data: not-json', ""],
            ['data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]}', ""],
        ]
        for lines in cases:
            with self.subTest(lines=lines), self.assertRaises(text_models.ModelError):
                text_models.read_kimi_stream(
                    SimpleNamespace(iter_lines=lambda **kwargs: iter(lines)),
                    "Kimi", 100, float("inf"),
                )

    def test_failed_kimi_draft_can_resume_saved_outline_without_another_qwen_call(self):
        unavailable = SimpleNamespace(status_code=503, close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch.dict(os.environ, {
                "QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi",
            }, clear=True), patch("text_models.requests.post", side_effect=[
                self.completion("दो दोस्त और एक बगीचा"), unavailable, unavailable,
            ]) as post, patch("moral_story.time.sleep"):
                with self.assertRaisesRegex(RuntimeError, "503"):
                    moral_story.generate_story("garden", require_both=True, directory=path)
                saved = json.loads((path / "outline.json").read_text(encoding="utf-8"))
                self.assertEqual(post.call_count, 3)
            with patch.dict(os.environ, {"KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
                 patch("text_models.requests.post", return_value=self.stream_response(
                     json.dumps(production_story(), ensure_ascii=False),
                 )) as post:
                moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
                self.assertEqual(post.call_count, 1)
                self.assertEqual(post.call_args.args[0], text_models.NVIDIA_URL)
                self.assertEqual(post.call_args.kwargs["json"]["model"], "moonshotai/kimi-k3.1-pro")
                self.assertTrue(post.call_args.kwargs["json"]["stream"])
                prompt = post.call_args.kwargs["json"]["messages"][0]["content"]
                self.assertIn(saved["variation"], prompt)
                self.assertIn(saved["outline"], prompt)
                with self.assertRaisesRegex(ValueError, "topic differs"):
                    moral_story.generate_story("other", require_both=True, directory=path, resume_outline=True)
                post.assert_called_once()

    def test_failed_kimi_draft_can_resume_saved_outline_with_both_providers(self):
        unavailable = SimpleNamespace(status_code=503, close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch.dict(os.environ, {
                "QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi",
            }, clear=True), patch("text_models.requests.post", side_effect=[
                self.completion("दो दोस्त और एक बगीचा"), unavailable, unavailable,
            ]) as post:
                with self.assertRaisesRegex(RuntimeError, "503"):
                    moral_story.generate_story("garden", require_both=True, directory=path)
                saved = json.loads((path / "outline.json").read_text(encoding="utf-8"))
                self.assertEqual(post.call_count, 3)
                self.assertEqual(post.call_args_list[0].args[0], text_models.NVIDIA_URL)
                self.assertEqual(
                    [call.kwargs["json"]["model"] for call in post.call_args_list],
                    ["qwen/qwen4-35b-a3b", "moonshotai/kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro"],
                )
            with patch.dict(os.environ, {
                "QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi",
            }, clear=True), patch("text_models.requests.post", return_value=self.stream_response(
                json.dumps(production_story(), ensure_ascii=False),
            )) as post:
                moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
                self.assertEqual(post.call_count, 1)
                self.assertEqual(post.call_args.args[0], text_models.NVIDIA_URL)
                self.assertEqual(post.call_args.kwargs["json"]["model"], "moonshotai/kimi-k3.1-pro")
                self.assertTrue(post.call_args.kwargs["json"]["stream"])
                prompt = post.call_args.kwargs["json"]["messages"][0]["content"]
                self.assertIn(saved["variation"], prompt)
                self.assertIn(saved["outline"], prompt)

    def test_qwen_outline_guides_kimi_and_qwen_recovers_invalid_draft(self):
        responses = [
            self.completion("A lost basket"), self.completion("[]"),
            self.completion(json.dumps(production_story())),
        ]
        with patch.dict(os.environ, {"QWEN_API_KEY": "sk-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post:
            story = moral_story.generate_story("Sharing")
        self.assertEqual(len(story["scenes"]), 32)
        plan, draft, retry = post.call_args_list
        self.assertEqual(plan.args[0], text_models.DASHSCOPE_URL)
        self.assertEqual(draft.args[0], text_models.NVIDIA_URL)
        self.assertIn("A lost basket", draft.kwargs["json"]["messages"][0]["content"])
        self.assertEqual(retry.args[0], text_models.DASHSCOPE_URL)
        self.assertIn("failed validation", retry.kwargs["json"]["messages"][0]["content"])
        self.assertEqual(retry.kwargs["headers"]["Authorization"], "Bearer sk-qwen")

    def test_kimi_uses_nvidia_key_and_never_routes_to_moonshot(self):
        with patch.dict(os.environ, {
            "NVIDIA_API_KEY": "nvidia-key", "KIMI_API_KEY": "sk-moonshot",
            "KIMI_MODEL": "other-model",
        }, clear=True):
            model = text_models.kimi_model()
        self.assertEqual(model.url, text_models.NVIDIA_URL)
        self.assertEqual(model.model, "moonshotai/kimi-k3.1-pro")
        self.assertEqual(model.key, "nvidia-key")
        with patch.dict(os.environ, {"NVIDIA_API_KEY": "other", "KIMI_API_KEY": "nvapi-kimi"}, clear=True):
            self.assertEqual(text_models.kimi_model().key, "nvapi-kimi")
        with patch.dict(os.environ, {"KIMI_API_KEY": "sk-moonshot"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "NVIDIA NIM"):
                text_models.kimi_model()

    def test_qwen_only_writes_directly_using_nvidia_key(self):
        with patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-test"}, clear=True), \
             patch("text_models.requests.post", return_value=self.completion(json.dumps(production_story()))) as post:
            moral_story.generate_story("A new friend")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], text_models.NVIDIA_URL)
        self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen/qwen4-35b-a3b")

    def test_failed_outline_does_not_prevent_kimi_from_writing(self):
        responses = [SimpleNamespace(status_code=429), self.completion(json.dumps(production_story()))]
        with patch.dict(os.environ, {"QWEN_API_KEY": "sk-qwen", "NVIDIA_API_KEY": "test"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post:
            moral_story.generate_story("An apology")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "moonshotai/kimi-k3.1-pro")

    def test_production_requires_qwen_outline_and_valid_kimi_script(self):
        responses = [
            self.completion("दो दोस्त और एक खोई टोकरी"),
            self.completion(json.dumps(production_story())),
        ]
        with (
            patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True),
            patch("text_models.requests.post", side_effect=responses) as post,
        ):
            story = moral_story.generate_story("Sharing", require_both=True)
        self.assertEqual(len(story["scenes"]), 32)
        plan, first = post.call_args_list
        self.assertEqual(plan.kwargs["headers"]["Authorization"], "Bearer nvapi-qwen")
        self.assertEqual(first.kwargs["headers"]["Authorization"], "Bearer nvapi-kimi")
        self.assertIn("खोई टोकरी", first.kwargs["json"]["messages"][0]["content"])

    def test_completed_invalid_enum_is_saved_and_repaired_without_rewriting_speech(self):
        draft = production_story()
        draft["scenes"][0]["actors"][0]["action"] = "look"
        raw = json.dumps(draft, ensure_ascii=False)
        patch_response = json.dumps([{"path": ["scenes", 0, "actors", 0, "action"], "value": "listen"}])
        responses = [self.completion("दो मित्र और एक बगीचा"), self.stream_response(raw), self.completion(patch_response)]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post:
            path = Path(directory)
            story = moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertEqual(story["scenes"][0]["actors"][0]["action"], "listen")
            self.assertEqual(story["scenes"][0]["narration"], draft["scenes"][0]["narration"])
            self.assertEqual(story["scenes"][0]["dialogue"], draft["scenes"][0]["dialogue"])
            self.assertEqual((path / "kimi-draft-001.json").read_text(encoding="utf-8"), raw)
            self.assertEqual(post.call_count, 3)
            post.reset_mock(side_effect=True)
            post.return_value = self.completion(patch_response)
            recovered = moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
            self.assertEqual(recovered["scenes"][0]["actors"][0]["action"], "listen")
            post.assert_called_once()

    def test_visual_repair_rejects_changes_outside_invalid_enum(self):
        data = production_story()
        data["scenes"][0]["actors"][0]["action"] = "look"
        editor = SimpleNamespace(complete=unittest.mock.Mock(return_value=json.dumps([
            {"path": ["scenes", 0, "narration"], "value": "listen"},
        ])))
        with self.assertRaisesRegex(ValueError, "unknown"):
            moral_story.repair_visual_enums(data, editor, None)
        self.assertEqual(data["scenes"][0]["actors"][0]["action"], "look")

    def test_production_token_limit_retains_partial_and_retries_once(self):
        fragment = "अधूरी कहानी"
        raw = json.dumps(production_story(), ensure_ascii=False)
        responses = [
            self.completion("दो मित्र और एक बगीचा"),
            self.stream_response(fragment, "length"),
            self.stream_response(raw),
        ]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post, \
             patch("moral_story.time.sleep"):
            path = Path(directory)
            story = moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertEqual(len(story["scenes"]), 32)
            self.assertEqual((path / "kimi-draft-001.partial").read_text(encoding="utf-8"), fragment)
            self.assertEqual((path / "kimi-draft-002.json").read_text(encoding="utf-8"), raw)
            self.assertEqual([call.kwargs["json"]["max_tokens"] for call in post.call_args_list[1:]], [32768, 49152])
            post.reset_mock()
            moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
            post.assert_not_called()

    def test_production_invalid_draft_retries_with_specific_feedback(self):
        invalid = production_story()
        for scene in invalid["scenes"]:
            scene["dialogue"][0]["character"] = "asha"
            scene["actors"][0]["character"] = "asha"
        invalid_raw = json.dumps(invalid, ensure_ascii=False)
        valid_raw = json.dumps(production_story(), ensure_ascii=False)
        responses = [
            self.completion("दो मित्र और एक बगीचा"),
            self.stream_response(invalid_raw),
            self.stream_response(valid_raw),
        ]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post:
            path = Path(directory)
            moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertEqual((path / "kimi-draft-001.json").read_text(encoding="utf-8"), invalid_raw)
            self.assertEqual((path / "kimi-draft-002.json").read_text(encoding="utf-8"), valid_raw)
            prompt = post.call_args_list[2].kwargs["json"]["messages"][0]["content"]
            self.assertIn("missing dialogue for: dev", prompt)
            self.assertEqual(post.call_count, 3)

    def test_production_two_token_limits_keep_both_partials_and_stop(self):
        responses = [
            self.completion("दो मित्र और एक बगीचा"),
            self.stream_response("पहली अधूरी कहानी", "length"),
            self.stream_response("दूसरी अधूरी कहानी", "length"),
        ]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post, \
             patch("moral_story.time.sleep"):
            path = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "after two attempts"):
                moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertEqual((path / "kimi-draft-001.partial").read_text(encoding="utf-8"), "पहली अधूरी कहानी")
            self.assertEqual((path / "kimi-draft-002.partial").read_text(encoding="utf-8"), "दूसरी अधूरी कहानी")
            with self.assertRaisesRegex(RuntimeError, "partial Kimi draft"):
                moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
            self.assertEqual(post.call_count, 3)

    def test_saved_draft_reports_original_validation_and_visual_repair_errors(self):
        invalid = production_story()
        invalid["scenes"][0]["actors"][0]["action"] = "look"
        responses = [
            self.completion("दो मित्र और एक बगीचा"),
            self.stream_response(json.dumps(invalid, ensure_ascii=False)),
            self.completion("[]"),
            self.stream_response(json.dumps(invalid, ensure_ascii=False)),
            self.completion("[]"),
        ]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post:
            path = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Actor action.*Visual enum repair failed"):
                moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertEqual(post.call_count, 5)
            post.reset_mock(side_effect=True)
            post.return_value = self.completion("[]")
            with self.assertRaisesRegex(ValueError, "Actor action.*Visual enum repair failed"):
                moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
            post.assert_called_once()

    def test_saved_draft_reports_missing_speaker_when_no_visual_repair_exists(self):
        invalid = production_story()
        for scene in invalid["scenes"]:
            scene["dialogue"][0]["character"] = "asha"
            scene["actors"][0]["character"] = "asha"
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post") as post:
            path = Path(directory)
            (path / "outline.json").write_text(json.dumps({
                "topic": "garden", "variation": "saved-id", "outline": "दो मित्र",
            }), encoding="utf-8")
            (path / "kimi-draft-001.json").write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing dialogue for: dev.*No bounded visual enum repair"):
                moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
            post.assert_not_called()

    def test_visual_repair_io_failure_preserves_validation_error(self):
        invalid = production_story()
        invalid["scenes"][0]["actors"][0]["action"] = "look"
        with patch("moral_story.repair_visual_enums", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "Actor action.*disk full"):
                moral_story.validate_draft(invalid, object(), None)

    def test_permanent_visual_repair_failure_preserves_status_and_stops(self):
        invalid = production_story()
        invalid["scenes"][0]["actors"][0]["action"] = "look"
        failure = SimpleNamespace(status_code=401, close=lambda: None)
        responses = [
            self.completion("दो मित्र और एक बगीचा"),
            self.stream_response(json.dumps(invalid, ensure_ascii=False)),
            failure,
        ]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post:
            path = Path(directory)
            with self.assertRaisesRegex(text_models.ModelError, "Actor action.*HTTP 401") as caught:
                moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertIs(caught.exception.response, failure)
            self.assertFalse(caught.exception.retryable)
            self.assertTrue((path / "kimi-draft-001.json").is_file())
            self.assertEqual(post.call_count, 3)

    def test_interrupted_rewrite_blocks_recovery_of_older_complete_draft(self):
        invalid = production_story()
        for scene in invalid["scenes"]:
            scene["dialogue"][0]["character"] = "asha"
            scene["actors"][0]["character"] = "asha"
        fragment = "अधूरी कहानी"
        interrupted = SimpleNamespace(
            status_code=200,
            iter_lines=lambda **kwargs: iter([
                "data: " + json.dumps({"choices": [{"delta": {"content": fragment}}]}), "",
            ]),
            close=lambda: None,
        )
        responses = [
            self.completion("दो मित्र और एक बगीचा"),
            self.stream_response(json.dumps(invalid, ensure_ascii=False)),
            interrupted,
        ]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post:
            path = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Draft retained"):
                moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertTrue((path / "kimi-draft-001.json").is_file())
            self.assertEqual((path / "kimi-draft-002.partial").read_text(encoding="utf-8"), fragment)
            with self.assertRaisesRegex(RuntimeError, "partial Kimi draft"):
                moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
            self.assertEqual(post.call_count, 3)

    def test_partial_kimi_stream_is_retained_without_paid_retry(self):
        fragment = "प्रारंभिक कहानी"
        response = SimpleNamespace(
            status_code=200,
            iter_lines=lambda **kwargs: iter([
                "data: " + json.dumps({"choices": [{"delta": {"content": fragment}}]}), "",
            ]),
            close=lambda: None,
        )
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=[self.completion("दो मित्र और एक बगीचा"), response]) as post:
            path = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Draft retained"):
                moral_story.generate_story("garden", require_both=True, directory=path)
            self.assertEqual((path / "kimi-draft-001.partial").read_text(encoding="utf-8"), fragment)
            self.assertEqual(post.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, "partial Kimi draft"):
                moral_story.generate_story("garden", require_both=True, directory=path, resume_outline=True)
            self.assertEqual(post.call_count, 2)

    def test_partial_stream_is_preserved_when_deadline_expires(self):
        response = self.stream_response("हिंदी कहानी")
        fragments = []
        with patch("text_models.time.monotonic", side_effect=[1, 1, 1, 1, 1, 11]):
            with self.assertRaisesRegex(text_models.ModelError, "time limit"):
                text_models.read_kimi_stream(response, "Kimi", 100, 10, fragments.append)
        self.assertEqual(fragments, ["हिंदी कहानी"])

    def test_production_never_downgrades_to_one_provider(self):
        with (
            patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen"}, clear=True),
            patch("text_models.requests.post", return_value=SimpleNamespace(status_code=401)) as post,
        ):
            with self.assertRaisesRegex(RuntimeError, "KIMI_API_KEY"):
                moral_story.generate_story("", require_both=True)
            post.assert_not_called()
            os.environ["KIMI_API_KEY"] = "nvapi-kimi"
            with self.assertRaisesRegex(text_models.ModelError, "401"):
                moral_story.generate_story("", require_both=True)
            post.assert_called_once()

    def test_transient_qwen_outline_error_retries_once_without_switching(self):
        for failure in (SimpleNamespace(status_code=429), SimpleNamespace(status_code=503),
                        text_models.requests.Timeout("timeout")):
            with self.subTest(failure=failure), \
                 patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
                 patch("text_models.requests.post", side_effect=[
                     failure, self.completion("दो मित्र"),
                     self.completion(json.dumps(production_story(), ensure_ascii=False)),
                 ]) as post, patch("moral_story.time.sleep") as sleep:
                moral_story.generate_story("garden", require_both=True)
                self.assertEqual([call.kwargs["json"]["model"] for call in post.call_args_list],
                                 ["qwen/qwen4-35b-a3b", "qwen/qwen4-35b-a3b", "moonshotai/kimi-k3.1-pro"])
                sleep.assert_called_once_with(3)

    def test_repeated_transient_qwen_outline_error_stops_before_kimi(self):
        with patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", return_value=SimpleNamespace(status_code=503)) as post, \
             patch("moral_story.time.sleep") as sleep:
            with self.assertRaisesRegex(text_models.ModelError, "503"):
                moral_story.generate_story("garden", require_both=True)
            self.assertEqual(post.call_count, 2)
            sleep.assert_called_once_with(3)

    def test_permanent_kimi_http_error_is_not_retried(self):
        responses = [self.completion("दो मित्र"), SimpleNamespace(status_code=401, close=lambda: None)]
        with patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post, \
             patch("moral_story.time.sleep") as sleep:
            with self.assertRaises(text_models.ModelError) as caught:
                moral_story.generate_story("garden", require_both=True)
            self.assertEqual(caught.exception.response.status_code, 401)
            self.assertEqual(post.call_count, 2)
            sleep.assert_not_called()

    def test_transient_kimi_http_error_has_one_delayed_retry(self):
        responses = [self.completion("दो मित्र"), SimpleNamespace(status_code=503, close=lambda: None),
                     self.completion(json.dumps(production_story(), ensure_ascii=False))]
        with patch.dict(os.environ, {"QWEN_API_KEY": "nvapi-qwen", "KIMI_API_KEY": "nvapi-kimi"}, clear=True), \
             patch("text_models.requests.post", side_effect=responses) as post, \
             patch("moral_story.time.sleep") as sleep:
            moral_story.generate_story("garden", require_both=True)
            self.assertEqual(post.call_count, 3)
            sleep.assert_called_once_with(3)
    def test_http_model_error_retains_response_for_callers(self):
        response = SimpleNamespace(status_code=401)
        model = text_models.TextModel("Qwen", text_models.DASHSCOPE_URL, "qwen-plus", "test-key")
        with patch("text_models.requests.post", return_value=response):
            with self.assertRaisesRegex(text_models.ModelError, "HTTP 401") as caught:
                model.complete("test prompt", 128)
        self.assertIs(caught.exception.response, response)

    def test_qwen_check_rejects_invalid_results_without_fallback(self):
        for response in (SimpleNamespace(status_code=401), self.completion(""), self.completion("hello")):
            with patch.dict(os.environ, {"QWEN_API_KEY": "sk-qwen", "NVIDIA_API_KEY": "test"}, clear=True), \
                 patch("text_models.requests.post", return_value=response) as post, \
                 self.assertRaises(text_models.ModelError):
                text_models.check_qwen()
            post.assert_called_once()
            self.assertEqual(post.call_args.args[0], text_models.DASHSCOPE_URL)

    def test_unsupported_visuals_and_missing_cast_fail_before_paid_narration(self):
        for field, value in (("location", "spaceship"), ("camera", "unknown"), ("prop", "dragon")):
            data = production_story()
            data["scenes"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                moral_story.validate_story(data)

    def test_safety_covers_public_metadata_and_cast_with_inflections(self):
        for field in ("title", "description", "moral", "name"):
            for unsafe in ("गालियाँ", "हथियारों", "ज़हर"):
                data = production_story()
                if field == "name":
                    data["characters"][0]["name"] = unsafe
                else:
                    data[field] = unsafe
                with self.subTest(field=field, unsafe=unsafe), self.assertRaisesRegex(ValueError, "unsuitable"):
                    moral_story.validate_story(data)
        self.assertFalse(moral_story._contains_unsafe_story_term("बंगाली कंगाली begun"))

    def test_corrupt_timing_cache_is_logged_and_rebuilt_atomically(self):
        class FakeCommunicate:
            def __init__(self, *args, **kwargs):
                pass

            async def stream(self):
                yield {"type": "audio", "data": b"audio"}
                yield {"type": "WordBoundary", "text": "नमस्ते", "offset": 0, "duration": 10000000}

        async def run(directory):
            return await moral_story.synthesize_line(
                "नमस्ते", directory, 1, "narrator", "voice", "+0Hz", "+0%", asyncio.Semaphore(1),
            )

        with tempfile.TemporaryDirectory() as directory, \
             patch("edge_tts.Communicate", FakeCommunicate), \
             patch("moral_story.probe", return_value={"format": {"duration": "1"}}), \
             patch("builtins.print") as log:
            path = Path(directory)
            (path / "line_001_narrator.mp3").write_bytes(b"old")
            (path / "line_001_narrator.json").write_text("{broken", encoding="utf-8")
            result = asyncio.run(run(path))
            self.assertEqual(result["words"][0]["text"], "नमस्ते")
            self.assertTrue(any("invalid cache" in str(call) for call in log.call_args_list))
            self.assertTrue(json.loads((path / "line_001_narrator.json").read_text(encoding="utf-8"))["fingerprint"])
            self.assertFalse((path / "line_001_narrator.json.tmp").exists())
            with patch("edge_tts.Communicate", side_effect=AssertionError("cache should avoid TTS")):
                cached = asyncio.run(run(path))
            self.assertEqual(cached["words"], result["words"])

    def test_cross_drive_font_staging(self):
        with tempfile.TemporaryDirectory() as directory, patch("anime_renderer.os.path.relpath", side_effect=ValueError):
            path = Path(directory)
            self.assertEqual(anime_renderer.caption_font_dir(path), "fonts")
            self.assertTrue(any((path / "fonts").iterdir()))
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
        dialogue = [{"character": "asha", "text": "यह अलग और नया संवाद है।"}]
        data["scenes"][1] = {
            **deepcopy(data["scenes"][0]), "narration": narration, "dialogue": dialogue,
        }
        with self.assertRaisesRegex(ValueError, "visual direction"):
            moral_story.validate_story(data)

    def test_unsafe_hindi_terms_match_words_not_substrings(self):
        data = production_story()
        data["scenes"][0]["narration"] = data["scenes"][0]["narration"].replace("सच्चाई", "बंगाली")
        data["scenes"][1]["dialogue"][0]["text"] = (
            data["scenes"][1]["dialogue"][0]["text"].replace("सही", "कंगाली")
        )
        self.assertIs(moral_story.validate_story(data), data)
        self.assertFalse(moral_story._contains_unsafe_story_term("गाली\u093e"))
        self.assertTrue(moral_story._contains_unsafe_story_term("murderer"))
        self.assertTrue(moral_story._contains_unsafe_story_term("weapons"))

        for field in ("narration", "dialogue"):
            data = production_story()
            if field == "narration":
                data["scenes"][0]["narration"] = data["scenes"][0]["narration"].replace("सच्चाई", "गाली।")
            else:
                data["scenes"][0]["dialogue"][0]["text"] = (
                    data["scenes"][0]["dialogue"][0]["text"].replace("सही", "गाली।")
                )
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "language unsuitable"):
                moral_story.validate_story(data)

    def test_inflected_hindi_terms_and_nukta_spelling_are_screened(self):
        for term in ("हथियारों", "बंदूकें", "बंदूकों", "गालियाँ", "गालियां", "गालियों",
                     "ज़हर", "ज़हर"):
            for field in ("narration", "dialogue"):
                data = moral_story.preview_story()
                if field == "narration":
                    data["scenes"][0]["narration"] += f" {term}।"
                else:
                    data["scenes"][0]["dialogue"][0]["text"] += f" {term}।"
                with self.subTest(term=term, field=field), self.assertRaisesRegex(ValueError, "unsuitable"):
                    moral_story.validate_story(data, preview=True)
        for text in ("बंगाली", "कंगाली", "हथियारोंवाला", "बंदूकेंघर", "गालियाँवाली"):
            with self.subTest(text=text):
                self.assertFalse(moral_story._contains_unsafe_story_term(text))

    def test_audience_visible_metadata_and_character_names_are_screened(self):
        for preview in (False, True):
            for field in ("title", "description", "moral", "name"):
                data = moral_story.preview_story() if preview else production_story()
                if field == "name":
                    data["characters"][0]["name"] = "गालियाँ"
                else:
                    data[field] += " हथियारों।"
                with self.subTest(preview=preview, field=field), self.assertRaisesRegex(
                    ValueError, f"{field} contains language unsuitable"
                ):
                    moral_story.validate_story(data, preview=preview)
            data = moral_story.preview_story() if preview else production_story()
            data["title"] = "बंगाली दोस्त"
            data["characters"][0]["name"] = "बंगाली"
            self.assertIs(moral_story.validate_story(data, preview=preview), data)

    def test_missing_speakers_are_named_in_validation_and_rewrite_feedback(self):
        invalid_story = production_story()
        for scene in invalid_story["scenes"]:
            scene["dialogue"][0]["character"] = "asha"
            scene["actors"][0]["character"] = "asha"
        with self.assertRaisesRegex(ValueError, "missing dialogue for: dev"):
            moral_story.validate_story(invalid_story)
        self.assertIn("every character must speak in at least one scene", moral_story.story_prompt())

        valid_story = production_story()
        responses = [
            self.completion(json.dumps(invalid_story, ensure_ascii=False)),
            self.completion(json.dumps(valid_story, ensure_ascii=False)),
        ]
        with (
            patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"}, clear=True),
            patch("text_models.requests.post", side_effect=responses) as post,
        ):
            story = moral_story.generate_story("A gentle teamwork story")
        self.assertEqual(len(story["scenes"]), 32)
        retry_prompt = post.call_args_list[1].kwargs["json"]["messages"][0]["content"]
        self.assertIn("missing dialogue for: dev", retry_prompt)
        self.assertIn("every character must speak at least once", retry_prompt)

    def test_short_metadata_and_short_production_scripts_are_rejected(self):
        data = production_story()
        data["title"] += " #Shorts"
        with self.assertRaises(ValueError):
            moral_story.validate_story(data)
        with self.assertRaises(ValueError):
            moral_story.validate_story(moral_story.preview_story())

    def test_preview_never_calls_story_apis_even_on_resume(self):
        async def fake_synthesis(*_args):
            return {"audio": "test.mp3", "duration": 3, "words": [{"text": "test", "start": 0, "end": 1}]}

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(moral_story, "generate_story", side_effect=AssertionError("Kimi called")),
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
            with self.assertRaisesRegex(ValueError, "safety range"):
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
        speaking, _ = anime_renderer.actor_image(cast[actor["character"]], actor, .3, 2, 1, True)
        quiet, _ = anime_renderer.actor_image(cast[actor["character"]], actor, .3, 2, 0, False)
        self.assertIsNotNone(ImageChops.difference(speaking.convert("RGB"), quiet.convert("RGB")).getbbox())

    def test_thinking_child_carries_props_below_the_face_on_either_side(self):
        story = moral_story.preview_story()
        child = story["characters"][0]
        actor = story["scenes"][0]["actors"][0]
        for side in ("left", "right"):
            figure, (x, y) = anime_renderer.actor_image(child, {**actor, "side": side}, .5, 2)
            self.assertGreater(y - 20, figure.height // 2)
            self.assertGreater(figure.getpixel((round(x), round(y)))[3], 200)


@unittest.skipUnless(Path(moral_story.FFMPEG).is_file(), "Bundled FFmpeg is required.")
class AnimeAssemblyTests(unittest.TestCase):
    def test_tempo_calibration_uses_real_audio_and_is_not_cumulative(self):
        for source_duration, expected, direction in ((496.58, 475, 1), (409, 425, -1)):
            with self.subTest(source_duration=source_duration), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                source = directory / "original.wav"
                subprocess.run(
                    [moral_story.FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                     f"sine=frequency=440:duration={source_duration}", "-c:a", "pcm_s16le", str(source)],
                    check=True, capture_output=True, timeout=30,
                )
                original = [{"audio": source.name, "duration": source_duration, "words": [
                    {"text": "नमस्ते", "start": 10, "end": 11, "speaker": "asha"},
                ]}]
                result = moral_story.calibrate_scene_audio(original, directory)
                tempo = source_duration / expected
                self.assertAlmostEqual(result[0]["duration"], expected, delta=1)
                self.assertAlmostEqual(result[0]["words"][0]["start"], 10 / tempo)
                self.assertAlmostEqual(result[0]["words"][0]["end"], 11 / tempo)
                self.assertEqual(result[0]["words"][0]["text"], "नमस्ते")
                self.assertEqual(result[0]["words"][0]["speaker"], "asha")
                self.assertEqual(original[0]["words"][0]["start"], 10)
                again = moral_story.calibrate_scene_audio(original, directory)
                self.assertAlmostEqual(again[0]["duration"], result[0]["duration"], delta=.01)
                self.assertEqual(again[0]["words"], result[0]["words"])
                self.assertEqual((tempo > 1) - (tempo < 1), direction)
                self.assertTrue(source.is_file())

    def test_tempo_calibration_rejects_large_deviation_and_leaves_valid_audio_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            valid = [{"audio": "original.m4a", "duration": 450, "words": []}]
            with patch("moral_story.subprocess.run") as run:
                self.assertIs(moral_story.calibrate_scene_audio(valid, path), valid)
                for duration in (300, 600, math.inf):
                    with self.assertRaises(ValueError):
                        moral_story.calibrate_scene_audio([{"duration": duration}], path)
                run.assert_not_called()

    def test_real_encoding_captions_audio_and_duration_gate(self):
        with tempfile.TemporaryDirectory(prefix="anime test ") as temporary:
            directory = Path(temporary)
            audio = directory / "voice.wav"
            subprocess.run(
                [moral_story.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                 str(audio)], check=True, capture_output=True, timeout=15,
            )
            story = moral_story.preview_story()
            scene = {**story["scenes"][0], "audio": audio.name, "duration": 1,
                     "words": [{"text": "सच्चाई की जीत", "start": 0, "end": .45,
                                "speaker": "narrator"},
                               {"text": "मिलकर मदद करें", "start": .5, "end": .9,
                                "speaker": "asha"}]}
            package = {"characters": story["characters"], "scenes": [scene], "duration": 1, "preview": True}
            path = directory / "package.json"
            path.write_text(json.dumps(package), encoding="utf-8")
            clips = directory / "clips"
            anime_renderer.render_scene(directory, 1, clips)
            captions = (clips / "scene_001.ass").read_text(encoding="utf-8")
            for text in ("कथावाचक", "सच्चाई की जीत", "आशा", "मिलकर मदद करें"):
                self.assertIn(text, captions)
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
