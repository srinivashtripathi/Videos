import asyncio
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import edge_tts
from PIL import Image

import engine


class EngineResilienceTests(unittest.IsolatedAsyncioTestCase):
    def test_video_generation_uses_video_models_not_text_only_models(self):
        with (
            patch.dict(os.environ, {"POLLINATIONS_API_KEY": "test-key"}, clear=True),
            patch("engine.PollinationsHub", return_value=object()),
            patch("engine.ClaudeHealer", return_value=object()),
        ):
            safeguards = engine.APISafeguardManager()

        self.assertEqual(safeguards.claude_model, "claude-sonnet-5-5")
        self.assertEqual(
            safeguards.prefs["text"][:2],
            ["openai/gpt-6-luna", "z-ai/glm-5.3-flash"],
        )
        self.assertIn("google/veo-3.1-fast", safeguards.prefs["video"])
        self.assertNotIn("openai/gpt-6-luna", safeguards.prefs["video"])
        self.assertNotIn("z-ai/glm-5.3-flash", safeguards.prefs["video"])

    def test_topic_classifier_covers_requested_educational_domains(self):
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("Ancient Roman ruins uncovered"), "history")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("NASA reports a new planet"), "science")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("Award-winning science experiment"), "science")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("A new proof in number theory"), "mathematics")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("New research in behavioral economics"), "social_sciences")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("An unexpected fact about bridges"), "general_knowledge")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("A viral Reddit creator trend"), "internet_culture")

    def test_scheduled_topic_domain_rotates_across_five_subjects(self):
        first_run = datetime(2026, 1, 1, 8, tzinfo=timezone.utc)
        with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            domains = [
                engine.PeakTrendCrawler._scheduled_topic_domain(
                    first_run + timedelta(hours=12 * slot)
                )
                for slot in range(5)
            ]

        self.assertEqual(
            set(domains),
            {"mathematics", "science", "social_sciences", "general_knowledge", "history"},
        )

    def test_manual_runs_do_not_force_scheduled_subject(self):
        with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "workflow_dispatch"}):
            self.assertIsNone(
                engine.PeakTrendCrawler._scheduled_topic_domain(
                    datetime(2026, 1, 1, 8, tzinfo=timezone.utc)
                )
            )

    def test_scheduled_run_uses_evergreen_fallback_when_subject_is_missing(self):
        safeguards = SimpleNamespace(
            poll=SimpleNamespace(embed_texts=lambda texts, preferences: []),
            prefs={"embeddings": []},
        )
        with (
            patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}),
            patch.object(engine.PeakTrendCrawler, "_load_used_topics", return_value=set()),
            patch.object(
                engine.PeakTrendCrawler,
                "_fetch_google_trends",
                return_value=[
                    {
                        "title": "A notable event from world history",
                        "source": "news",
                        "domain": "history",
                        "base_score": 1.0,
                    }
                ],
            ),
            patch.object(engine.PeakTrendCrawler, "_fetch_google_news_india", return_value=[]),
            patch.object(engine.PeakTrendCrawler, "_fetch_reddit_velocity", return_value=[]),
            patch.object(
                engine.PeakTrendCrawler,
                "_scheduled_topic_domain",
                return_value="mathematics",
            ),
            patch.object(engine.PeakTrendCrawler, "_save_used_topic") as save_topic,
        ):
            topic = engine.PeakTrendCrawler.get_best_viral_topic(safeguards)

        self.assertEqual(
            topic,
            engine.PeakTrendCrawler.SCHEDULED_FALLBACK_TOPICS["mathematics"],
        )
        save_topic.assert_called_once_with(topic)

    def test_topic_shortlist_prefers_distinct_domains(self):
        candidates = [
            {"title": "Science 1", "domain": "science"},
            {"title": "Science 2", "domain": "science"},
            {"title": "History", "domain": "history"},
            {"title": "Internet", "domain": "internet_culture"},
            {"title": "Culture", "domain": "arts_and_culture"},
            {"title": "Science 3", "domain": "science"},
        ]

        shortlist = engine.PeakTrendCrawler._diverse_shortlist(candidates, limit=4)

        self.assertEqual(
            [item["domain"] for item in shortlist],
            ["science", "history", "internet_culture", "arts_and_culture"],
        )

    def test_video_generation_rejects_landscape_model_output_and_fails_over(self):
        class FakeVideoClip:
            def __init__(self, path, width, height):
                self.duration = 5
                self.w = width
                self.h = height
                self.closed = False

            def get_frame(self, timestamp):
                return engine.np.full((64, 64, 3), int(timestamp * 40), dtype=engine.np.uint8)

            def close(self):
                self.closed = True

        rejected_clip = FakeVideoClip("unused", 1920, 1080)
        accepted_clip = FakeVideoClip("unused", 720, 1280)
        poll = object.__new__(engine.PollinationsHub)
        poll.catalog = {"video": ["first-model", "second-model"]}
        poll.headers = {}
        response = SimpleNamespace(
            content=b"x" * 30000,
            headers={"Content-Type": "video/mp4"},
            raise_for_status=lambda: None,
        )

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("engine.requests.get", return_value=response) as get,
                patch(
                    "engine.VideoFileClip",
                    side_effect=[rejected_clip, accepted_clip],
                ),
            ):
                result = poll.generate_video("explorer runs", str(output_path), [])

            self.assertEqual(result, str(output_path))
            self.assertEqual(output_path.read_bytes(), response.content)
            self.assertEqual(get.call_count, 2)
            self.assertTrue(rejected_clip.closed)
            self.assertFalse((Path(directory) / "scene.part.mp4").exists())

    def test_video_generation_stops_retrying_models_after_payment_required(self):
        poll = object.__new__(engine.PollinationsHub)
        poll.catalog = {"video": ["first-model", "second-model"]}
        poll.headers = {}
        response = SimpleNamespace(
            raise_for_status=lambda: (_ for _ in ()).throw(
                engine.requests.HTTPError(
                    "Payment Required",
                    response=SimpleNamespace(status_code=402),
                )
            )
        )

        with patch("engine.requests.get", return_value=response) as get:
            self.assertIsNone(
                poll.generate_video("animated scene", "scene.mp4", ["first-model"])
            )
            self.assertIsNone(
                poll.generate_video("another scene", "scene-2.mp4", ["first-model"])
            )

        self.assertEqual(get.call_count, 1)
        self.assertTrue(poll.video_generation_unavailable)

    def test_video_generation_rejects_motionless_clips(self):
        clip = SimpleNamespace(
            duration=5,
            w=720,
            h=1280,
            get_frame=lambda timestamp: engine.np.zeros((64, 64, 3), dtype=engine.np.uint8),
        )

        with self.assertRaisesRegex(ValueError, "no discernible motion"):
            engine.validate_video_clip(clip)

    def test_comfyui_ltx_workflow_uploads_keyframe_and_saves_valid_clip(self):
        class FakeVideoClip:
            duration = 5
            w = 720
            h = 1280

            def get_frame(self, timestamp):
                return engine.np.full((64, 64, 3), int(timestamp * 40), dtype=engine.np.uint8)

            def close(self):
                pass

        class FakeResponse:
            def __init__(self, *, data=None, content=b""):
                self.data = data
                self.content = content

            def raise_for_status(self):
                pass

            def json(self):
                return self.data

        video_bytes = b"v" * 30000
        with tempfile.TemporaryDirectory() as directory:
            workflow_path = Path(directory) / "ltx_api.json"
            workflow_path.write_text(
                json.dumps(
                    {
                        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{PROMPT}}"}},
                        "2": {"class_type": "LoadImage", "inputs": {"image": "{{IMAGE}}"}},
                    }
                ),
                encoding="utf-8",
            )
            image_path = Path(directory) / "keyframe.jpg"
            image_path.write_bytes(b"keyframe")
            output_path = Path(directory) / "scene.mp4"
            comfy = engine.ComfyUIVideoHub(
                "https://comfy.example",
                "test-api-key",
                str(workflow_path),
                poll_interval=0,
            )
            post_responses = [
                FakeResponse(data={"name": "keyframe.jpg", "subfolder": ""}),
                FakeResponse(data={"prompt_id": "job-1"}),
            ]
            get_responses = [
                FakeResponse(
                    data={
                        "job-1": {
                            "status": {"status_str": "success", "completed": True},
                            "outputs": {
                                "3": {
                                    "videos": [
                                        {
                                            "filename": "ltx.mp4",
                                            "subfolder": "video",
                                            "type": "output",
                                        }
                                    ]
                                }
                            },
                        }
                    }
                ),
                FakeResponse(content=video_bytes),
            ]

            with (
                patch("engine.requests.post", side_effect=post_responses) as post,
                patch("engine.requests.get", side_effect=get_responses) as get,
                patch("engine.VideoFileClip", return_value=FakeVideoClip()),
            ):
                result = comfy.generate_video(
                    "Photorealistic subject moves naturally",
                    str(image_path),
                    str(output_path),
                )

            self.assertEqual(result, str(output_path))
            self.assertEqual(output_path.read_bytes(), video_bytes)
            queued_workflow = post.call_args.kwargs["json"]["prompt"]
            self.assertEqual(queued_workflow["1"]["inputs"]["text"], "Photorealistic subject moves naturally")
            self.assertEqual(queued_workflow["2"]["inputs"]["image"], "keyframe.jpg")
            self.assertEqual(get.call_args.kwargs["params"]["filename"], "ltx.mp4")
            self.assertFalse((Path(directory) / "scene.part.mp4").exists())

    def test_fal_wan_video_submits_polls_and_validates_result(self):
        class FakeVideoClip:
            duration = 5
            w = 720
            h = 1280

            def get_frame(self, timestamp):
                return engine.np.full((64, 64, 3), int(timestamp * 40), dtype=engine.np.uint8)

            def close(self):
                pass

        class FakeResponse:
            def __init__(self, *, data=None, content=b""):
                self.data = data
                self.content = content

            def raise_for_status(self):
                pass

            def json(self):
                return self.data

        poll = engine.FalVideoHub("test-fal-key", poll_interval=0)
        video_bytes = b"v" * 30000
        get_responses = [
            FakeResponse(data={"status": "COMPLETED"}),
            FakeResponse(data={"video": {"url": "https://v3.fal.media/files/scene.mp4"}}),
            FakeResponse(content=video_bytes),
        ]
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "keyframe.jpg"
            image_path.write_bytes(b"keyframe")
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("engine.requests.post", return_value=FakeResponse(data={
                    "status_url": "https://queue.fal.run/request/status",
                    "response_url": "https://queue.fal.run/request",
                })) as post,
                patch("engine.requests.get", side_effect=get_responses),
                patch("engine.VideoFileClip", return_value=FakeVideoClip()),
                patch("engine.time.sleep"),
            ):
                result = poll.generate_video("A subject moves", str(image_path), str(output_path))

            self.assertEqual(result, str(output_path))
            self.assertEqual(output_path.read_bytes(), video_bytes)
            self.assertEqual(post.call_args.kwargs["json"]["num_frames"], 81)
            self.assertTrue(post.call_args.kwargs["json"]["image_url"].endswith("a2V5ZnJhbWU="))
            self.assertFalse((Path(directory) / "scene.part.mp4").exists())

    def test_full_video_scene_refuses_still_fallback(self):
        poll = SimpleNamespace(
            generate_image=lambda prompt, path, preferred: path,
            upload_media=lambda path: "https://example.test/keyframe.jpg",
            generate_video=lambda *args, **kwargs: None,
        )
        safeguards = SimpleNamespace(
            fal=engine.FalVideoHub(""),
            poll=poll,
            prefs={"image": [], "video": []},
        )

        with self.assertRaisesRegex(RuntimeError, "Refusing to publish a still-image fallback"):
            engine.MediaEngine.generate_animated_scene(
                {"image_prompt": "an explorer", "motion_prompt": "the explorer runs"},
                1,
                safeguards,
                use_ai_video=True,
                require_ai_video=True,
            )

    def test_scene_prefers_configured_comfyui_video_provider(self):
        poll = SimpleNamespace(
            generate_image=lambda prompt, path, preferred: path,
            upload_media=lambda path: self.fail("Pollinations should not run after ComfyUI success"),
            generate_video=lambda *args, **kwargs: self.fail(
                "Pollinations video should not run after ComfyUI success"
            ),
        )
        comfy = SimpleNamespace(
            enabled=True,
            generate_video=lambda prompt, image_path, out_path: out_path,
        )
        safeguards = SimpleNamespace(
            comfy=comfy,
            fal=engine.FalVideoHub(""),
            poll=poll,
            prefs={"image": [], "video": []},
        )

        result = engine.MediaEngine.generate_animated_scene(
            {"image_prompt": "an explorer", "motion_prompt": "the explorer runs"},
            1,
            safeguards,
            use_ai_video=True,
            require_ai_video=True,
        )

        self.assertEqual(result, ("video", "scene_1.mp4"))

    def test_image_generation_validates_and_normalizes_image_payload(self):
        image_bytes = BytesIO()
        Image.effect_noise((512, 768), 80).convert("RGB").save(image_bytes, format="PNG")
        response = SimpleNamespace(
            content=image_bytes.getvalue(),
            headers={"Content-Type": "image/png"},
            raise_for_status=lambda: None,
        )
        poll = object.__new__(engine.PollinationsHub)
        poll.catalog = {"image": ["image-model"]}
        poll.headers = {}

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.jpg"
            with patch("engine.requests.get", return_value=response):
                result = poll.generate_image("3D animated forest", str(output_path), [])

            self.assertEqual(result, str(output_path))
            with Image.open(output_path) as generated_image:
                self.assertEqual(generated_image.format, "JPEG")
                self.assertEqual(generated_image.size, (512, 768))

    def test_anthropic_response_skips_thinking_blocks(self):
        response = SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text='{"script": "A story"}'),
            ]
        )

        self.assertEqual(engine.anthropic_response_text(response), '{"script": "A story"}')

    def test_anthropic_response_reads_mapping_blocks(self):
        response = {
            "content": [
                {"type": "thinking", "thinking": "draft"},
                {"type": "text", "text": "  A story  "},
            ]
        }

        self.assertEqual(engine.anthropic_response_text(response), "A story")

    def test_anthropic_response_requires_a_text_block(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="thinking")],
            stop_reason="max_tokens",
        )

        with self.assertRaisesRegex(ValueError, "stop_reason='max_tokens'.*block_types"):
            engine.anthropic_response_text(response)

    def test_tts_rate_calibration_targets_duration_and_enforces_safe_bounds(self):
        self.assertEqual(engine.calibrated_tts_rate("+10%", 66.96, 60.5), "+22%")
        self.assertEqual(engine.calibrated_tts_rate("+10%", 100, 60.5), "+35%")
        self.assertEqual(engine.calibrated_tts_rate("+10%", 40, 60.5), "-20%")
        with self.assertRaisesRegex(ValueError, "Unsupported Hindi voice rate"):
            engine.calibrated_tts_rate("fast", 60, 60)

    def test_short_duration_accepts_calibration_drift_but_enforces_youtube_limit(self):
        self.assertTrue(engine.is_youtube_short_duration(66.96))
        self.assertTrue(engine.is_youtube_short_duration(180))
        self.assertFalse(engine.is_youtube_short_duration(0))
        self.assertFalse(engine.is_youtube_short_duration(180.01))

    async def test_voiceover_retries_and_uses_fallback_voice(self):
        requested_voices = []

        class FakeCommunicate:
            def __init__(self, *, voice, **kwargs):
                self.voice = voice

            async def stream(self):
                requested_voices.append(self.voice)
                if self.voice == "hi-IN-MadhurNeural":
                    raise edge_tts.exceptions.NoAudioReceived("temporary service failure")
                yield {"type": "audio", "data": b"audio"}

        class FakeSubMaker:
            def feed(self, chunk):
                pass

            def get_srt(self):
                return ""

        settings = SimpleNamespace(
            hindi_voice="hi-IN-MadhurNeural",
            hindi_rate="+10%",
            hindi_pitch="+2Hz",
        )
        previous_directory = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                audio_path = Path(directory) / "audio_hi.mp3"
                with (
                    patch("engine.edge_tts.Communicate", FakeCommunicate),
                    patch("engine.edge_tts.SubMaker", FakeSubMaker),
                    patch("engine.asyncio.sleep", new=AsyncMock()),
                ):
                    result_path, _ = await engine.MediaEngine.generate_hindi_voiceover(
                        "एक रहस्यमयी कहानी।", settings, str(audio_path)
                    )

                self.assertEqual(Path(result_path).read_bytes(), b"audio")
                self.assertEqual(
                    requested_voices,
                    ["hi-IN-MadhurNeural", "hi-IN-MadhurNeural", "hi-IN-SwaraNeural"],
                )
            finally:
                os.chdir(previous_directory)


if __name__ == "__main__":
    unittest.main()
