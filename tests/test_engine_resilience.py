import asyncio
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import edge_tts
from PIL import Image

import engine


class EngineResilienceTests(unittest.IsolatedAsyncioTestCase):
    def test_nvidia_configuration_uses_current_text_model_and_claude(self):
        with (
            patch.dict(
                os.environ,
                {"NVIDIA_API_KEY": "test-key", "CLAUDE_API_KEY": "claude-key"},
                clear=True,
            ),
            patch(
                "engine.NvidiaBuildHub",
                return_value=SimpleNamespace(image_endpoint="https://image.test"),
            ),
            patch("engine.ComfyUIVideoHub"),
            patch("engine.FalVideoHub"),
            patch("engine.ClaudeHealer", return_value=object()),
        ):
            safeguards = engine.APISafeguardManager()

        self.assertEqual(safeguards.claude_model, "claude-sonnet-5-5")
        self.assertEqual(
            safeguards.prefs["text"],
            ["mistralai/mistral-large-3-675b-instruct-2512"],
        )
        self.assertNotIn("poll", safeguards.__dict__)

    def test_direct_provider_secrets_initialize_kimi_flux_and_wan_clients(self):
        environment = {
            "CLAUDE_API_KEY": "claude-key",
            "KIMI_API_KEY": "kimi-key",
            "FLUX_API_KEY": "flux-key",
            "WAN_API_KEY": "wan-key",
        }
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("engine.NvidiaBuildHub") as nvidia,
            patch("engine.KimiApiHub") as kimi,
            patch("engine.FluxApiHub") as flux,
            patch("engine.WanApiHub") as wan,
            patch("engine.ComfyUIVideoHub"),
            patch("engine.FalVideoHub"),
            patch("engine.ClaudeHealer", return_value=object()),
        ):
            safeguards = engine.APISafeguardManager()

        kimi.assert_called_once()
        flux.assert_called_once()
        wan.assert_called_once()
        nvidia.assert_not_called()
        self.assertIs(safeguards.text, kimi.return_value)
        self.assertIs(safeguards.image, flux.return_value)

    def test_kimi_direct_api_sends_configured_model_and_parses_json(self):
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"message": {"content": '{"chosen_index": 2}'}}],
            },
        )
        hub = engine.KimiApiHub("kimi-secret", "kimi-k3.1-pro")
        with patch("engine.requests.post", return_value=response) as post:
            result = hub.chat_json("system", "topic")

        self.assertEqual(result, {"chosen_index": 2})
        self.assertEqual(post.call_args.args[0], "https://api.moonshot.ai/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer kimi-secret")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "kimi-k3.1-pro")

    def test_flux_direct_api_submits_polls_and_saves_image(self):
        image_bytes = BytesIO()
        Image.effect_noise((512, 768), 80).convert("RGB").save(image_bytes, format="PNG")

        class FakeResponse:
            def __init__(self, *, data=None, content=b""):
                self.data = data
                self.content = content

            def raise_for_status(self):
                pass

            def json(self):
                return self.data

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "keyframe.jpg"
            with (
                patch("engine.requests.post", return_value=FakeResponse(data={
                    "id": "request-123",
                    "polling_url": "https://api.bfl.ai/v1/get_result",
                })) as post,
                patch("engine.requests.get", side_effect=[
                    FakeResponse(data={
                        "status": "Ready",
                        "result": {"sample": "https://delivery.bfl.ai/image.png"},
                    }),
                    FakeResponse(content=image_bytes.getvalue()),
                ]) as get,
            ):
                hub = engine.FluxApiHub("flux-secret", poll_interval=0)
                result = hub.generate_image("cinematic 3D scene", str(output_path))

            self.assertEqual(result, str(output_path))
            self.assertEqual(post.call_args.kwargs["headers"]["x-key"], "flux-secret")
            self.assertEqual(post.call_args.kwargs["json"]["width"], 1024)
            self.assertEqual(get.call_args_list[0].kwargs["params"], {"id": "request-123"})
            with Image.open(output_path) as keyframe:
                self.assertEqual(keyframe.format, "JPEG")
                self.assertEqual(keyframe.size, (512, 768))

    def test_flux_rejects_untrusted_polling_url(self):
        with self.assertRaisesRegex(ValueError, "invalid polling URL"):
            engine.FluxApiHub._validate_bfl_url("https://attacker.example/poll")

    def test_flux_reports_redacted_provider_validation_details(self):
        response = engine.requests.Response()
        response.status_code = 422
        response._content = b'{"detail":"invalid dimensions","key":"flux-secret"}'
        hub = engine.FluxApiHub("flux-secret")

        with patch("engine.requests.post", return_value=response):
            with self.assertRaisesRegex(
                engine.requests.HTTPError,
                "invalid dimensions",
            ) as error:
                hub.generate_image("cinematic scene", "scene.jpg")

        self.assertNotIn("flux-secret", str(error.exception))
        self.assertIn("[REDACTED]", str(error.exception))

    def test_safe_call_does_not_retry_permanent_provider_client_errors(self):
        response = engine.requests.Response()
        response.status_code = 422
        failure = engine.requests.HTTPError("invalid input", response=response)
        func = Mock(side_effect=failure)

        with self.assertRaisesRegex(engine.requests.HTTPError, "invalid input"):
            engine.APISafeguardManager.safe_call(
                SimpleNamespace(),
                func,
                "provider call",
                {},
                retries=3,
            )

        func.assert_called_once()

    def test_wan_direct_api_submits_image_and_saves_valid_motion(self):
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
            image_path = Path(directory) / "keyframe.jpg"
            image_path.write_bytes(b"fake-jpeg")
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("engine.requests.post", return_value=FakeResponse(
                    data={"output": {"task_id": "task-123"}}
                )) as post,
                patch("engine.requests.get", side_effect=[
                    FakeResponse(data={"output": {
                        "task_status": "SUCCEEDED",
                        "video_url": "https://dashscope-result.aliyuncs.com/scene.mp4",
                    }}),
                    FakeResponse(content=video_bytes),
                ]) as get,
                patch("engine.VideoFileClip", return_value=FakeVideoClip()),
                patch("engine.time.sleep"),
            ):
                hub = engine.WanApiHub("wan-secret", poll_interval=0)
                result = hub.generate_video(
                    "subject moves naturally", str(image_path), str(output_path)
                )

            self.assertEqual(result, str(output_path))
            self.assertEqual(post.call_args.kwargs["headers"]["X-DashScope-Async"], "enable")
            request_payload = post.call_args.kwargs["json"]
            self.assertEqual(request_payload["model"], "wan2.6-i2v")
            self.assertTrue(request_payload["input"]["img_url"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(request_payload["parameters"]["resolution"], "1080P")
            self.assertEqual(
                get.call_args_list[0].args[0],
                "https://dashscope-intl.aliyuncs.com/api/v1/tasks/task-123",
            )
            self.assertEqual(
                get.call_args_list[1].args[0],
                "https://dashscope-result.aliyuncs.com/scene.mp4",
            )
            self.assertEqual(output_path.read_bytes(), video_bytes)

    def test_nvidia_kimi_chat_uses_configured_model_and_parses_json(self):
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [
                    {"message": {"content": '{"chosen_index": 1, "viral_hindi_angle": "रहस्य"}'}}
                ]
            },
        )
        hub = engine.NvidiaBuildHub("test-key", ["moonshotai/kimi-k2.6"], "https://image.test")

        with patch("engine.requests.post", return_value=response) as post:
            result = hub.chat_json("system", "topic", ["moonshotai/kimi-k2.6"])

        self.assertEqual(result["chosen_index"], 1)
        self.assertEqual(post.call_args.args[0], "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "moonshotai/kimi-k2.6")

    def test_nvidia_chat_error_detail_redacts_api_key(self):
        response = engine.requests.Response()
        response.status_code = 410
        response._content = b"retired test-key"
        hub = engine.NvidiaBuildHub("test-key", ["moonshotai/kimi-k2.6"], "https://image.test")

        with patch("engine.requests.post", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "HTTP 410") as error:
                hub.chat_json("system", "topic", ["moonshotai/kimi-k2.6"])

        self.assertIn("[REDACTED]", str(error.exception))
        self.assertNotIn("test-key", str(error.exception))

    def test_nvidia_chat_tries_next_configured_text_model(self):
        retired_response = engine.requests.Response()
        retired_response.status_code = 410
        retired_response._content = b"model unavailable"
        fallback_response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"message": {"content": '{"ok": true}'}}],
            },
        )
        hub = engine.NvidiaBuildHub(
            "test-key",
            ["moonshotai/kimi-k2.6", "mistralai/mistral-large-3-675b-instruct-2512"],
            "https://image.test",
        )

        with patch(
            "engine.requests.post",
            side_effect=[retired_response, fallback_response],
        ) as post:
            result = hub.chat_json(
                "system",
                "topic",
                ["moonshotai/kimi-k2.6", "mistralai/mistral-large-3-675b-instruct-2512"],
            )

        self.assertEqual(result, {"ok": True})
        self.assertEqual(post.call_count, 2)
        self.assertEqual(
            post.call_args_list[1].kwargs["json"]["model"],
            "mistralai/mistral-large-3-675b-instruct-2512",
        )

    def test_nvidia_enrichment_falls_back_to_claude(self):
        expected = {
            "script": "यह एक छोटा हिंदी विज्ञान लेख है।",
            "scenes": [{"image_prompt": "ice skater", "motion_prompt": "spins"}],
            "youtube_title": "बर्फ पर घूमने का राज #Shorts",
            "youtube_description": "घूमने की रफ्तार कैसे बदलती है? #Shorts",
            "youtube_tags": ["विज्ञान"],
        }
        claude = SimpleNamespace(
            messages=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    content=[SimpleNamespace(type="text", text=json.dumps(expected))]
                )
            )
        )
        safeguards = SimpleNamespace(
            claude_key="claude-key",
            claude_model="claude-sonnet-5-5",
            target_scenes=1,
            text=SimpleNamespace(
                chat_json=Mock(side_effect=RuntimeError("HTTP 410"))
            ),
            prefs={"text": ["moonshotai/kimi-k2.6"]},
        )

        with patch("engine.anthropic.Anthropic", return_value=claude):
            result = engine.IntelligenceCore(safeguards).enrich_cinematics(expected)

        self.assertEqual(result, expected)

    def test_enrichment_preserves_draft_if_claude_fallback_json_is_malformed(self):
        draft = {
            "script": "यह एक मौलिक हिंदी विज्ञान कहानी है।",
            "scenes": [{"image_prompt": "a planet", "motion_prompt": "rotates slowly"}],
            "youtube_title": "समय का रहस्य #Shorts",
            "youtube_description": "समय कैसे बदलता है? #Shorts",
            "youtube_tags": ["विज्ञान"],
        }
        claude = SimpleNamespace(
            messages=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    content=[SimpleNamespace(type="text", text='{"broken": true,}')]
                )
            )
        )
        safeguards = SimpleNamespace(
            claude_key="claude-key",
            claude_model="claude-sonnet-5-5",
            target_scenes=1,
            text=SimpleNamespace(chat_json=Mock(side_effect=RuntimeError("Kimi HTTP 401"))),
            prefs={"text": []},
        )

        with patch("engine.anthropic.Anthropic", return_value=claude):
            result = engine.IntelligenceCore(safeguards).enrich_cinematics(draft)

        self.assertEqual(result, draft)

    def test_json_repair_fails_explicitly_instead_of_using_unrelated_story(self):
        claude = SimpleNamespace(
            messages=SimpleNamespace(create=Mock(side_effect=RuntimeError("Claude unavailable")))
        )
        text_provider = SimpleNamespace(
            chat_json=Mock(side_effect=RuntimeError("Kimi authentication failed"))
        )
        with patch("engine.anthropic.Anthropic", return_value=claude):
            healer = engine.ClaudeHealer(
                "claude-key",
                "claude-sonnet-5-5",
                text_provider,
                [],
            )

        with self.assertRaisesRegex(RuntimeError, "could not repair the generated JSON"):
            healer.fix_error("Tier-1 Hindi Script", "requested topic", "invalid JSON")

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
            prefs={"text": ["moonshotai/kimi-k2.6"]},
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
            self.assertEqual(
                post.call_args.args[0],
                "https://queue.fal.run/alibaba/wan-3.0/image-to-video",
            )
            input_data = post.call_args.kwargs["json"]
            self.assertTrue(input_data["start_image_url"].endswith("a2V5ZnJhbWU="))
            self.assertEqual(input_data["duration"], 5)
            self.assertEqual(input_data["resolution"], "1080p")
            self.assertEqual(input_data["aspect_ratio"], "9:16")
            self.assertFalse(input_data["audio"])
            self.assertTrue(input_data["enable_thinking"])
            self.assertFalse((Path(directory) / "scene.part.mp4").exists())

    def test_full_video_scene_refuses_still_fallback(self):
        nvidia = SimpleNamespace(
            generate_image=lambda prompt, path: path,
        )
        safeguards = SimpleNamespace(
            fal=engine.FalVideoHub(""),
            nvidia=nvidia,
            image=nvidia,
            prefs={"image": []},
        )

        with self.assertRaisesRegex(RuntimeError, "no validated moving video"):
            engine.MediaEngine.generate_animated_scene(
                {"image_prompt": "an explorer", "motion_prompt": "the explorer runs"},
                1,
                safeguards,
                use_ai_video=True,
                require_ai_video=True,
            )

    def test_scene_uses_comfyui_when_fal_is_not_configured(self):
        nvidia = SimpleNamespace(
            generate_image=lambda prompt, path: path,
        )
        comfy = SimpleNamespace(
            enabled=True,
            generate_video=lambda prompt, image_path, out_path: out_path,
        )
        safeguards = SimpleNamespace(
            comfy=comfy,
            fal=engine.FalVideoHub(""),
            nvidia=nvidia,
            image=nvidia,
            prefs={"image": []},
        )

        result = engine.MediaEngine.generate_animated_scene(
            {"image_prompt": "an explorer", "motion_prompt": "the explorer runs"},
            1,
            safeguards,
            use_ai_video=True,
            require_ai_video=True,
        )

        self.assertEqual(result, ("video", "scene_1.mp4"))

    def test_scene_prefers_configured_fal_wan_over_comfyui(self):
        nvidia = SimpleNamespace(
            generate_image=lambda prompt, path: path,
        )
        fal = SimpleNamespace(
            api_key="test-fal-key",
            generate_video=lambda prompt, image_path, out_path, duration: out_path,
        )
        comfy = SimpleNamespace(
            enabled=True,
            generate_video=lambda *args: self.fail("Wan should be tried before ComfyUI."),
        )
        safeguards = SimpleNamespace(
            comfy=comfy,
            fal=fal,
            nvidia=nvidia,
            image=nvidia,
            prefs={"image": []},
        )

        result = engine.MediaEngine.generate_animated_scene(
            {"image_prompt": "an explorer", "motion_prompt": "the explorer runs"},
            1,
            safeguards,
            use_ai_video=True,
            require_ai_video=True,
        )

        self.assertEqual(result, ("video", "scene_1.mp4"))

    def test_scene_prefers_direct_wan_provider(self):
        image = SimpleNamespace(generate_image=lambda prompt, path: path)
        wan = SimpleNamespace(
            api_key="test-wan-key",
            generate_video=lambda prompt, image_path, out_path, duration: out_path,
        )
        safeguards = SimpleNamespace(
            image=image,
            wan=wan,
            fal=SimpleNamespace(
                api_key="test-fal-key",
                generate_video=lambda *args, **kwargs: self.fail("Wan should be tried first."),
            ),
        )

        result = engine.MediaEngine.generate_animated_scene(
            {"image_prompt": "an explorer", "motion_prompt": "the explorer runs"},
            1,
            safeguards,
            use_ai_video=True,
            require_ai_video=True,
        )

        self.assertEqual(result, ("video", "scene_1.mp4"))

    def test_formula_scene_uses_manim_instead_of_image_provider(self):
        safeguards = SimpleNamespace(
            nvidia=SimpleNamespace(
                generate_image=lambda *args: self.fail("Formula scenes should use Manim.")
            )
        )
        with patch(
            "manim_renderer.render_formula_scene",
            return_value="scene_2.mp4",
        ) as render:
            result = engine.MediaEngine.generate_animated_scene(
                {"math_formula": "E = mc^2"},
                2,
                safeguards,
            )

        self.assertEqual(result, ("video", "scene_2.mp4"))
        render.assert_called_once_with("E = mc^2", "scene_2.mp4")

    def test_nvidia_flux_image_generation_decodes_and_normalizes_image(self):
        image_bytes = BytesIO()
        Image.effect_noise((512, 768), 80).convert("RGB").save(image_bytes, format="PNG")
        encoded_image = engine.base64.b64encode(image_bytes.getvalue()).decode("ascii")
        response = SimpleNamespace(
            json=lambda: {"artifacts": [{"base64": encoded_image, "finishReason": "SUCCESS"}]},
            raise_for_status=lambda: None,
        )
        nvidia = engine.NvidiaBuildHub("test-key", ["moonshotai/kimi-k2.6"], "https://image.test")

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.jpg"
            with patch("engine.requests.post", return_value=response) as post:
                result = nvidia.generate_image("3D animated forest", str(output_path))

            self.assertEqual(result, str(output_path))
            self.assertEqual(post.call_args.kwargs["json"]["width"], 768)
            self.assertEqual(post.call_args.kwargs["json"]["height"], 1344)
            with Image.open(output_path) as generated_image:
                self.assertEqual(generated_image.format, "JPEG")
                self.assertEqual(generated_image.size, (512, 768))

    def test_nvidia_flux3_not_found_falls_back_to_flux2(self):
        image_bytes = BytesIO()
        Image.effect_noise((512, 768), 80).convert("RGB").save(image_bytes, format="PNG")
        encoded_image = engine.base64.b64encode(image_bytes.getvalue()).decode("ascii")
        not_found = engine.requests.Response()
        not_found.status_code = 404
        not_found._content = b"endpoint not found"
        image_response = SimpleNamespace(
            json=lambda: {"artifacts": [{"base64": encoded_image, "finishReason": "SUCCESS"}]},
            raise_for_status=lambda: None,
        )
        nvidia = engine.NvidiaBuildHub(
            "test-key",
            ["mistralai/mistral-large-3-675b-instruct-2512"],
            "https://image.test/flux3",
            image_fallback_endpoint="https://image.test/flux2",
        )

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.jpg"
            with patch(
                "engine.requests.post",
                side_effect=[not_found, image_response],
            ) as post:
                result = nvidia.generate_image("3D animated forest", str(output_path))

            self.assertEqual(result, str(output_path))
            self.assertEqual(post.call_args_list[0].args[0], "https://image.test/flux3")
            self.assertEqual(post.call_args_list[1].args[0], "https://image.test/flux2")
            self.assertEqual(post.call_args_list[0].kwargs["json"]["steps"], 50)
            self.assertEqual(post.call_args_list[1].kwargs["json"]["steps"], 4)
            self.assertEqual(post.call_args_list[1].kwargs["json"]["mode"], "Image Generation")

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
