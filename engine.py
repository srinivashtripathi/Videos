import os
import re
import json
import time
import math
import base64
import asyncio
import argparse
import urllib.parse
import xml.etree.ElementTree as ET
from io import BytesIO
from datetime import datetime, timezone

import numpy as np
import requests
import anthropic
import edge_tts
from dotenv import load_dotenv
from PIL import Image
from moviepy.editor import (
    AudioFileClip,
    CompositeAudioClip,
    ImageClip,
    VideoFileClip,
    CompositeVideoClip,
    concatenate_videoclips,
)
import moviepy.video.fx.all as vfx
import moviepy.audio.fx.all as afx

CLAUDE_JSON_MAX_TOKENS = 8192
CLAUDE_SELECTOR_MAX_TOKENS = 1024


load_dotenv()

NVIDIA_CHAT_BASE = "https://integrate.api.nvidia.com/v1"
NVIDIA_IMAGE_ENDPOINT = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.3-image-klein"
NVIDIA_IMAGE_FALLBACK_ENDPOINT = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.2-klein-4b"
KIMI_API_BASE = "https://api.moonshot.ai/v1"
FLUX_API_BASE = "https://api.bfl.ai/v1"
FLUX_MODEL = "flux-2-pro-preview"
WAN_API_BASE = "https://dashscope-intl.aliyuncs.com"
WAN_MODEL = "wan2.6-i2v"
CANVAS_SIZE = (1080, 1920)
USED_TOPICS_FILE = "used_topics.json"
META_OUTPUT_FILE = "video_meta.json"
FAL_VIDEO_ENDPOINT = "alibaba/wan-3.0/image-to-video"
COMFY_PROMPT_TOKEN = "{{PROMPT}}"
COMFY_IMAGE_TOKEN = "{{IMAGE}}"


def validate_video_clip(clip):
    if (
        clip.duration is None
        or clip.duration < 1
        or clip.w < 256
        or clip.h < 256
        or clip.h <= clip.w
    ):
        raise ValueError(
            f"Invalid generated video ({clip.w}x{clip.h}, {clip.duration}s); "
            "expected a valid portrait clip."
        )

    frames = []
    for sample_time in np.linspace(clip.duration * 0.1, clip.duration * 0.9, num=5):
        frame = np.asarray(clip.get_frame(float(sample_time)))
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("Generated video contains an unreadable frame.")
        thumbnail = Image.fromarray(frame[:, :, :3].astype(np.uint8)).convert("L").resize((64, 64))
        frames.append(np.asarray(thumbnail, dtype=np.float32))

    motion_scores = [
        float(np.mean(np.abs(current - previous)))
        for previous, current in zip(frames, frames[1:])
    ]
    if not motion_scores or max(motion_scores) < 1.0:
        raise ValueError("Generated video has no discernible motion.")


def clean_json_response(raw_text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def anthropic_response_text(response) -> str:
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content", [])
    content = content or []
    text_blocks = []
    for block in content:
        if isinstance(block, dict):
            block_type = block.get("type")
            text = block.get("text")
        else:
            block_type = getattr(block, "type", None)
            text = getattr(block, "text", None)
        if block_type == "text" and isinstance(text, str) and text.strip():
            text_blocks.append(text.strip())
    if not text_blocks:
        block_types = [
            block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
            for block in content
        ]
        stop_reason = (
            response.get("stop_reason")
            if isinstance(response, dict)
            else getattr(response, "stop_reason", None)
        )
        raise ValueError(
            "Claude response did not contain a text block "
            f"(stop_reason={stop_reason!r}, block_types={block_types!r})."
        )
    return "\n".join(text_blocks)


def calibrated_tts_rate(rate: str, duration: float, target_duration: float) -> str:
    match = re.fullmatch(r"\s*([+-]?\d+)%\s*", rate)
    if not match:
        raise ValueError(f"Unsupported Hindi voice rate: {rate!r}")
    if duration <= 0 or target_duration <= 0:
        raise ValueError("Voiceover and target durations must be positive.")
    current_rate = int(match.group(1))
    adjusted_rate = round((100 + current_rate) * duration / target_duration - 100)
    adjusted_rate = max(-20, min(35, adjusted_rate))
    return f"{adjusted_rate:+d}%"


def is_youtube_short_duration(duration: float) -> bool:
    return 0 < duration <= 180


def parse_env_list(var_name: str, default: str) -> list[str]:
    raw = os.getenv(var_name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


class NvidiaBuildHub:
    """NVIDIA Build clients for text refinement and FLUX image generation."""

    def __init__(
        self,
        api_key: str,
        text_models: list[str],
        image_endpoint: str,
        chat_base_url: str = NVIDIA_CHAT_BASE,
        image_fallback_endpoint: str = NVIDIA_IMAGE_FALLBACK_ENDPOINT,
    ):
        self.api_key = api_key.strip()
        self.text_models = text_models
        self.image_endpoint = image_endpoint
        self.chat_base_url = chat_base_url
        self.image_fallback_endpoint = image_fallback_endpoint
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def chat_json(self, system_prompt: str, user_payload: str, preferred: list[str]) -> dict:
        last_error = None
        for model in dict.fromkeys(preferred or self.text_models):
            try:
                print(f"[NVIDIA Build Text] Trying {model}...")
                response = requests.post(
                    f"{self.chat_base_url}/chat/completions",
                    headers=self.headers,
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_payload},
                        ],
                        "max_tokens": 4096,
                        "temperature": 0.1,
                        "stream": False,
                    },
                    timeout=120,
                )
                try:
                    response.raise_for_status()
                except requests.HTTPError as error:
                    detail = getattr(response, "text", "")[:500]
                    if self.api_key:
                        detail = detail.replace(self.api_key, "[REDACTED]")
                    raise RuntimeError(
                        f"NVIDIA chat returned HTTP {response.status_code}: {detail}"
                    ) from error
                content = response.json()["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "\n".join(
                        item["text"]
                        for item in content
                        if isinstance(item, dict) and isinstance(item.get("text"), str)
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("NVIDIA chat response did not contain text.")
                return clean_json_response(content)
            except Exception as error:
                print(f"[NVIDIA Build Text] {model} failed: {error}")
                last_error = error
        raise RuntimeError(f"All configured NVIDIA chat models failed: {last_error}")

    def generate_image(self, prompt: str, out_path: str) -> str:
        endpoints = list(dict.fromkeys((self.image_endpoint, self.image_fallback_endpoint)))
        for endpoint_index, endpoint in enumerate(endpoints):
            fallback = endpoint_index > 0
            print(
                "[NVIDIA Build Image] Generating vertical keyframe with "
                f"{'FLUX.2 Klein fallback' if fallback else 'FLUX.3'}..."
            )
            response = requests.post(
                endpoint,
                headers=self.headers,
                json={
                    "mode": "Image Generation",
                    "prompt": prompt,
                    "width": 768,
                    "height": 1344,
                    "steps": 4 if fallback else 50,
                    "seed": 0,
                },
                timeout=180,
            )
            try:
                response.raise_for_status()
            except requests.HTTPError as error:
                detail = getattr(response, "text", "")[:500]
                if self.api_key:
                    detail = detail.replace(self.api_key, "[REDACTED]")
                if response.status_code in {404, 410} and endpoint_index < len(endpoints) - 1:
                    print(
                        f"[NVIDIA Build Image] FLUX.3 endpoint returned HTTP {response.status_code}; "
                        "trying FLUX.2 Klein."
                    )
                    continue
                raise RuntimeError(
                    f"NVIDIA image endpoint returned HTTP {response.status_code}: {detail}"
                ) from error
            break
        payload = response.json()
        artifacts = payload.get("artifacts", [])
        artifact = artifacts[0] if artifacts and isinstance(artifacts[0], dict) else None
        if artifact and artifact.get("finishReason") != "SUCCESS":
            raise RuntimeError(
                f"NVIDIA FLUX.3 image generation ended with {artifact.get('finishReason')!r}."
            )
        encoded_image = artifact.get("base64") if artifact else None
        if not encoded_image:
            raise ValueError("NVIDIA FLUX.3 response did not contain an image artifact.")
        if encoded_image.startswith("data:"):
            encoded_image = encoded_image.split(",", 1)[-1]
        image_bytes = base64.b64decode(encoded_image, validate=True)
        if len(image_bytes) < 5000:
            raise ValueError("NVIDIA FLUX.3 image response was empty or too small.")

        with Image.open(BytesIO(image_bytes)) as source_image:
            image = source_image.convert("RGB")
        temp_path = f"{out_path}.part"
        try:
            if image.width < 256 or image.height < 256:
                raise ValueError(f"Image resolution too small: {image.width}x{image.height}.")
            image.save(temp_path, format="JPEG", quality=94, optimize=True)
            os.replace(temp_path, out_path)
        finally:
            image.close()
            if os.path.exists(temp_path):
                os.remove(temp_path)
        return out_path


class KimiApiHub:
    """Moonshot's official OpenAI-compatible chat completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "kimi-k3.1-pro",
        base_url: str = KIMI_API_BASE,
    ):
        self.api_key = api_key.strip()
        self.model = model
        self.base_url = base_url.rstrip("/")
        parsed_base = urllib.parse.urlparse(self.base_url)
        if (
            parsed_base.scheme != "https"
            or parsed_base.hostname not in {"api.moonshot.ai", "api.moonshot.cn"}
            or parsed_base.username
            or parsed_base.password
        ):
            raise ValueError("KIMI_API_BASE_URL must use an official HTTPS Moonshot API host.")

    def chat_json(self, system_prompt: str, user_payload: str, preferred=None) -> dict:
        if not self.api_key:
            raise RuntimeError("KIMI_API_KEY is not configured.")
        model = self.model
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                "stream": False,
            },
            timeout=180,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            detail = getattr(response, "text", "")[:500]
            detail = detail.replace(self.api_key, "[REDACTED]")
            raise RuntimeError(
                f"Kimi API returned HTTP {response.status_code}: {detail}"
            ) from error
        content = response.json()["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "\n".join(
                item["text"]
                for item in content
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Kimi response did not contain text.")
        return clean_json_response(content)


class FluxApiHub:
    """Generate high-quality FLUX images through Black Forest Labs' API."""

    allowed_api_hosts = {"api.bfl.ai", "api.eu.bfl.ai", "api.us.bfl.ai"}

    def __init__(
        self,
        api_key: str,
        base_url: str = FLUX_API_BASE,
        model: str = FLUX_MODEL,
        timeout_seconds: int = 300,
        poll_interval: float = 1.0,
    ):
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model.strip("/")
        self.timeout_seconds = timeout_seconds
        self.poll_interval = poll_interval
        parsed_base = urllib.parse.urlparse(self.base_url)
        if (
            parsed_base.scheme != "https"
            or parsed_base.hostname not in self.allowed_api_hosts
            or parsed_base.username
            or parsed_base.password
        ):
            raise ValueError("FLUX_API_BASE_URL must use an official HTTPS BFL API host.")

    @classmethod
    def _validate_bfl_url(cls, url: str) -> str:
        parsed = urllib.parse.urlparse(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.hostname not in cls.allowed_api_hosts
        ):
            raise ValueError("FLUX returned an invalid polling URL.")
        return url

    @staticmethod
    def _save_image(image_bytes: bytes, out_path: str) -> str:
        if len(image_bytes) < 5000:
            raise ValueError("FLUX image payload was empty or too small.")
        with Image.open(BytesIO(image_bytes)) as source_image:
            image = source_image.convert("RGB")
        temp_path = f"{out_path}.part"
        try:
            if image.width < 256 or image.height < 256:
                raise ValueError(f"Image resolution too small: {image.width}x{image.height}.")
            image.save(temp_path, format="JPEG", quality=94, optimize=True)
            os.replace(temp_path, out_path)
        finally:
            image.close()
            if os.path.exists(temp_path):
                os.remove(temp_path)
        return out_path

    def generate_image(self, prompt: str, out_path: str) -> str:
        if not self.api_key:
            raise RuntimeError("FLUX_API_KEY is not configured.")
        print(f"[FLUX] Generating vertical keyframe with {self.model}...")
        headers = {
            "x-key": self.api_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        response = requests.post(
            f"{self.base_url}/{self.model}",
            headers=headers,
            json={"prompt": prompt, "width": 1024, "height": 1792},
            timeout=(15, 90),
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            detail = getattr(response, "text", "")[:500]
            detail = detail.replace(self.api_key, "[REDACTED]")
            raise requests.HTTPError(
                f"FLUX image request returned HTTP {response.status_code}: {detail}",
                response=response,
            ) from error
        submission = response.json()
        polling_url = self._validate_bfl_url(submission.get("polling_url", ""))
        request_id = submission.get("id")
        if not request_id:
            raise ValueError("FLUX did not return a generation request ID.")

        deadline = time.monotonic() + self.timeout_seconds
        while True:
            time.sleep(self.poll_interval)
            poll_response = requests.get(
                polling_url,
                headers={"x-key": self.api_key, "Accept": "application/json"},
                params={"id": request_id},
                timeout=(15, 60),
            )
            poll_response.raise_for_status()
            result = poll_response.json()
            status = result.get("status")
            if status == "Ready":
                image_url = (result.get("result") or {}).get("sample")
                parsed_image_url = urllib.parse.urlparse(image_url or "")
                if (
                    parsed_image_url.scheme != "https"
                    or not parsed_image_url.hostname
                    or not parsed_image_url.hostname.endswith(".bfl.ai")
                ):
                    raise ValueError("FLUX completed without a valid HTTPS delivery URL.")
                image_response = requests.get(image_url, timeout=(15, 120))
                image_response.raise_for_status()
                print("[FLUX] Generated image ready.")
                return self._save_image(image_response.content, out_path)
            if status in {"Error", "Failed"}:
                raise RuntimeError(f"FLUX generation failed: {result.get('details', status)}")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"FLUX generation timed out after {self.timeout_seconds} seconds."
                )


class ComfyUIVideoHub:
    """Submit an LTX image-to-video API workflow to a remote ComfyUI server."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        workflow_path: str = "comfyui_ltx_api_workflow.json",
        timeout_seconds: int = 900,
        poll_interval: int = 5,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.workflow_path = workflow_path
        self.timeout_seconds = timeout_seconds
        self.poll_interval = poll_interval
        parsed_url = urllib.parse.urlparse(self.base_url)
        if self.base_url and (
            parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc
        ):
            raise ValueError("COMFYUI_BASE_URL must be an HTTP(S) URL.")
        if self.base_url and parsed_url.scheme != "https" and parsed_url.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise ValueError("Remote ComfyUI endpoints must use HTTPS.")

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    @property
    def headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    @staticmethod
    def _replace_tokens(value, replacements: dict[str, str]):
        if isinstance(value, dict):
            return {
                key: ComfyUIVideoHub._replace_tokens(item, replacements)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [ComfyUIVideoHub._replace_tokens(item, replacements) for item in value]
        if isinstance(value, str):
            for token, replacement in replacements.items():
                value = value.replace(token, replacement)
        return value

    def _load_workflow(self) -> dict:
        with open(self.workflow_path, "r", encoding="utf-8") as workflow_file:
            workflow = json.load(workflow_file)
        if isinstance(workflow, dict) and isinstance(workflow.get("prompt"), dict):
            workflow = workflow["prompt"]
        if not isinstance(workflow, dict) or not workflow:
            raise ValueError("ComfyUI API workflow must be a non-empty node map.")
        if not any(
            isinstance(node, dict)
            and COMFY_PROMPT_TOKEN in json.dumps(node, ensure_ascii=False)
            for node in workflow.values()
        ):
            raise ValueError(
                f"ComfyUI workflow must include {COMFY_PROMPT_TOKEN} in the positive prompt node."
            )
        if not any(
            isinstance(node, dict)
            and COMFY_IMAGE_TOKEN in json.dumps(node, ensure_ascii=False)
            for node in workflow.values()
        ):
            raise ValueError(
                f"ComfyUI workflow must include {COMFY_IMAGE_TOKEN} in its image input node."
            )
        return workflow

    def _submit_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            response = requests.post(
                f"{self.base_url}/upload/image",
                headers=self.headers,
                files={"image": (os.path.basename(image_path), image_file, "image/jpeg")},
                data={"overwrite": "true"},
                timeout=(15, 90),
            )
        response.raise_for_status()
        image_info = response.json()
        image_name = image_info.get("name")
        if not isinstance(image_name, str) or not image_name:
            raise ValueError("ComfyUI image upload response did not contain a filename.")
        subfolder = image_info.get("subfolder", "")
        return f"{subfolder.strip('/')}/{image_name}" if subfolder else image_name

    @staticmethod
    def _video_output(history_item: dict) -> dict:
        outputs = history_item.get("outputs", {})
        if isinstance(outputs, dict):
            for node_output in outputs.values():
                if not isinstance(node_output, dict):
                    continue
                for output_key in ("videos", "gifs"):
                    files = node_output.get(output_key, [])
                    if not isinstance(files, list):
                        continue
                    for file_info in files:
                        if (
                            isinstance(file_info, dict)
                            and isinstance(file_info.get("filename"), str)
                            and file_info["filename"].lower().endswith(
                                (".mp4", ".webm", ".mov", ".mkv", ".gif")
                            )
                        ):
                            return file_info
        raise ValueError("ComfyUI workflow completed without a saved video output.")

    def generate_video(
        self,
        prompt: str,
        image_path: str,
        out_path: str,
    ) -> str | None:
        if not self.enabled:
            return None

        print("[ComfyUI/LTX] Uploading keyframe and queuing image-to-video workflow...")
        workflow = self._replace_tokens(
            self._load_workflow(),
            {
                COMFY_PROMPT_TOKEN: prompt,
                COMFY_IMAGE_TOKEN: self._submit_image(image_path),
            },
        )
        submission = requests.post(
            f"{self.base_url}/prompt",
            headers={**self.headers, "Content-Type": "application/json"},
            json={"prompt": workflow},
            timeout=(15, 90),
        )
        submission.raise_for_status()
        prompt_id = submission.json().get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ValueError("ComfyUI queue response did not contain a prompt_id.")

        deadline = time.monotonic() + self.timeout_seconds
        history_item = None
        while time.monotonic() < deadline:
            history_response = requests.get(
                f"{self.base_url}/history/{urllib.parse.quote(prompt_id, safe='')}",
                headers=self.headers,
                timeout=(15, 60),
            )
            history_response.raise_for_status()
            history = history_response.json()
            history_item = history.get(prompt_id) if isinstance(history, dict) else None
            if isinstance(history_item, dict):
                status = history_item.get("status", {})
                status_text = status.get("status_str", "") if isinstance(status, dict) else ""
                if status_text.lower() in {"error", "failed"}:
                    raise RuntimeError(f"ComfyUI LTX workflow failed: {status}")
                if history_item.get("outputs"):
                    break
                if isinstance(status, dict) and status.get("completed"):
                    raise ValueError("ComfyUI workflow completed without outputs.")
            time.sleep(self.poll_interval)
        else:
            raise TimeoutError(
                f"ComfyUI prompt {prompt_id} did not finish within {self.timeout_seconds} seconds."
            )

        video_info = self._video_output(history_item)
        download_response = requests.get(
            f"{self.base_url}/view",
            headers=self.headers,
            params={
                "filename": video_info["filename"],
                "subfolder": video_info.get("subfolder", ""),
                "type": video_info.get("type", "output"),
            },
            timeout=(15, 180),
        )
        download_response.raise_for_status()
        if len(download_response.content) < 25000:
            raise ValueError("ComfyUI video payload was empty or too small.")

        root, extension = os.path.splitext(out_path)
        temp_path = f"{root}.part{extension or '.mp4'}"
        clip = None
        try:
            with open(temp_path, "wb") as video_file:
                video_file.write(download_response.content)
            clip = VideoFileClip(temp_path)
            validate_video_clip(clip)
            clip.close()
            clip = None
            os.replace(temp_path, out_path)
            print(f"[ComfyUI/LTX] Valid moving clip saved: {out_path}")
            return out_path
        finally:
            if clip is not None:
                clip.close()
            if os.path.exists(temp_path):
                os.remove(temp_path)


class FalVideoHub:
    """Hosted Wan 3.0 image-to-video generation for runners without a local GPU."""

    endpoint = FAL_VIDEO_ENDPOINT
    queue_hosts = {"queue.fal.run"}

    def __init__(self, api_key: str, timeout_seconds: int = 600, poll_interval: int = 5):
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds
        self.poll_interval = poll_interval

    @classmethod
    def _validate_queue_url(cls, url: str) -> str:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in cls.queue_hosts:
            raise ValueError("Fal returned an invalid queue URL.")
        return url

    def generate_video(
        self,
        prompt: str,
        image_path: str,
        out_path: str,
        duration: int = 5,
    ) -> str | None:
        if not self.api_key:
            return None

        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode("ascii")
        input_data = {
            "start_image_url": f"data:image/jpeg;base64,{image_data}",
            "prompt": prompt,
            "duration": max(2, min(30, int(duration))),
            "resolution": "1080p",
            "aspect_ratio": "9:16",
            "audio": False,
            "enable_prompt_expansion": True,
            "enable_thinking": True,
            "enable_safety_checker": True,
        }
        headers = {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json",
        }
        endpoint_url = f"https://queue.fal.run/{self.endpoint}"
        print("[Fal Video] Submitting keyframe animation to Wan 3.0...")
        submission = requests.post(endpoint_url, headers=headers, json=input_data, timeout=(15, 90))
        submission.raise_for_status()
        queue_data = submission.json()
        status_url = self._validate_queue_url(queue_data.get("status_url", ""))
        response_url = self._validate_queue_url(queue_data.get("response_url", ""))

        deadline = time.monotonic() + self.timeout_seconds
        while True:
            status_response = requests.get(status_url, headers=headers, timeout=(15, 60))
            status_response.raise_for_status()
            status_data = status_response.json()
            status = status_data.get("status")
            if status == "COMPLETED":
                if status_data.get("error"):
                    raise RuntimeError(f"Fal video generation failed: {status_data['error']}")
                break
            if status in {"FAILED", "CANCELLED", "CANCELED"}:
                raise RuntimeError(
                    f"Fal video generation failed: {status_data.get('error', status)}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Fal video request timed out after {self.timeout_seconds} seconds."
                )
            time.sleep(self.poll_interval)

        result_response = requests.get(response_url, headers=headers, timeout=(15, 60))
        result_response.raise_for_status()
        result_data = result_response.json()
        video_data = result_data.get("video")
        video_url = video_data.get("url") if isinstance(video_data, dict) else None
        parsed_video_url = urllib.parse.urlparse(video_url or "")
        if parsed_video_url.scheme != "https" or not parsed_video_url.hostname:
            raise ValueError("Fal completed without a valid HTTPS video URL.")

        video_response = requests.get(video_url, timeout=(15, 120))
        video_response.raise_for_status()
        if len(video_response.content) < 25000:
            raise ValueError("Fal video payload was empty or too small.")

        root, extension = os.path.splitext(out_path)
        temp_path = f"{root}.part{extension or '.mp4'}"
        clip = None
        try:
            with open(temp_path, "wb") as video_file:
                video_file.write(video_response.content)
            clip = VideoFileClip(temp_path)
            validate_video_clip(clip)
            clip.close()
            clip = None
            os.replace(temp_path, out_path)
            print(f"[Fal Video] Valid moving clip saved: {out_path}")
            return out_path
        finally:
            if clip is not None:
                clip.close()
            if os.path.exists(temp_path):
                os.remove(temp_path)


class WanApiHub:
    """Direct Alibaba Model Studio Wan image-to-video API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = WAN_API_BASE,
        model: str = WAN_MODEL,
        timeout_seconds: int = 1200,
        poll_interval: int = 15,
    ):
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.poll_interval = poll_interval
        parsed_base = urllib.parse.urlparse(self.base_url)
        if (
            parsed_base.scheme != "https"
            or not parsed_base.hostname
            or not parsed_base.hostname.endswith(".aliyuncs.com")
            or parsed_base.username
            or parsed_base.password
        ):
            raise ValueError("WAN_API_BASE_URL must use an official HTTPS Alibaba Cloud host.")

    @staticmethod
    def _save_valid_video(video_bytes: bytes, out_path: str) -> str:
        if len(video_bytes) < 25000:
            raise ValueError("Wan video payload was empty or too small.")
        root, extension = os.path.splitext(out_path)
        temp_path = f"{root}.part{extension or '.mp4'}"
        clip = None
        try:
            with open(temp_path, "wb") as video_file:
                video_file.write(video_bytes)
            clip = VideoFileClip(temp_path)
            validate_video_clip(clip)
            clip.close()
            clip = None
            os.replace(temp_path, out_path)
            print(f"[Wan] Valid moving clip saved: {out_path}")
            return out_path
        finally:
            if clip is not None:
                clip.close()
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def generate_video(
        self,
        prompt: str,
        image_path: str,
        out_path: str,
        duration: int = 5,
    ) -> str | None:
        if not self.api_key:
            return None

        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode("ascii")
        input_data = {
            "prompt": prompt[:1500],
            "negative_prompt": (
                "low resolution, low quality, blurry, flicker, frozen subject, slideshow, "
                "morphing, warped anatomy, extra limbs, text, captions, logos"
            ),
            "img_url": f"data:image/jpeg;base64,{image_data}",
        }
        request_data = {
            "model": self.model,
            "input": input_data,
            "parameters": {
                "resolution": "1080P",
                "duration": max(2, min(15, int(duration))),
                "prompt_extend": True,
                "shot_type": "single",
                "watermark": False,
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }
        task_endpoint = (
            f"{self.base_url}/api/v1/services/aigc/video-generation/video-synthesis"
        )
        print(f"[Wan] Submitting image-to-video request ({self.model}, 1080P)...")
        submission_response = requests.post(
            task_endpoint,
            headers=headers,
            json=request_data,
            timeout=(15, 90),
        )
        submission_response.raise_for_status()
        submission = submission_response.json()
        task_id = (submission.get("output") or {}).get("task_id")
        if not task_id:
            raise ValueError("Wan API did not return a video task ID.")

        deadline = time.monotonic() + self.timeout_seconds
        status_url = f"{self.base_url}/api/v1/tasks/{urllib.parse.quote(task_id, safe='')}"
        while True:
            status_response = requests.get(status_url, headers=headers, timeout=(15, 60))
            status_response.raise_for_status()
            task = status_response.json()
            output = task.get("output") or {}
            status = output.get("task_status")
            if status == "SUCCEEDED":
                video_url = output.get("video_url")
                parsed_video_url = urllib.parse.urlparse(video_url or "")
                if (
                    parsed_video_url.scheme != "https"
                    or not parsed_video_url.hostname
                    or not parsed_video_url.hostname.endswith(".aliyuncs.com")
                ):
                    raise ValueError("Wan completed without a valid HTTPS video URL.")
                video_response = requests.get(video_url, timeout=(15, 180))
                video_response.raise_for_status()
                return self._save_valid_video(video_response.content, out_path)
            if status in {"FAILED", "CANCELED", "UNKNOWN"}:
                raise RuntimeError(
                    f"Wan video generation failed: {output.get('message') or output.get('code') or status}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Wan video generation timed out after {self.timeout_seconds} seconds."
                )
            time.sleep(self.poll_interval)


class ClaudeHealer:
    """Self-healing debugger & 1-minute script duration calibrator."""

    def __init__(self, api_key: str, model: str, nvidia_hub: NvidiaBuildHub, text_models: list[str]):
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else None
        self.model = model
        self.nvidia_hub = nvidia_hub
        self.text_models = text_models

    def calibrate_hindi_duration(
        self, data: dict, current_dur: float, min_dur: float, max_dur: float, target_scenes: int
    ) -> dict:
        action = "EXPAND" if current_dur < min_dur else "TIGHTEN"
        print(
            f"[Healer] Audio is {current_dur:.1f}s (target {min_dur:.0f}-{max_dur:.0f}s). "
            f"Asking Claude to {action}..."
        )
        prompt = (
            f"This Hindi viral Short script lasted {current_dur:.1f} seconds, but it MUST land strictly "
            f"between {min_dur:.0f} and {max_dur:.0f} seconds (1 full minute = roughly 165 to 185 Hindi words "
            f"in Devanagari, plain spoken text with ZERO emojis or stage brackets).\n"
            f"{action} the script while preserving its immediate hook, one central question, 5-7-second reveal rhythm, "
            f"causal escalation, factual boundaries, a clear payoff, and a final line that loops into the opening. "
            f"Ensure 'scenes' contains {target_scenes} English scene objects (each with "
            f"'image_prompt' and 'motion_prompt') and preserve 'youtube_title', 'youtube_description', "
            f"and 'youtube_tags'.\n"
            f"Current JSON:\n{json.dumps(data, ensure_ascii=False)}\nReturn ONLY raw JSON."
        )
        if self.client:
            try:
                res = self.client.messages.create(
                    model=self.model,
                    max_tokens=CLAUDE_JSON_MAX_TOKENS,
                    messages=[{"role": "user", "content": prompt}],
                )
                return clean_json_response(anthropic_response_text(res))
            except Exception as e:
                print(f"[Healer] Claude calibrate failed ({e}); trying NVIDIA Build text model...")
        return self.nvidia_hub.chat_json("You are an expert viral Hindi Shorts editor.", prompt, self.text_models)

    def fix_error(self, step: str, data, trace: str, expect_json: bool = True, target_scenes: int = 11):
        print(f"[Healer] Patching failure at '{step}'...")
        format_rule = (
            f"Return ONLY valid raw JSON with keys: 'script' (165-185 words natural Hindi in Devanagari, "
            f"no emojis or markdown), 'scenes' (array of {target_scenes} objects, each with 'image_prompt' and "
            f"'motion_prompt' in English), "
            f"'youtube_title' (catchy Hindi/Hinglish title under 85 chars + #Shorts), "
            f"'youtube_description' (2-line Hindi hook + 5 hashtags), and 'youtube_tags' (array of 10 strings)."
            if expect_json
            else "Return ONLY a single simplified, safe English visual prompt string with no markdown."
        )
        prompt = (
            f"Pipeline crashed at '{step}'.\nFaulty Data: {data}\nError: {trace}\n"
            f"Fix the data so the step succeeds. {format_rule}"
        )
        if self.client:
            try:
                res = self.client.messages.create(
                    model=self.model,
                    max_tokens=CLAUDE_JSON_MAX_TOKENS,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = anthropic_response_text(res)
                return clean_json_response(text) if expect_json else text
            except Exception as e:
                print(f"[Healer] Direct Claude failed ({e}); using NVIDIA Build text model...")

        if expect_json:
            try:
                return self.nvidia_hub.chat_json("You are an automated JSON pipeline debugger.", prompt, self.text_models)
            except Exception:
                pass
            return {
                "script": (
                    "रुक जाओ! अगर तुमने इस पुराने मंदिर का दरवाज़ा खोला, तो वापस लौटने का कोई रास्ता नहीं बचेगा। "
                    "एक अंधेरी रात हमारा छोटा मुसाफिर जंगल में रास्ता भटककर इस काई से ढके रहस्यमयी मंदिर में पहुँच गया। "
                    "अंदर कदम रखते ही हवा एकदम थम गई और पत्थरों की दरारों से अजीब सी हरी रोशनी चमकने लगी। "
                    "उसे लगा ये कोई साधारण खजाना है, इसलिए वो धीरे-धीरे सीढ़ियाँ उतरता गया। "
                    "लेकिन तभी, उसके ठीक पीछे की दीवार हिलने लगी और एक विशाल काली परछाईं बाहर निकल आई! "
                    "उसकी खाली सफेद आँखें सीधे हमारे मुसाफिर पर टिक गईं। वो जान बचाकर भागा, "
                    "टूटे हुए खंभों से छलांग लगाता हुआ और झूलती बेलों के नीचे से फिसलता हुआ। "
                    "मगर असली खतरा अभी बाकी था! आगे एक पुराना टूटा हुआ लकड़ी का पुल था और नीचे गहरी काली खाई। "
                    "जैसे ही वो उस पर दौड़ा, एक-एक करके तख्ते टूटकर नीचे गिरने लगे। "
                    "पीछे मुड़कर देखा तो वो परछाईं काले धुएं की लहर बनकर हवा में उड़ती हुई ठीक उस पर झपट पड़ी! "
                    "बचने का कोई रास्ता नहीं बचा था, लेकिन तभी टूटी छत से सूरज की एक तेज़ सुनहरी किरण अंदर आ गिरी। "
                    "मुसाफिर ने अपनी पूरी ताकत लगाकर रोशनी की तरफ आखिरी छलांग लगाई। "
                    "सूरज की किरण लगते ही वो राक्षस चीखकर चमकती राख में बदल गया और जंगल फिर से शांत हो गया। "
                    "और यही वजह है कि आज भी लोग कहते हैं..."
                ),
                "scenes": [
                    {"image_prompt": "photorealistic 3D explorer with a small backpack before a giant mossy temple gate at dusk", "motion_prompt": "the explorer braces and pushes open the heavy stone door as it grinds outward, mist pours through, slow camera dolly-in"},
                    {"image_prompt": "photorealistic ancient stone temple hallway with glowing emerald cracks and the same 3D explorer", "motion_prompt": "the explorer cautiously walks down the glowing corridor, lantern light sweeps over carvings and green spores drift past camera in a smooth tracking shot"},
                    {"image_prompt": "same 3D explorer descending mossy temple stairs with a small lantern", "motion_prompt": "the explorer steps down carefully, glancing at the carvings as lantern light flickers across the walls"},
                    {"image_prompt": "massive dark horned shadow spirit emerging from a temple wall behind the same explorer", "motion_prompt": "black smoke tendrils erupt from the wall and form a towering shadow creature while the explorer gasps and turns"},
                    {"image_prompt": "cinematic close-up of shadow creature's glowing hollow eyes", "motion_prompt": "ink-like smoke coils around the creature's eyes as it leans toward camera, dramatic slow push-in"},
                    {"image_prompt": "same 3D explorer sprinting between ancient temple pillars with hanging vines", "motion_prompt": "the explorer sprints and dodges falling rubble, vines whip in the wind, fast side-tracking camera"},
                    {"image_prompt": "same explorer leaping over a fallen moss-covered stone column", "motion_prompt": "the explorer jumps over the broken pillar and lands running as dust bursts into the air"},
                    {"image_prompt": "same explorer crossing a crumbling wooden bridge over a dark abyss", "motion_prompt": "bridge planks snap behind the explorer as they run, boards tumble into the chasm, dynamic tracking camera"},
                    {"image_prompt": "giant wave of black shadow smoke surging across a chasm toward the explorer", "motion_prompt": "the smoke creature lunges across the gap as a gust bends the explorer's clothes and sends debris flying"},
                    {"image_prompt": "golden beam of sunlight piercing the broken temple ceiling above the explorer", "motion_prompt": "the explorer leaps into the sunbeam while dust and glowing particles spiral upward"},
                    {"image_prompt": "shadow creature dissolving into luminous wisps as the explorer stands in a lush sunlit valley", "motion_prompt": "the creature bursts into fading golden sparks, the explorer exhales as the camera glides back to reveal the green valley"},
                ],
                "youtube_title": "इस पुराने मंदिर का दरवाज़ा कभी मत खोलना! 😱 #Shorts",
                "youtube_description": "क्या छोटा मुसाफिर काली परछाईं से बच पाएगा? पूरी कहानी अंत तक देखें!\n\n#Shorts #HindiStory #3DCGI #ViralHindi",
                "youtube_tags": ["shorts", "hindi story", "3d cgi", "horror mystery", "viral hindi", "kahani", "short story", "trending"],
            }
        return "Photorealistic 3D CGI fantasy forest, explorer sprinting through glowing foliage, cinematic tracking shot"


class APISafeguardManager:
    def __init__(self):
        self.claude_key = os.getenv("CLAUDE_API_KEY", "")
        self.nvidia_key = os.getenv("NVIDIA_API_KEY", "")
        self.fal_key = os.getenv("FAL_KEY", "")
        self.claude_model = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
        self.kimi_key = os.getenv("KIMI_API_KEY", "")
        self.flux_key = os.getenv("FLUX_API_KEY", "")
        self.wan_key = os.getenv("WAN_API_KEY", "")

        if not self.claude_key:
            raise ValueError("CRITICAL: CLAUDE_API_KEY is missing in .env or GitHub Secrets.")

        self.prefs = {
            "text": parse_env_list(
                "NVIDIA_TEXT_MODELS",
                "mistralai/mistral-large-3-675b-instruct-2512",
            ),
        }
        self.nvidia = None
        if self.nvidia_key:
            nvidia_chat_base = os.getenv("NVIDIA_CHAT_BASE_URL", NVIDIA_CHAT_BASE).rstrip("/")
            parsed_chat_base = urllib.parse.urlparse(nvidia_chat_base)
            if parsed_chat_base.scheme != "https" or not parsed_chat_base.netloc:
                raise ValueError("NVIDIA_CHAT_BASE_URL must be a valid HTTPS URL.")
            nvidia_image_endpoint = os.getenv("NVIDIA_IMAGE_ENDPOINT", NVIDIA_IMAGE_ENDPOINT)
            parsed_image_endpoint = urllib.parse.urlparse(nvidia_image_endpoint)
            if parsed_image_endpoint.scheme != "https" or not parsed_image_endpoint.netloc:
                raise ValueError("NVIDIA_IMAGE_ENDPOINT must be a valid HTTPS URL.")
            nvidia_image_fallback_endpoint = os.getenv(
                "NVIDIA_IMAGE_FALLBACK_ENDPOINT",
                NVIDIA_IMAGE_FALLBACK_ENDPOINT,
            )
            parsed_image_fallback_endpoint = urllib.parse.urlparse(nvidia_image_fallback_endpoint)
            if (
                parsed_image_fallback_endpoint.scheme != "https"
                or not parsed_image_fallback_endpoint.netloc
            ):
                raise ValueError("NVIDIA_IMAGE_FALLBACK_ENDPOINT must be a valid HTTPS URL.")
            self.nvidia = NvidiaBuildHub(
                self.nvidia_key,
                self.prefs["text"],
                nvidia_image_endpoint,
                nvidia_chat_base,
                nvidia_image_fallback_endpoint,
            )
        self.text = (
            KimiApiHub(
                self.kimi_key,
                os.getenv("KIMI_MODEL", "kimi-k3.1-pro"),
                os.getenv("KIMI_API_BASE_URL", KIMI_API_BASE),
            )
            if self.kimi_key
            else self.nvidia
        )
        if self.text is None:
            raise ValueError("CRITICAL: Configure KIMI_API_KEY or NVIDIA_API_KEY for text refinement.")
        self.flux = (
            FluxApiHub(
                self.flux_key,
                os.getenv("FLUX_API_BASE_URL", FLUX_API_BASE),
                os.getenv("FLUX_MODEL", FLUX_MODEL),
                int(os.getenv("FLUX_TIMEOUT_SECONDS", "300")),
                float(os.getenv("FLUX_POLL_INTERVAL", "1")),
            )
            if self.flux_key
            else None
        )
        self.wan = (
            WanApiHub(
                self.wan_key,
                os.getenv("WAN_API_BASE_URL", WAN_API_BASE),
                os.getenv("WAN_MODEL", WAN_MODEL),
                int(os.getenv("WAN_TIMEOUT_SECONDS", "1200")),
                int(os.getenv("WAN_POLL_INTERVAL", "15")),
            )
            if self.wan_key
            else None
        )
        self.image = self.flux or self.nvidia
        if self.image is None:
            raise ValueError("CRITICAL: Configure FLUX_API_KEY or NVIDIA_API_KEY for keyframe images.")

        self.hindi_voice = os.getenv("HINDI_VOICE", "hi-IN-MadhurNeural")
        self.hindi_rate = os.getenv("HINDI_VOICE_RATE", "+10%")
        self.hindi_pitch = os.getenv("HINDI_VOICE_PITCH", "+2Hz")
        self.min_duration = float(os.getenv("MIN_VIDEO_DURATION", "57"))
        self.max_duration = float(os.getenv("MAX_VIDEO_DURATION", "64"))
        self.target_scenes = int(os.getenv("TARGET_SCENE_COUNT", "11"))

        self.comfy = ComfyUIVideoHub(
            os.getenv("COMFYUI_BASE_URL", ""),
            os.getenv("COMFYUI_API_KEY", ""),
            os.getenv("COMFYUI_WORKFLOW_PATH", "comfyui_ltx_api_workflow.json"),
        )
        self.fal = FalVideoHub(self.fal_key)
        self.healer = ClaudeHealer(self.claude_key, self.claude_model, self.text, self.prefs["text"])

    def safe_call(self, func, step_name, data_context, expect_json=True, retries=2, **kwargs):
        for attempt in range(retries):
            try:
                return func(**kwargs)
            except Exception as e:
                print(f"[Warning] {step_name} failed (Attempt {attempt + 1}/{retries}): {e}")
                response = getattr(e, "response", None)
                status_code = getattr(response, "status_code", None)
                if status_code is not None and 400 <= status_code < 500:
                    raise
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    kwargs["context"] = self.healer.fix_error(
                        step_name,
                        data_context,
                        str(e),
                        expect_json=expect_json,
                        target_scenes=self.target_scenes,
                    )
                else:
                    raise


class PeakTrendCrawler:
    """
    Multi-source topic discovery focused on mathematics, science, social science,
    general knowledge, and history.
    """

    NICHE_ANCHOR = (
        "accurate, fascinating educational stories about mathematics, science, social science, "
        "general knowledge, and world or Indian history; explainable facts with a compelling story"
    )
    SCHEDULED_FALLBACK_TOPICS = {
        "mathematics": "गणित में शून्य से भाग देना क्यों संभव नहीं है?",
        "science": "आसमान नीला क्यों दिखाई देता है?",
        "social_sciences": "समाजों में पैसा और भरोसा कैसे विकसित हुए?",
        "general_knowledge": "कुछ देशों में सड़क पर बाईं ओर गाड़ी क्यों चलाते हैं?",
        "history": "कागज़ ने दुनिया के इतिहास को कैसे बदल दिया?",
    }
    DOMAIN_KEYWORDS = {
        "mathematics": (
            "math", "mathematics", "mathematician", "equation", "theorem", "geometry", "algebra",
            "calculus", "probability", "statistics", "prime number", "fibonacci", "infinity",
            "number theory", "mathematical",
        ),
        "history": (
            "history", "historical", "ancient", "archaeology", "archaeological", "civilization",
            "civilisation", "empire", "emperor", "dynasty", "artifact", "artefact", "ruins",
            "medieval", "century", "centuries", "war", "revolution", "historian", "heritage",
            "kingdom", "fossil", "excavation", "unesco",
        ),
        "social_sciences": (
            "social science", "sociology", "sociological", "economics", "economic", "psychology",
            "psychological", "anthropology", "political science", "civics", "public policy",
            "democracy", "election", "government", "geography", "demography", "society",
            "social behavior", "human behavior",
        ),
        "science": (
            "science", "scientist", "research", "study", "discovery", "discovered", "experiment",
            "physics", "biology", "chemistry", "medical", "medicine", "health", "nasa", "space",
            "planet", "astronomy", "ocean", "climate", "species", "animal", "nature", "wildlife",
            "environment", "earthquake", "volcano",
        ),
        "technology": (
            "technology", "tech", "artificial intelligence", " ai ", "robot", "robotics", "software",
            "computer", "internet", "cyber", "digital", "app", "startup", "gadget", "invention",
            "inventor", "engineering",
        ),
        "internet_culture": (
            "viral", "meme", "reddit", "youtube", "tiktok",             "internet culture",
            "social media", "online trend", "streamer", "influencer", "creator",
        ),
        "arts_and_culture": (
            "culture", "cultural", "music", "film", "movie", "art", "artist", "book", "literature",
            "language", "festival", "tradition", "fashion", "food", "museum",
        ),
        "human_stories": (
            "survivor", "survived", "survival", "rescued", "rescue", "missing", "journey",
            "record-breaking", "record breaking", "community", "mystery", "unusual", "incredible",
            "people", "family",
        ),
    }

    @staticmethod
    def _infer_domain(title: str, source: str = "") -> str:
        text = f"{source.lower()} {title.lower()}"

        def matches_domain(domain):
            return any(
                re.search(rf"(?<!\w){re.escape(keyword.strip())}(?!\w)", text)
                for keyword in PeakTrendCrawler.DOMAIN_KEYWORDS[domain]
            )

        if matches_domain("history"):
            return "history"
        if matches_domain("mathematics"):
            return "mathematics"
        for domain in (
            "social_sciences",
            "science",
            "technology",
            "internet_culture",
            "arts_and_culture",
            "human_stories",
        ):
            if matches_domain(domain):
                return domain
        return "general_knowledge"

    @staticmethod
    def _scheduled_topic_domain(now: datetime | None = None) -> str | None:
        if os.environ.get("GITHUB_EVENT_NAME") != "schedule":
            return None

        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        categories = (
            "mathematics",
            "science",
            "social_sciences",
            "general_knowledge",
            "history",
        )
        slot = 1 if current.astimezone(timezone.utc).hour >= 14 else 0
        index = (current.astimezone(timezone.utc).date().toordinal() * 2 + slot) % len(categories)
        return categories[index]

    @staticmethod
    def _diverse_shortlist(candidates: list[dict], limit: int = 8) -> list[dict]:
        shortlist = []
        selected_domains = set()
        for item in candidates:
            if item["domain"] not in selected_domains:
                shortlist.append(item)
                selected_domains.add(item["domain"])
            if len(shortlist) == limit:
                return shortlist
        for item in candidates:
            if item not in shortlist:
                shortlist.append(item)
            if len(shortlist) == limit:
                break
        return shortlist

    @staticmethod
    def _load_used_topics() -> set[str]:
        if not os.path.exists(USED_TOPICS_FILE):
            return set()
        try:
            with open(USED_TOPICS_FILE, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()

    @staticmethod
    def _save_used_topic(topic: str):
        used = list(PeakTrendCrawler._load_used_topics())
        used.append(topic.lower().strip())
        with open(USED_TOPICS_FILE, "w", encoding="utf-8") as f:
            json.dump(used[-100:], f, ensure_ascii=False, indent=2)

    @staticmethod
    def _parse_traffic(traffic_str: str) -> float:
        digits = re.sub(r"[^\d]", "", traffic_str or "")
        return float(digits) if digits else 100.0

    @staticmethod
    def _fetch_google_trends(geos=("IN", "US")) -> list[dict]:
        candidates = []
        ns = {"ht": "https://trends.google.com/trending/rss"}
        for geo in geos:
            try:
                r = requests.get(
                    "https://trends.google.com/trending/rss",
                    params={"geo": geo},
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=15,
                )
                r.raise_for_status()
                root = ET.fromstring(r.content)
                for item in root.findall(".//item")[:10]:
                    title_el = item.find("title")
                    if title_el is None or not title_el.text:
                        continue
                    title = title_el.text.strip()
                    traffic_el = item.find("ht:approx_traffic", ns)
                    traffic = PeakTrendCrawler._parse_traffic(
                        traffic_el.text if traffic_el is not None else "500"
                    )
                    news_el = item.find(".//ht:news_item_title", ns)
                    context = news_el.text.strip() if (news_el is not None and news_el.text) else ""
                    geo_boost = 1.4 if geo == "IN" else 1.0
                    score = math.log10(traffic + 10.0) * 25.0 * geo_boost
                    candidates.append(
                        {
                            "title": f"{title} — {context}" if context else title,
                            "source": f"GoogleTrends-{geo}",
                            "base_score": score,
                        }
                    )
            except Exception as e:
                print(f"[Crawler] Google Trends ({geo}) warning: {e}")
        return candidates

    @staticmethod
    def _fetch_google_news_india() -> list[dict]:
        feeds = [
            ("https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en", "world_and_current_events"),
            (
                "https://news.google.com/rss/headlines/section/topic/SCIENCE?hl=en-IN&gl=IN&ceid=IN:en",
                "science",
            ),
            (
                "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en",
                "technology",
            ),
            (
                "https://news.google.com/rss/search?q=history+OR+archaeology+OR+ancient+civilization&hl=en-IN&gl=IN&ceid=IN:en",
                "history",
            ),
            (
                "https://news.google.com/rss/search?q=internet+culture+OR+viral+trend+OR+unusual+human+story&hl=en-IN&gl=IN&ceid=IN:en",
                "internet_culture",
            ),
        ]
        candidates = []
        for url, feed_domain in feeds:
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
                r.raise_for_status()
                root = ET.fromstring(r.content)
                for idx, item in enumerate(root.findall(".//item")[:6]):
                    title_el = item.find("title")
                    if title_el is not None and title_el.text:
                        clean_title = title_el.text.split(" - ")[0].strip()
                        candidates.append(
                            {
                                "title": clean_title,
                                "source": f"GoogleNews-IN-{feed_domain}",
                                "domain": feed_domain,
                                "base_score": 65.0 - idx * 4.0,
                            }
                        )
            except Exception:
                continue
        return candidates

    @staticmethod
    def _fetch_reddit_velocity() -> list[dict]:
        subreddits = [
            ("AskHistorians", 1.35),
            ("IndianHistory", 1.3),
            ("history", 1.25),
            ("science", 1.25),
            ("space", 1.2),
            ("technology", 1.15),
            ("Damnthatsinteresting", 1.2),
            ("todayilearned", 1.2),
            ("indiasocial", 1.15),
            ("UnresolvedMysteries", 1.1),
        ]
        candidates = []
        now = datetime.now(timezone.utc).timestamp()
        headers = {"User-Agent": "StoryTellersVideoBot/4.0"}
        for sub, boost in subreddits:
            try:
                r = requests.get(
                    f"https://www.reddit.com/r/{sub}/hot.json?limit=5",
                    headers=headers,
                    timeout=12,
                )
                r.raise_for_status()
                for post in r.json()["data"]["children"]:
                    d = post["data"]
                    if d.get("stickied") or d.get("over_18"):
                        continue
                    title = d.get("title", "").strip()
                    ups = max(1, int(d.get("ups", 1)))
                    age_hrs = max(0.5, (now - float(d.get("created_utc", now))) / 3600.0)
                    velocity = ups / age_hrs
                    score = math.log10(velocity + 10.0) * 30.0 * boost
                    candidates.append(
                        {
                            "title": title,
                            "source": f"r/{sub}",
                            "domain": PeakTrendCrawler._infer_domain(title, sub),
                            "base_score": score,
                        }
                    )
            except Exception:
                continue
        return candidates

    @staticmethod
    def get_best_viral_topic(sg: APISafeguardManager) -> str:
        print("[Crawler] Running Peak Multi-Source Viral Scan (India + Global)...")
        used = PeakTrendCrawler._load_used_topics()

        raw_pool = (
            PeakTrendCrawler._fetch_google_trends(("IN", "US"))
            + PeakTrendCrawler._fetch_google_news_india()
            + PeakTrendCrawler._fetch_reddit_velocity()
        )

        seen = set()
        pool = []
        for item in raw_pool:
            key = item["title"].lower().strip()
            if len(key) < 12 or key in seen or key in used:
                continue
            seen.add(key)
            item.setdefault("domain", PeakTrendCrawler._infer_domain(item["title"], item["source"]))
            pool.append(item)

        if not pool:
            scheduled_domain = PeakTrendCrawler._scheduled_topic_domain()
            if scheduled_domain:
                fallback_topic = PeakTrendCrawler.SCHEDULED_FALLBACK_TOPICS[scheduled_domain]
                print(
                    f"[Crawler] No trending candidates found; using the "
                    f"{scheduled_domain} evergreen fallback."
                )
                PeakTrendCrawler._save_used_topic(fallback_topic)
                return fallback_topic
            return "एक रहस्यमयी गहरा समुद्र जहाँ इंसान आज तक नहीं पहुँच पाया"

        pool.sort(key=lambda x: x["base_score"], reverse=True)
        # Keep high-signal stories while making sure trend-heavy feeds cannot crowd
        # history, science, or other domains out of the editor's candidate set.
        top_pool = []
        domain_counts = {}
        for item in pool:
            domain = item["domain"]
            if domain_counts.get(domain, 0) >= 5:
                continue
            top_pool.append(item)
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            if len(top_pool) == 30:
                break

        for item in top_pool:
            item["final_score"] = item["base_score"]

        top_pool.sort(key=lambda x: x["final_score"], reverse=True)
        scheduled_domain = PeakTrendCrawler._scheduled_topic_domain()
        if scheduled_domain:
            scheduled_candidates = [
                item for item in top_pool if item["domain"] == scheduled_domain
            ]
            if scheduled_candidates:
                shortlist = PeakTrendCrawler._diverse_shortlist(scheduled_candidates)
            else:
                fallback_topic = PeakTrendCrawler.SCHEDULED_FALLBACK_TOPICS[scheduled_domain]
                print(
                    f"[Crawler] No trending candidates for scheduled domain {scheduled_domain}; "
                    "using its evergreen fallback."
                )
                PeakTrendCrawler._save_used_topic(fallback_topic)
                return fallback_topic
        else:
            shortlist = PeakTrendCrawler._diverse_shortlist(top_pool)

        shortlist_text = "\n".join(
            f"{i + 1}. [Domain: {c['domain']} | Source: {c['source']}] {c['title']}"
            for i, c in enumerate(shortlist)
        )
        selector_prompt = (
            "You select topics for Story Tellers, a factual, entertaining short-story channel. "
            "Pick the strongest accurate, story-worthy topic from the list for a 60-second Hindi animated Short. "
            "Prioritize a fresh, specific angle with an instantly understandable mystery, vivid visual potential, "
            "and a surprising answer supported by reliable facts; do not choose a topic only because it is trending. "
            "Prioritize mathematics, science, social science, general knowledge, and world or Indian history. "
            "Prefer the scheduled subject when one is specified, and choose a different subject area across "
            "scheduled runs. Avoid unrelated internet trends, celebrity gossip, outrage bait, and routine "
            "political or sports-score headlines. "
            "Do not invent facts or promise a revelation the evidence cannot deliver. Give a compelling angle "
            "that clearly distinguishes confirmed facts from dramatization.\n"
            f"Scheduled subject focus: {scheduled_domain or 'manual run; choose the best educational topic'}.\n"
            f"Topics:\n{shortlist_text}\n"
            'Return ONLY raw JSON: {"chosen_index": 1, "viral_hindi_angle": "short compelling Hindi story angle"}'
        )

        chosen_title = shortlist[0]["title"]
        chosen_angle = chosen_title
        try:
            if sg.claude_key:
                client = anthropic.Anthropic(api_key=sg.claude_key)
                res = client.messages.create(
                    model=sg.claude_model,
                    max_tokens=CLAUDE_SELECTOR_MAX_TOKENS,
                    messages=[{"role": "user", "content": selector_prompt}],
                )
                picked = clean_json_response(anthropic_response_text(res))
            else:
                picked = sg.text.chat_json(
                    "You are a viral Hindi YouTube Shorts producer.", selector_prompt, sg.prefs["text"]
                )

            idx = max(0, min(len(shortlist) - 1, int(picked.get("chosen_index", 1)) - 1))
            chosen_title = shortlist[idx]["title"]
            chosen_angle = picked.get("viral_hindi_angle") or chosen_title
            print(
                f"[Crawler] Peak Winner [{shortlist[idx]['domain']} / {shortlist[idx]['source']}]: "
                f"{chosen_title}"
            )
            print(f"[Crawler] Viral Angle: {chosen_angle}")
        except Exception as e:
            print(f"[Crawler] Selector fallback ({e}): using top ranked trend.")

        PeakTrendCrawler._save_used_topic(chosen_title)
        return f"{chosen_title} | Angle: {chosen_angle}"


class IntelligenceCore:
    def __init__(self, sg: APISafeguardManager):
        self.sg = sg
        self.claude = anthropic.Anthropic(api_key=sg.claude_key) if sg.claude_key else None

    def draft_hindi_viral(self, topic: str, context=None) -> dict:
        if isinstance(context, dict) and "script" in context and "scenes" in context:
            return context

        n_scenes = self.sg.target_scenes
        prompt = f"""
You are the Hindi story writer for Story Tellers, a channel sharing fascinating stories from history, science, technology, nature, internet culture, arts, and human experience.
Create an original, ADDICTIVE, suspenseful, fast-paced 1-MINUTE Hindi voiceover script + {n_scenes} animated action scenes for:
TOPIC: {topic}

STRICT RULES FOR THE 1-MINUTE HINDI SCRIPT:
1. Language: Natural spoken conversational Hindi written in Devanagari script (use natural everyday words like लोग, टाइम, शॉक, सीक्रेट rather than heavy textbook Hindi). NO emojis, NO hashtags, NO stage directions like [Pause] or [Music].
2. Length: STRICTLY 165 to 185 Hindi words so the narration lasts right around 60 seconds (between 57 and 63 seconds).
3. First second: Start in the middle of the most intriguing moment with a concrete image or unanswered question. State a specific, truthful promise of what the viewer will learn; no greeting, setup preamble, or empty clickbait.
4. One story question: Establish one simple curiosity gap the viewer can repeat back. Give only the context needed to understand what is at stake; do not force a fictional protagonist, ticking clock, or danger into a factual story.
5. Retention rhythm: Use concise, varied spoken sentences. Deliver a new clue, visual change, consequence, or mini-payoff every 5-7 seconds. Build 2-3 escalating, causally connected reveals; each should meaningfully change the viewer's understanding. Do not manufacture twists when the evidence does not support them.
6. Suspense and clarity: Hold the strongest supported explanation until the final third, while giving enough clues to make it fair. Use concrete sensory details, remove filler and repetition, and keep the story understandable on first listen.
7. Payoff and loop: Answer the opening question clearly, then end with a short phrase or image that connects naturally back to the opening without withholding the promised answer.
8. Accuracy: Treat factual history, science, and current events responsibly. Do not invent dates, quotes, discoveries, or other real-world facts, and never present fiction as verified news. Keep established facts distinct from any clearly framed dramatization.

STRICT RULES FOR THE {n_scenes} SCENES (ALL IN ENGLISH):
Each scene object MUST have:
- "image_prompt": Photorealistic, high-end 3D CGI film frame with believable anatomy, physically based materials, realistic surfaces, natural light and atmospheric depth, vertical 9:16. Scene 1 is the opening frame: show the hook instantly with a clear focal subject, readable expression or striking scale, and strong foreground/background contrast; no establishing shot or title card.
- "motion_prompt": Depict the exact story beat as continuous, lifelike 3D motion with believable weight, momentum, contact, and environmental response. Move characters and surroundings (for example cloth, dust, water, foliage, or machinery when present) and specify one purposeful camera move. No frozen subjects, slideshow motion, sudden cuts, or morphing.
- "math_formula" (optional): a concise LaTeX expression for a scene that explains a mathematical or scientific relationship. Use only basic operators and allow-listed commands such as \\frac, \\sqrt, \\pi, \\theta, \\Delta, \\times, and \\cdot. Omit it for other scenes.
Scenes must follow the script in order, change the composition or reveal new visual information at each beat, and communicate the hook, clues, escalation, and payoff. Keep characters consistent when present; do not add text, captions, logos, or an unsupported protagonist.

YOUTUBE METADATA RULES:
- "youtube_title": Specific, compelling Hindi/Hinglish curiosity-gap title under 85 characters ending with #Shorts; accurate to the story, with no misleading claim.
- "youtube_description": One concise Hindi hook that tells viewers what question the Short answers, followed by #Shorts and 2-3 topic-relevant hashtags.
- "youtube_tags": Array of 10 relevant Hindi and English search terms about this story; avoid unrelated trend tags.

Return ONLY raw JSON with keys:
"script", "scenes", "youtube_title", "youtube_description", "youtube_tags"
"""
        if self.claude:
            print(f"[Tier 1] {self.sg.claude_model} crafting 1-min Hindi script ({n_scenes} scenes)...")
            res = self.claude.messages.create(
                model=self.sg.claude_model,
                max_tokens=CLAUDE_JSON_MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            return clean_json_response(anthropic_response_text(res))

        return self.sg.text.chat_json(
            "You are India's top viral Hindi YouTube Shorts storyteller.", prompt, self.sg.prefs["text"]
        )

    def enrich_cinematics(self, data: dict, context=None) -> dict:
        payload_data = context if isinstance(context, dict) else data
        n_scenes = self.sg.target_scenes
        print("[Tier 2] Kimi sharpening the Hindi hook and motion prompts...")
        system_prompt = (
            "You are a suspense-story editor and animation director polishing a Hindi YouTube Short drafted by Claude. "
            "Preserve the core premise, factual anchors, real people or subjects, and causal plot. Make the first 2 seconds gripping, "
            "start on the most intriguing supported detail, and build around one easy-to-follow viewer question. "
            "Plant clues before reveals and deliver a new clue or mini-payoff every 5-7 seconds; each reveal must be "
            "causal and change the viewer's understanding. Do not force fictional stakes or twists into factual topics. "
            "Remove filler and repetition; answer the central question clearly and let the final line loop into the "
            "opening naturally. Never add unsupported real-world claims or misleading clickbait. "
            "Keep the Devanagari Hindi script strictly 165-185 words, conversational, with no emojis or stage directions. "
            f"Ensure exactly {n_scenes} scenes follow the script in order, preserving character appearance when characters are present. "
            "Preserve or add a concise math_formula in scenes that explain a mathematical or scientific relationship; "
            "use only basic LaTeX operators and safe commands (frac, sqrt, pi, theta, Delta, times, cdot), without "
            "text, input, or custom LaTeX commands. Omit math_formula where it does not help explain the scene. "
            "Make scene 1 a scroll-stopping vertical opening frame that visualizes the spoken hook immediately, with a clear "
            "focal subject and no establishing shot or title card. Make each following shot reveal new story information. "
            "Make every English image_prompt a photorealistic high-end 3D CGI film frame with physically based materials, "
            "lifelike surfaces, natural lighting, atmospheric depth, and consistent character appearance. "
            "Make every motion_prompt a continuous, lifelike 3D action with believable weight, momentum, contact, "
            "moving surroundings, and a purposeful camera move. Avoid frozen subjects, slideshow motion, morphing, "
            "text, captions, and logos. "
            "Sharpen the specific, accurate curiosity-gap youtube_title (under 85 characters + #Shorts), concise Hindi "
            "description, and topic-relevant tags; avoid generic or unrelated hashtags. "
            "Return ONLY raw JSON with the exact keys: 'script', 'scenes', "
            "'youtube_title', 'youtube_description', 'youtube_tags'."
        )
        try:
            return self.sg.text.chat_json(
                system_prompt, json.dumps(payload_data, ensure_ascii=False), self.sg.prefs["text"]
            )
        except Exception as error:
            if not self.claude:
                raise
            print(f"[Tier 2] NVIDIA refinement failed ({error}); retrying with Claude...")
            response = self.claude.messages.create(
                model=self.sg.claude_model,
                max_tokens=CLAUDE_JSON_MAX_TOKENS,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"{system_prompt}\n\nDraft JSON:\n"
                            f"{json.dumps(payload_data, ensure_ascii=False)}"
                        ),
                    }
                ],
            )
            return clean_json_response(anthropic_response_text(response))


class MediaEngine:
    @staticmethod
    async def generate_hindi_voiceover(
        script: str, sg: APISafeguardManager, audio_out: str = "audio_hi.mp3"
    ) -> tuple[str, list[tuple[float, float]]]:
        voices = list(dict.fromkeys((sg.hindi_voice, "hi-IN-SwaraNeural")))
        audio_temp = f"{audio_out}.part"
        last_error = None

        for voice in voices:
            for attempt in range(2):
                print(
                    f"[Voice] Synthesizing Hindi narration ({voice}, rate={sg.hindi_rate}, "
                    f"attempt {attempt + 1}/2)..."
                )
                submaker = edge_tts.SubMaker()
                try:
                    communicate = edge_tts.Communicate(
                        text=script,
                        voice=voice,
                        rate=sg.hindi_rate,
                        pitch=sg.hindi_pitch,
                        boundary="WordBoundary",
                    )
                    received_audio = False
                    with open(audio_temp, "wb") as audio_file:
                        async for chunk in communicate.stream():
                            if chunk["type"] == "audio":
                                audio_file.write(chunk["data"])
                                received_audio = True
                            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                                submaker.feed(chunk)

                    if not received_audio:
                        raise RuntimeError(f"Edge TTS returned no audio for voice {voice}.")
                    os.replace(audio_temp, audio_out)
                    break
                except Exception as error:
                    last_error = error
                    print(f"[Voice] {voice} synthesis failed: {error}")
                    if attempt == 0:
                        await asyncio.sleep(1)
                finally:
                    if os.path.exists(audio_temp):
                        os.remove(audio_temp)
            else:
                continue
            break
        else:
            raise RuntimeError(
                f"Hindi voice synthesis failed for configured voice and fallback "
                f"({', '.join(voices)})."
            ) from last_error

        srt_text = submaker.get_srt()
        with open("subs_hi.srt", "w", encoding="utf-8") as f:
            f.write(srt_text)

        pattern = r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})"
        times = []
        for start, end in re.findall(pattern, srt_text):
            def to_sec(ts: str) -> float:
                h, m, s = ts.replace(",", ".").split(":")
                return int(h) * 3600 + int(m) * 60 + float(s)
            times.append((to_sec(start), to_sec(end)))
        return audio_out, times

    @staticmethod
    def generate_animated_scene(
        scene_obj: dict | str,
        idx: int,
        sg: APISafeguardManager,
        use_ai_video: bool = True,
        require_ai_video: bool = False,
        context=None,
    ) -> tuple[str, str]:
        """Create a photorealistic CGI keyframe and require generated motion when requested."""
        if isinstance(context, str):
            img_prompt = context
            mot_prompt = f"dynamic action motion, {context}, smooth camera movement, floating particles"
        elif isinstance(scene_obj, dict):
            img_prompt = scene_obj.get("image_prompt", "photorealistic 3D explorer in a mossy forest")
            mot_prompt = scene_obj.get("motion_prompt", f"active character movement, {img_prompt}")
        else:
            img_prompt = str(scene_obj)
            mot_prompt = f"active character movement, {img_prompt}"

        styled_img = (
            "Photorealistic high-end 3D CGI film frame, believable anatomy and proportions, physically based "
            "materials, realistic stone, skin, fabric, water and foliage, natural cinematic lighting, "
            "volumetric atmosphere, lens depth of field, fine texture detail, vertical 9:16. Keep character "
            "identity, face, outfit and props consistent across scenes. No illustration, anime, text, captions, "
            "logos, borders or extra characters. "
            f"Scene details: {img_prompt}"
        )
        styled_motion = (
            "Photorealistic cinematic 3D CGI video, one continuous coherent shot with real-time natural motion. "
            "Maintain visible, motivated movement throughout the shot: animate the subject with believable weight, "
            "inertia, balance, facial micro-expressions and physical contact; make the surrounding environment respond "
            "naturally with moving dust, cloth, hair, water, foliage or debris when present. Use realistic material "
            "response, natural light, atmospheric depth, cinematic composition and a deliberate smooth camera move. "
            "Preserve identity and scene geometry. No frozen subjects, slideshow motion, sudden cuts, camera shake, "
            "morphing, text or logos. "
            f"Animate this exact story action: {mot_prompt}"
        )

        if isinstance(scene_obj, dict) and scene_obj.get("math_formula"):
            from manim_renderer import render_formula_scene

            math_video = render_formula_scene(
                scene_obj["math_formula"],
                f"scene_{idx}.mp4",
            )
            return ("video", math_video)

        image_hub = getattr(sg, "image", None) or sg.nvidia
        img_path = image_hub.generate_image(styled_img, f"scene_{idx}.jpg")

        if use_ai_video:
            wan_hub = getattr(sg, "wan", None)
            if wan_hub and wan_hub.api_key:
                try:
                    wan_video = wan_hub.generate_video(
                        styled_motion,
                        img_path,
                        f"scene_{idx}.mp4",
                        duration=5,
                    )
                    if wan_video:
                        return ("video", wan_video)
                except Exception as e:
                    print(f"[Media] Alibaba Wan 2.6 failed for scene {idx}: {e}; trying configured fallbacks.")

            fal_hub = getattr(sg, "fal", None)
            if fal_hub and fal_hub.api_key:
                try:
                    fal_video = fal_hub.generate_video(
                        styled_motion,
                        img_path,
                        f"scene_{idx}.mp4",
                        duration=5,
                    )
                    if fal_video:
                        return ("video", fal_video)
                except Exception as e:
                    print(f"[Media] Fal Wan 3.0 failed for scene {idx}: {e}; trying ComfyUI/LTX.")

            comfy_hub = getattr(sg, "comfy", None)
            if comfy_hub and comfy_hub.enabled:
                try:
                    comfy_video = comfy_hub.generate_video(
                        styled_motion,
                        img_path,
                        f"scene_{idx}.mp4",
                    )
                    if comfy_video:
                        return ("video", comfy_video)
                except Exception as e:
                    print(f"[Media] ComfyUI/LTX failed for scene {idx}: {e}; using animated keyframe.")
            if require_ai_video:
                raise RuntimeError(
                    f"Scene {idx} has no validated moving video from Alibaba Wan, Fal, or ComfyUI/LTX."
                )
            print(f"[Media] Scene {idx} falling back to dynamic motion-pan + particles image.")

        return ("image", img_path)


class Assembler:
    @staticmethod
    def _cover_fit(clip, target_size=CANVAS_SIZE, overscan: float = 1.0):
        """Scales ANY image or video to 100% fill 1080x1920 with zero black bars."""
        tw = int(target_size[0] * overscan)
        th = int(target_size[1] * overscan)
        scale = max(tw / clip.w, th / clip.h)
        resized = clip.resize(scale)
        return vfx.crop(
            resized,
            width=tw,
            height=th,
            x_center=resized.w / 2,
            y_center=resized.h / 2,
        )

    @staticmethod
    def _add_living_particles(clip, seed: int = 42):
        """Adds subtle drifting atmospheric particles to fallback image scenes."""
        rng = np.random.default_rng(seed)
        num_p = 28
        px = rng.uniform(0, CANVAS_SIZE[0], num_p)
        py = rng.uniform(0, CANVAS_SIZE[1], num_p)
        vx = rng.uniform(-35, 35, num_p)
        vy = rng.uniform(-90, -25, num_p)
        radii = rng.integers(3, 7, num_p)
        phases = rng.uniform(0, 6.28, num_p)

        def draw_particles(get_frame, t):
            frame = get_frame(t).copy()
            h, w, _ = frame.shape
            for i in range(num_p):
                x = int((px[i] + vx[i] * t + 18 * math.sin(t * 2.0 + phases[i])) % w)
                y = int((py[i] + vy[i] * t) % h)
                r = int(radii[i])
                glow = 0.55 + 0.45 * math.sin(t * 4.0 + phases[i])
                y0, y1 = max(0, y - r), min(h, y + r)
                x0, x1 = max(0, x - r), min(w, x + r)
                patch = frame[y0:y1, x0:x1].astype(np.float32)
                color = np.array([255.0, 235.0, 150.0], dtype=np.float32)
                frame[y0:y1, x0:x1] = np.clip(
                    patch * (1.0 - 0.55 * glow) + color * (0.55 * glow), 0, 255
                ).astype(np.uint8)
            return frame

        return clip.fl(draw_particles)

    @staticmethod
    def _build_animated_image_scene(img_path: str, scene_dur: float, idx: int):
        overscan = 1.22
        fitted = Assembler._cover_fit(ImageClip(img_path).set_duration(scene_dur), CANVAS_SIZE, overscan=overscan)

        max_dx = int((fitted.w - CANVAS_SIZE[0]) / 2)
        max_dy = int((fitted.h - CANVAS_SIZE[1]) / 2)
        direction = 1 if idx % 2 == 0 else -1

        def dynamic_pan(t):
            progress = t / max(0.01, scene_dur)
            x = -max_dx + int(direction * max_dx * (progress - 0.5) * 1.6)
            y = -max_dy + int(math.sin(t * 1.8 + idx) * (max_dy * 0.45))
            x = max(-2 * max_dx, min(0, x))
            y = max(-2 * max_dy, min(0, y))
            return (x, y)

        moving = CompositeVideoClip([fitted.set_position(dynamic_pan)], size=CANVAS_SIZE).set_duration(scene_dur)
        intro_len = min(0.4, scene_dur / 3)
        bw_intro = moving.fx(vfx.blackwhite).set_duration(intro_len)
        color_full = moving.crossfadein(intro_len)
        layered = CompositeVideoClip([bw_intro, color_full], size=CANVAS_SIZE).set_duration(scene_dur)
        return Assembler._add_living_particles(layered, seed=100 + idx)

    @staticmethod
    def _build_video_scene(vid_path: str, scene_dur: float):
        clip = VideoFileClip(vid_path).without_audio()
        if clip.duration < scene_dur:
            clip = clip.fx(vfx.loop, duration=scene_dur)
        else:
            clip = clip.subclip(0, scene_dur)
        return Assembler._cover_fit(clip, CANVAS_SIZE, overscan=1.0).set_duration(scene_dur)

    @staticmethod
    def render(
        audio_path: str,
        scene_assets: list[tuple[str, str]],
        music_path: str | None = None,
        output_path: str = "final_hindi_short.mp4",
    ):
        print(f"[Assembler] Stitching {len(scene_assets)} moving scenes into 1080x1920 vertical video...")
        voice = AudioFileClip(audio_path)
        overlap = 0.25 if len(scene_assets) > 1 else 0.0
        # Compensate for crossfade overlap so final video duration matches voiceover exactly
        scene_dur = (voice.duration + (len(scene_assets) - 1) * overlap) / len(scene_assets)
        print(f"[Assembler] Target Duration: {voice.duration:.2f}s ({scene_dur:.2f}s per scene)")

        clips = []
        for i, (kind, path) in enumerate(scene_assets):
            if kind == "video":
                c = Assembler._build_video_scene(path, scene_dur)
            else:
                c = Assembler._build_animated_image_scene(path, scene_dur, i)
            if i > 0 and overlap > 0:
                c = c.crossfadein(overlap)
            clips.append(c)

        final_audio = voice
        bgm = None
        if music_path and os.path.exists(music_path):
            try:
                bgm = AudioFileClip(music_path)
                bgm = afx.audio_loop(bgm, duration=voice.duration).volumex(0.14)
                final_audio = CompositeAudioClip([voice, bgm])
                print("[Assembler] Mixed background music at 14% volume under Hindi narration.")
            except Exception as e:
                print(f"[Assembler] Skipping music mix: {e}")

        final_video = concatenate_videoclips(clips, method="compose", padding=-overlap).set_audio(final_audio)
        final_video.write_videofile(
            output_path,
            fps=30,
            codec="libx264",
            audio_codec="aac",
            threads=4,
            preset="ultrafast",
        )
        final_video.close()
        voice.close()
        if bgm:
            bgm.close()
        for c in clips:
            c.close()
        print(f"[Done] Saved 1-minute moving Hindi Short to: {output_path}")


def save_youtube_metadata(enriched: dict, topic: str):
    title = str(enriched.get("youtube_title") or f"{topic[:75]} #Shorts").strip()
    if "#shorts" not in title.lower():
        title = f"{title[:90]} #Shorts"
    meta = {
        "youtube_title": title[:100],
        "youtube_description": str(
            enriched.get(
                "youtube_description",
                "रोमांचक हिंदी कहानी। वीडियो पसंद आए तो Subscribe करें!\n\n#Shorts #HindiStory #3DCGI",
            )
        ),
        "youtube_tags": enriched.get(
            "youtube_tags",
            ["shorts", "hindi story", "3d cgi", "viral hindi", "trending"],
        ),
    }
    with open(META_OUTPUT_FILE, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    print(f"[Meta] Saved YouTube metadata -> {META_OUTPUT_FILE} | Title: {meta['youtube_title']}")


async def main():
    parser = argparse.ArgumentParser(
        description="Hindi educational Shorts engine with Claude, Kimi, FLUX, Wan, and Manim"
    )
    parser.add_argument("-p", "--prompt", type=str, default=None, help="Manual topic override")
    parser.add_argument(
        "--profile",
        choices=["full-video", "hybrid", "budget"],
        default="full-video",
        help="full-video = require AI-generated motion in every scene; hybrid = first 4 scenes AI video + rest dynamic pan/particles; budget = pan/particles only",
    )
    parser.add_argument("--list-models", action="store_true", help="Print configured AI providers and exit")
    args = parser.parse_args()

    sg = APISafeguardManager()

    if args.list_models:
        print(json.dumps(
            {
                "text": (
                    {"provider": "Kimi", "model": sg.text.model}
                    if isinstance(sg.text, KimiApiHub)
                    else {"provider": "NVIDIA Build", "models": sg.prefs["text"]}
                ),
                "image": (
                    {"provider": "Black Forest Labs", "model": sg.flux.model}
                    if sg.flux
                    else {"provider": "NVIDIA Build", "endpoint": sg.nvidia.image_endpoint}
                ),
                "wan_model": sg.wan.model if sg.wan else None,
                "video": "Alibaba Wan 2.6, fal.ai, or ComfyUI/LTX",
                "math_animation": "Manim + LaTeX",
            },
            indent=2,
        ))
        return

    brain = IntelligenceCore(sg)

    # 1. Peak Viral Trend Crawler (India + Global)
    topic = args.prompt if args.prompt else PeakTrendCrawler.get_best_viral_topic(sg)

    # 2. Addictive 1-Minute Hindi Script Drafting + Enrichment
    base = sg.safe_call(brain.draft_hindi_viral, "Tier-1 Hindi Script", topic, expect_json=True, topic=topic)
    enriched = sg.safe_call(brain.enrich_cinematics, "Tier-2 Cinematic Enrichment", base, expect_json=True, data=base)

    # 3. Synthesize Hindi Voiceover + Calibrate to ~1 Minute (57–64s)
    audio_file, _ = await MediaEngine.generate_hindi_voiceover(enriched["script"], sg)
    for attempt in range(3):
        probe_audio = AudioFileClip(audio_file)
        dur = probe_audio.duration
        probe_audio.close()
        print(f"[Duration Check] Pass {attempt + 1}: {dur:.2f}s (window: {sg.min_duration:.0f}-{sg.max_duration:.0f}s)")
        if sg.min_duration <= dur <= sg.max_duration:
            break
        if attempt == 2:
            if not is_youtube_short_duration(dur):
                raise RuntimeError(
                    f"Voiceover duration {dur:.2f}s is outside YouTube Shorts' "
                    "valid 1-180 second range after calibration."
                )
            print(
                f"::warning::Voiceover is {dur:.2f}s, outside the preferred "
                f"{sg.min_duration:.0f}-{sg.max_duration:.0f}s target, but valid for a YouTube Short; "
                "continuing to render."
            )
            break
        target_duration = (sg.min_duration + sg.max_duration) / 2
        adjusted_rate = calibrated_tts_rate(sg.hindi_rate, dur, target_duration)
        if adjusted_rate != sg.hindi_rate:
            print(
                f"[Duration Check] Adjusting Hindi narration rate "
                f"{sg.hindi_rate} -> {adjusted_rate} and retrying synthesis."
            )
            sg.hindi_rate = adjusted_rate
            audio_file, _ = await MediaEngine.generate_hindi_voiceover(enriched["script"], sg)
            continue
        enriched = sg.healer.calibrate_hindi_duration(
            enriched, dur, sg.min_duration, sg.max_duration, sg.target_scenes
        )
        audio_file, _ = await MediaEngine.generate_hindi_voiceover(enriched["script"], sg)

    # 4. Save YouTube Metadata for youtube_uploader.py
    save_youtube_metadata(enriched, topic)

    # 5. Generate moving scenes (Manim math, Alibaba Wan, then configured fallbacks).
    assets = []
    scenes = enriched.get("scenes", [])
    for i, scene_obj in enumerate(scenes):
        if args.profile == "full-video":
            use_video = True
        elif args.profile == "hybrid":
            use_video = i < 4
        else:
            use_video = False

        asset = sg.safe_call(
            MediaEngine.generate_animated_scene,
            f"Scene {i + 1} Animation",
            scene_obj,
            expect_json=False,
            scene_obj=scene_obj,
            idx=i + 1,
            sg=sg,
            use_ai_video=use_video,
            require_ai_video=args.profile == "full-video",
        )
        assets.append(asset)

    # 6. Assemble Exact 1-Minute 1080x1920 Moving Short
    if assets:
        Assembler.render(audio_file, assets, output_path="final_hindi_short.mp4")


if __name__ == "__main__":
    asyncio.run(main())