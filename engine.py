import os
import re
import json
import time
import math
import base64
import asyncio
import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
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

CLAUDE_JSON_MAX_TOKENS = 16384
CLAUDE_SELECTOR_MAX_TOKENS = 1024
SCULTA_SOURCE_RULES = (
    "For every non-mathematical scene, include 'sculta_geometry' and 'bonedry_motion' as plain "
    "source strings (never Python, shell commands, markdown fences, or comments). Build an original "
    "anime-inspired clay diorama with a clear hero, detailed story props, and a part named 'stage'. "
    "Use 8-24 uniquely named Sculta-Pipe parts, one assignment per line, using only box, sphere, "
    "icosphere, cyl, cone, torus, move, rot, scale, mat, bevel, and subsurf. Keep coordinates in "
    "meters, the character around 1.6-1.9 m tall, and compose mostly vertically within a 1.2 m "
    "portrait-safe width. Use a compact stage pedestal no wider than 0.7 m rather than a broad floor. "
    "Use matte clay materials with distinct hand-painted "
    "colors. Avoid text, logos, and external assets. In BoneDry-Pipe, start with "
    "rig = assembly | rig_from_parts(root=\"stage\",name=\"story\") and connect every other geometry "
    "part exactly once with a named joint(...,parent=\"...\",child=\"...\",type=\"fixed\" or "
    "\"hinge\",anchor=(...),axis=(...)). Animate a story-specific action with "
    "clip = rig | animate(name=\"beat\",duration=5,fps=12,loop=false), then actuate at least one "
    "hinge joint and finish with lint(swept_collision=false). Use one joint declaration per line. "
    "All joint references must use geometry part names; all actuate references must use declared "
    "hinge names. Do not use load, import, export, file, network, or process operations."
)
CLAYMATION_STYLE = (
    "Original anime-inspired claymation: expressive anime silhouettes and facial features sculpted "
    "from tactile modeling clay, visible soft fingerprints and gentle surface irregularities, matte "
    "hand-painted colors, rounded handmade props, bold readable shapes, dramatic anime framing, warm "
    "miniature-set lighting, shallow depth of field, and a carefully composed vertical 9:16 diorama. "
    "Use original designs only; do not imitate any named artist, studio, franchise, or existing "
    "character. Avoid generic glossy CGI, smooth plastic, flat sketches, and text in the image."
)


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


def _srt_seconds(timestamp: str) -> float:
    hours, minutes, seconds = timestamp.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _srt_timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def prepare_caption_srt(script: str, duration: float, subtitle_path: str = "subs_hi.srt") -> int:
    if duration <= 0:
        raise ValueError("Caption duration must be positive.")

    entries = []
    if os.path.isfile(subtitle_path):
        with open(subtitle_path, encoding="utf-8-sig") as subtitle_file:
            raw_subtitles = subtitle_file.read()
        for block in re.split(r"\r?\n\s*\r?\n", raw_subtitles.strip()):
            lines = block.splitlines()
            timing_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
            if timing_index is None:
                continue
            match = re.match(
                r"\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
                r"(\d{2}:\d{2}:\d{2}[,.]\d{3})",
                lines[timing_index],
            )
            text = re.sub(r"<[^>]+>", "", " ".join(lines[timing_index + 1 :])).strip()
            if match and text:
                entries.append(
                    (_srt_seconds(match.group(1)), _srt_seconds(match.group(2)), text)
                )

    if entries:
        phrases = []
        words = []
        phrase_start = phrase_end = 0.0
        for start, end, text in entries:
            tokens = text.split()
            if len(tokens) != 1:
                if words:
                    phrases.append((phrase_start, phrase_end, " ".join(words)))
                    words = []
                phrases.append((start, end, text))
                continue
            if not words:
                phrase_start = start
            words.extend(tokens)
            phrase_end = end
            if len(words) >= 5 or re.search(r"[.!?।,;:]$", tokens[-1]):
                phrases.append((phrase_start, phrase_end, " ".join(words)))
                words = []
        if words:
            phrases.append((phrase_start, phrase_end, " ".join(words)))
    else:
        words = script.split()
        phrases = []
        total_weight = sum(max(1, len(word)) for word in words)
        cursor = 0.0
        for start_index in range(0, len(words), 5):
            phrase_words = words[start_index : start_index + 5]
            weight = sum(max(1, len(word)) for word in phrase_words)
            end = duration if start_index + 5 >= len(words) else cursor + duration * weight / total_weight
            phrases.append((cursor, end, " ".join(phrase_words)))
            cursor = end

    valid_phrases = []
    for start, end, text in phrases:
        start = max(0.0, min(start, duration))
        end = max(start, min(end, duration))
        if end > start and text:
            valid_phrases.append((start, end, text))

    with open(subtitle_path, "w", encoding="utf-8") as subtitle_file:
        for index, (start, end, text) in enumerate(valid_phrases, start=1):
            subtitle_file.write(
                f"{index}\n{_srt_timestamp(start)} --> {_srt_timestamp(end)}\n{text}\n\n"
            )
    return len(valid_phrases)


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
    """Use Claude to repair script data and calibrate narration length."""

    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise ValueError("CLAUDE_API_KEY is required.")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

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
            f"'image_prompt' and 'motion_prompt'; non-math scenes also need Sculta and BoneDry source strings). "
            f"Preserve every existing geometry and motion source exactly. Keep all scene prompts in this consistent style: "
            f"{CLAYMATION_STYLE} Animate as expressive anime-inspired, frame-by-frame clay stop motion "
            f"with readable poses and purposeful camera movement, not smooth generic CGI. Preserve "
            f"'youtube_title', 'youtube_description', "
            f"and 'youtube_tags'.\n"
            f"Current JSON:\n{json.dumps(data, ensure_ascii=False)}\nReturn ONLY raw JSON."
        )
        res = self.client.messages.create(
            model=self.model,
            max_tokens=CLAUDE_JSON_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        calibrated = clean_json_response(anthropic_response_text(res))
        if isinstance(calibrated, dict) and isinstance(data.get("scenes"), list):
            calibrated["scenes"] = data["scenes"]
        return calibrated

    def repair_scene_sources(self, scene: dict, trace: str) -> dict:
        scene_context = {
            key: scene.get(key)
            for key in ("image_prompt", "motion_prompt", "sculta_geometry", "bonedry_motion")
            if scene.get(key) is not None
        }
        prompt = (
            "Repair this one invalid animated scene for a video engine. Submit the result using the "
            "required submit_scene tool. Preserve the scene direction while returning safe, valid "
            "Sculta-Pipe geometry and BoneDry-Pipe motion. "
            f"{SCULTA_SOURCE_RULES}\n"
            f"Scene direction and invalid source: {json.dumps(scene_context, ensure_ascii=False)}\n"
            f"Renderer validation error: {trace}"
        )
        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
            tools=[
                {
                    "name": "submit_scene",
                    "description": "Return the repaired geometry and motion source for this scene.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "sculta_geometry": {"type": "string"},
                            "bonedry_motion": {"type": "string"},
                        },
                        "required": ["sculta_geometry", "bonedry_motion"],
                        "additionalProperties": False,
                    },
                }
            ],
            tool_choice={"type": "tool", "name": "submit_scene"},
        )
        content = (
            response.get("content", [])
            if isinstance(response, dict)
            else getattr(response, "content", [])
        )
        result = next(
            (
                block.get("input") if isinstance(block, dict) else getattr(block, "input", None)
                for block in content or []
                if (
                    (block.get("type") if isinstance(block, dict) else getattr(block, "type", None))
                    == "tool_use"
                    and (
                        block.get("name")
                        if isinstance(block, dict)
                        else getattr(block, "name", None)
                    )
                    == "submit_scene"
                )
            ),
            None,
        )
        if not isinstance(result, dict) or not all(
            isinstance(result.get(key), str) and result[key].strip()
            for key in ("sculta_geometry", "bonedry_motion")
        ):
            stop_reason = (
                response.get("stop_reason")
                if isinstance(response, dict)
                else getattr(response, "stop_reason", None)
            )
            raise ValueError(
                "Claude's scene-source repair did not return valid submit_scene input "
                f"(stop_reason={stop_reason!r})."
            )
        return result

    def fix_error(self, step: str, data, trace: str, expect_json: bool = True, target_scenes: int = 11):
        print(f"[Healer] Patching failure at '{step}'...")
        format_rule = (
            f"Return ONLY valid raw JSON with keys: 'script' (165-185 words natural Hindi in Devanagari, "
            f"no emojis or markdown), 'scenes' (array of {target_scenes} objects, each with 'image_prompt' and "
            f"'motion_prompt' in English, using this visual style: {CLAYMATION_STYLE}; non-math scenes "
            f"also need 'sculta_geometry' and 'bonedry_motion' source strings), "
            f"'youtube_title' (catchy Hindi/Hinglish title under 85 chars + #Shorts), "
            f"'youtube_description' (2-line Hindi hook + 5 hashtags), and 'youtube_tags' (array of 10 strings)."
            if expect_json
            else "Return ONLY a single simplified, safe English visual prompt string with no markdown."
        )
        prompt = (
            f"Pipeline crashed at '{step}'.\nFaulty Data: {data}\nError: {trace}\n"
            f"Fix the data so the step succeeds. {format_rule}"
        )
        try:
            res = self.client.messages.create(
                model=self.model,
                max_tokens=CLAUDE_JSON_MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            text = anthropic_response_text(res)
            return clean_json_response(text) if expect_json else text
        except Exception as error:
            raise RuntimeError(
                f"Claude could not repair the failed {step} output: {error}"
            ) from error


class APISafeguardManager:
    def __init__(self):
        self.claude_key = os.getenv("CLAUDE_API_KEY", "")
        self.claude_model = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
        if not self.claude_key:
            raise ValueError("CRITICAL: CLAUDE_API_KEY is missing in .env or GitHub Secrets.")

        self.hindi_voice = os.getenv("HINDI_VOICE", "hi-IN-MadhurNeural")
        self.hindi_rate = os.getenv("HINDI_VOICE_RATE", "+10%")
        self.hindi_pitch = os.getenv("HINDI_VOICE_PITCH", "+2Hz")
        self.min_duration = float(os.getenv("MIN_VIDEO_DURATION", "57"))
        self.max_duration = float(os.getenv("MAX_VIDEO_DURATION", "64"))
        self.target_scenes = int(os.getenv("TARGET_SCENE_COUNT", "11"))

        self.healer = ClaudeHealer(self.claude_key, self.claude_model)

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
    Global topic discovery across current trends, news, and community discussion.
    """

    NICHE_ANCHOR = (
        "globally relevant, accurate, entertaining stories spanning science, space exploration, "
        "history, human behavior, technology, culture, humor, and everyday life"
    )
    SCHEDULED_FALLBACK_TOPICS = {
        "mathematics": "शून्य से भाग देने पर गणित क्यों टूट जाता है?",
        "science": "ऑक्टोपस के तीन दिल और नीला खून क्यों है?",
        "space_exploration": "अंतरिक्ष में पानी की बूँदें तैरकर विशाल गोले जैसी क्यों बन जाती हैं?",
        "social_sciences": "लोग अनजान लोगों की मदद करने का फैसला कैसे करते हैं?",
        "general_knowledge": "दुनिया के कुछ देशों में सड़क की उलटी तरफ़ क्यों चलते हैं?",
        "history": "इतिहास की सबसे अजीब और मज़ेदार गलतफहमियों में से एक कौन-सी थी?",
        "technology": "अंतरिक्ष यात्री बिना गुरुत्वाकर्षण के पानी पीते समय क्या अजीब देखते हैं?",
        "internet_culture": "इंटरनेट पर एक मामूली-सी बात रातोंरात सबको क्यों हँसा देती है?",
        "arts_and_culture": "दुनिया के अलग-अलग हिस्सों में लोग एक ही चीज़ को बिल्कुल अलग क्यों मनाते हैं?",
        "human_stories": "एक छोटी-सी मानवीय मदद ने पूरे समुदाय की कहानी कैसे बदल दी?",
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
        "space_exploration": (
            "space", "space exploration", "astronaut", "spaceflight", "space flight", "space station",
            "space mission", "rocket launch", "moon landing", "mars rover", "spacex",
            "artemis mission", "iss",
        ),
        "technology": (
            "technology", "tech", "artificial intelligence", " ai ", "robot", "robotics", "software",
            "computer", "internet", "cyber", "digital", "app", "startup", "gadget", "invention",
            "inventor", "engineering",
        ),
        "internet_culture": (
            "viral", "meme", "reddit", "youtube", "tiktok", "internet culture",
            "social media", "online trend", "streamer", "influencer", "creator",
            "funny", "hilarious", "absurd", "bizarre",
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
            "space_exploration",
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
        categories = tuple(PeakTrendCrawler.SCHEDULED_FALLBACK_TOPICS)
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
    def _fetch_google_trends(geos=("IN", "US", "GB", "CA", "AU", "JP", "DE", "BR", "MX")) -> list[dict]:
        ns = {"ht": "https://trends.google.com/trending/rss"}

        def fetch_geo(geo):
            try:
                response = requests.get(
                    "https://trends.google.com/trending/rss",
                    params={"geo": geo},
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=10,
                )
                response.raise_for_status()
                root = ET.fromstring(response.content)
                candidates = []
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
                return candidates
            except Exception as error:
                print(f"[Crawler] Google Trends ({geo}) warning: {error}")
                return []

        with ThreadPoolExecutor(max_workers=9) as executor:
            return [
                candidate
                for batch in executor.map(fetch_geo, geos)
                for candidate in batch
            ]

    @staticmethod
    def _fetch_google_news_global() -> list[dict]:
        geographies = (
            ("US", "en-US"),
            ("IN", "en-IN"),
            ("GB", "en-GB"),
            ("CA", "en-CA"),
            ("AU", "en-AU"),
            ("JP", "ja-JP"),
            ("DE", "de-DE"),
            ("BR", "pt-BR"),
            ("MX", "es-419"),
        )
        feeds = [
            (
                f"https://news.google.com/rss?hl={language}&gl={geo}&ceid={geo}:en",
                "global headlines",
                geo,
            )
            for geo, language in geographies
        ]
        searches = (
            ("space exploration OR astronaut OR NASA mission OR space station", "space_exploration", ("US", "IN", "GB")),
            ("funny history OR history meme OR bizarre historical story OR strange historical fact", "history", ("US", "IN", "GB")),
            ("weird science OR surprising discovery OR strange animal behavior", "science", ("US", "GB")),
            ("funny human interest story OR unusual people OR uplifting community story", "human_stories", ("US", "IN", "GB")),
            ("technology invention OR surprising technology story", "technology", ("US", "IN")),
            ("culture OR food OR language OR unusual tradition", "arts_and_culture", ("IN", "GB")),
        )
        for query, domain, regions in searches:
            for geo, language in geographies:
                if geo not in regions:
                    continue
                feeds.append(
                    (
                        "https://news.google.com/rss/search",
                        domain,
                        geo,
                        {"q": query, "hl": language, "gl": geo, "ceid": f"{geo}:en"},
                    )
                )

        def fetch_feed(feed):
            url, feed_domain, geo, *params = feed
            try:
                response = requests.get(
                    url,
                    params=params[0] if params else None,
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=10,
                )
                response.raise_for_status()
                root = ET.fromstring(response.content)
                items = []
                for index, item in enumerate(root.findall(".//item")[:6]):
                    title_element = item.find("title")
                    if title_element is None or not title_element.text:
                        continue
                    title = title_element.text.split(" - ")[0].strip()
                    candidate = {
                        "title": title,
                        "source": f"GoogleNews-{geo}-{feed_domain}",
                        "base_score": 65.0 - index * 4.0,
                    }
                    if feed_domain != "global headlines":
                        candidate["domain"] = feed_domain
                    items.append(candidate)
                return items
            except Exception as error:
                print(f"[Crawler] Google News ({geo}/{feed_domain}) warning: {error}")
                return []

        with ThreadPoolExecutor(max_workers=12) as executor:
            return [
                candidate
                for batch in executor.map(fetch_feed, feeds)
                for candidate in batch
            ]

    @staticmethod
    def _fetch_reddit_velocity() -> list[dict]:
        subreddits = [
            ("space", 1.3),
            ("SpaceX", 1.2),
            ("HistoryMemes", 1.35),
            ("AskHistorians", 1.3),
            ("history", 1.2),
            ("science", 1.2),
            ("todayilearned", 1.3),
            ("Damnthatsinteresting", 1.25),
            ("interestingasfuck", 1.15),
            ("funny", 1.25),
            ("Unexpected", 1.15),
            ("AskReddit", 1.1),
            ("technology", 1.1),
            ("MildlyInteresting", 1.15),
            ("MadeMeSmile", 1.1),
            ("UnresolvedMysteries", 1.1),
        ]
        now = datetime.now(timezone.utc).timestamp()
        headers = {"User-Agent": "StoryTellersVideoBot/4.0"}

        def fetch_subreddit(subreddit):
            sub, boost = subreddit
            try:
                response = requests.get(
                    f"https://www.reddit.com/r/{sub}/hot.json?limit=5",
                    headers=headers,
                    timeout=10,
                )
                response.raise_for_status()
                candidates = []
                for post in response.json()["data"]["children"]:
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
                return candidates
            except Exception as error:
                print(f"[Crawler] Reddit r/{sub} warning: {error}")
                return []

        with ThreadPoolExecutor(max_workers=12) as executor:
            return [
                candidate
                for batch in executor.map(fetch_subreddit, subreddits)
                for candidate in batch
            ]

    @staticmethod
    def get_best_viral_topic(sg: APISafeguardManager) -> str:
        print("[Crawler] Scanning global trends, news, space/history feeds, and community discussions...")
        used = PeakTrendCrawler._load_used_topics()

        raw_pool = (
            PeakTrendCrawler._fetch_google_trends()
            + PeakTrendCrawler._fetch_google_news_global()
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

        scheduled_domain = PeakTrendCrawler._scheduled_topic_domain()
        for item in top_pool:
            title = item["title"].lower()
            appeal_bonus = 0
            if any(term in title for term in ("funny", "hilarious", "absurd", "bizarre", "unexpected")):
                appeal_bonus += 18
            if any(term in title for term in ("astronaut", "space", "history", "animal", "human")):
                appeal_bonus += 8
            if item["domain"] == scheduled_domain:
                appeal_bonus += 16
            item["final_score"] = item["base_score"] + appeal_bonus

        top_pool.sort(key=lambda x: x["final_score"], reverse=True)
        shortlist = PeakTrendCrawler._diverse_shortlist(top_pool)

        shortlist_text = "\n".join(
            f"{i + 1}. [Domain: {c['domain']} | Source: {c['source']}] {c['title']}"
            for i, c in enumerate(shortlist)
        )
        selector_prompt = (
            "You are the global trend editor for an entertaining, factual short-video channel. "
            "Choose the strongest topic for a one-minute Hindi animated story from candidates gathered across "
            "multiple countries, news feeds, and online communities. Optimize for human interest and shareability: "
            "an immediately understandable curiosity gap, vivid visual potential, surprise, emotional warmth, "
            "playful humor, or a delightful real-world oddity. Give funny space exploration and amusing historical "
            "episodes a strong chance when the source supports them. Also welcome science, nature, technology, "
            "human behavior, culture, everyday mysteries, and uplifting or extraordinary human stories. "
            "Prefer a specific, timely topic with a factual payoff over generic clickbait or a topic chosen only "
            "for raw popularity. Avoid graphic tragedy, harassment, humiliation, partisan outrage, and celebrity "
            "gossip. Never invent or embellish facts; distinguish documented facts from clearly signaled comedy.\n"
            f"Scheduled topic preference (a preference, not a restriction): {scheduled_domain or 'none'}.\n"
            f"Topics:\n{shortlist_text}\n"
            'Return ONLY raw JSON: {"chosen_index": 1, "viral_hindi_angle": "short, factual, highly engaging Hindi story angle"}'
        )

        chosen_title = shortlist[0]["title"]
        chosen_angle = chosen_title
        try:
            client = anthropic.Anthropic(api_key=sg.claude_key)
            res = client.messages.create(
                model=sg.claude_model,
                max_tokens=CLAUDE_SELECTOR_MAX_TOKENS,
                messages=[{"role": "user", "content": selector_prompt}],
            )
            picked = clean_json_response(anthropic_response_text(res))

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
You are the Hindi story writer for Story Tellers, a global channel sharing entertaining, factual stories about science, space exploration, history, technology, nature, culture, humor, and human experience.
Create an original, highly engaging, suspenseful, fast-paced 1-MINUTE Hindi voiceover script + {n_scenes} animated action scenes for:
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
9. Human appeal: Make the story accessible to a curious general audience. When the verified topic allows it, use light observational humor, an unexpected human detail, a playful contrast, or an uplifting moment; never force jokes into tragedy or misrepresent real people.

STRICT RULES FOR THE {n_scenes} SCENES (ALL IN ENGLISH):
Each scene object MUST have:
- "image_prompt": {CLAYMATION_STYLE} Depict the exact story beat with a strong focal subject, readable foreground and background, and a distinct composition. Scene 1 is the opening frame: show the hook instantly with a striking expression or scale; no establishing shot or title card.
- "motion_prompt": Animate the exact story beat as expressive anime-inspired claymation, using deliberate frame-by-frame poses, readable silhouettes, small anticipation and follow-through, handmade environmental movement, and one purposeful camera move. Use visual comedy only when it fits the factual story. No frozen subjects, slideshow motion, sudden cuts, morphing, or smooth generic CGI.
- "sculta_geometry" and "bonedry_motion": Required for every non-math scene; use these exact engine source formats and safety rules: {SCULTA_SOURCE_RULES}
- "math_formula" (optional): a concise LaTeX expression for a scene that explains a mathematical or scientific relationship. Use only basic operators and allow-listed commands such as \\frac, \\sqrt, \\pi, \\theta, \\Delta, \\times, and \\cdot. Omit it for other scenes.
Scenes must follow the script in order, change the composition or reveal new visual information at each beat, and communicate the hook, clues, escalation, and payoff. Keep characters consistent when present; do not add text, captions, logos, or an unsupported protagonist.

YOUTUBE METADATA RULES:
- "youtube_title": Specific, compelling Hindi/Hinglish curiosity-gap title under 85 characters ending with #Shorts; accurate to the story, with no misleading claim.
- "youtube_description": One concise Hindi hook that tells viewers what question the Short answers, followed by #Shorts and 2-3 topic-relevant hashtags.
- "youtube_tags": Array of 10 relevant Hindi and English search terms about this story; avoid unrelated trend tags.

Return ONLY raw JSON with keys:
"script", "scenes", "youtube_title", "youtube_description", "youtube_tags"
"""
        print(f"[Tier 1] {self.sg.claude_model} crafting 1-min Hindi script ({n_scenes} scenes)...")
        res = self.claude.messages.create(
            model=self.sg.claude_model,
            max_tokens=CLAUDE_JSON_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        return clean_json_response(anthropic_response_text(res))

    def enrich_cinematics(self, data: dict, context=None) -> dict:
        payload_data = context if isinstance(context, dict) else data
        n_scenes = self.sg.target_scenes
        print("[Tier 2] Claude refining the Hindi hook and 3D scene prompts...")
        system_prompt = (
            "You are a suspense-story editor and anime-inspired claymation director polishing a Hindi YouTube Short drafted by Claude. "
            "Preserve the core premise, factual anchors, real people or subjects, and causal plot. Make the first 2 seconds gripping, "
            "start on the most intriguing supported detail, and build around one easy-to-follow viewer question. "
            "Plant clues before reveals and deliver a new clue or mini-payoff every 5-7 seconds; each reveal must be "
            "causal and change the viewer's understanding. Do not force fictional stakes or twists into factual topics. "
            "Remove filler and repetition; answer the central question clearly and let the final line loop into the "
            "opening naturally. Never add unsupported real-world claims or misleading clickbait. "
            "Keep the Devanagari Hindi script strictly 165-185 words, conversational, with no emojis or stage directions. "
            f"Ensure exactly {n_scenes} scenes follow the script in order, preserving character appearance when characters are present. "
            f"Preserve each scene's existing 'sculta_geometry' and 'bonedry_motion' strings exactly; do not rewrite or omit them. "
            f"If a non-math scene has no engine source, add both using these requirements: {SCULTA_SOURCE_RULES} "
            "Preserve or add a concise math_formula in scenes that explain a mathematical or scientific relationship; "
            "use only basic LaTeX operators and safe commands (frac, sqrt, pi, theta, Delta, times, cdot), without "
            "text, input, or custom LaTeX commands. Omit math_formula where it does not help explain the scene. "
            "Make scene 1 a scroll-stopping vertical opening frame that visualizes the spoken hook immediately, with a clear "
            "focal subject and no establishing shot or title card. Make each following shot reveal new story information. "
            f"Make every English image_prompt use this consistent original visual style: {CLAYMATION_STYLE} "
            "Keep each beat concrete, with a strong focal subject and distinct, readable composition. "
            "Make every motion_prompt expressive anime-inspired, frame-by-frame claymation with deliberate poses, "
            "small anticipation and follow-through, moving handmade surroundings, and one purposeful camera move. "
            "Use gentle visual comedy only where it fits the facts. Avoid frozen subjects, slideshow motion, "
            "morphing, generic glossy CGI, text, captions, and logos. "
            "Sharpen the specific, accurate curiosity-gap youtube_title (under 85 characters + #Shorts), concise Hindi "
            "description, and topic-relevant tags; avoid generic or unrelated hashtags. "
            "Return ONLY raw JSON with the exact keys: 'script', 'scenes', "
            "'youtube_title', 'youtube_description', 'youtube_tags'."
        )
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
        try:
            result = clean_json_response(anthropic_response_text(response))
            if (
                isinstance(result, dict)
                and isinstance(payload_data.get("scenes"), list)
                and isinstance(result.get("scenes"), list)
            ):
                for original, refined in zip(payload_data["scenes"], result["scenes"]):
                    if not isinstance(original, dict) or not isinstance(refined, dict):
                        continue
                    for source_key in ("sculta_geometry", "bonedry_motion"):
                        if source_key in original:
                            refined[source_key] = original[source_key]
            return result
        except json.JSONDecodeError as parse_error:
            print(
                "[Tier 2] Claude returned malformed JSON; preserving the unrefined "
                f"draft instead: {parse_error}"
            )
            return payload_data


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
        context=None,
    ) -> tuple[str, str]:
        """Create a Sculta/BoneDry/Jolteon animation or a Manim equation scene."""
        scene_data = dict(scene_obj) if isinstance(scene_obj, dict) else {"image_prompt": str(scene_obj)}
        if isinstance(context, str):
            scene_data["image_prompt"] = context
            scene_data["motion_prompt"] = context
        scene_data["scene_index"] = idx

        if scene_data.get("math_formula"):
            from manim_renderer import render_formula_scene

            math_video = render_formula_scene(
                scene_data["math_formula"],
                f"scene_{idx}.mp4",
            )
            return ("video", math_video)

        from sculta_renderer import render_sculta_scene

        video_path = render_sculta_scene(scene_data, f"scene_{idx}.mp4", duration=5)
        clip = VideoFileClip(video_path)
        try:
            validate_video_clip(clip)
        finally:
            clip.close()
        return ("video", video_path)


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
    def _burn_subtitles(video_path: str, subtitle_path: str):
        if not os.path.isfile(subtitle_path) or os.path.getsize(subtitle_path) == 0:
            return
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required to burn Hindi captions into the video.")

        escaped_path = os.path.abspath(subtitle_path).replace("\\", "/")
        escaped_path = escaped_path.replace(":", "\\:").replace("'", "\\'")
        style = (
            "FontName=Noto Sans Devanagari,FontSize=48,PrimaryColour=&H00FFFFFF&,"
            "OutlineColour=&H80070B17&,BackColour=&HA0070B17&,BorderStyle=3,"
            "Outline=7,Shadow=0,Alignment=2,MarginL=90,MarginR=90,MarginV=260,WrapStyle=2"
        )
        subtitle_filter = f"subtitles=filename='{escaped_path}':force_style='{style}'"
        temporary_path = f"{video_path}.captioned.mp4"
        try:
            result = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    video_path,
                    "-vf",
                    subtitle_filter,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    temporary_path,
                ],
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if result.returncode:
                detail = (result.stderr or result.stdout or "No FFmpeg output")[-4000:]
                raise RuntimeError(f"Unable to burn Hindi captions into the video: {detail}")
            if not os.path.isfile(temporary_path) or os.path.getsize(temporary_path) < 1000:
                raise RuntimeError("FFmpeg completed without producing the captioned video.")
            os.replace(temporary_path, video_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    @staticmethod
    def render(
        audio_path: str,
        scene_assets: list[tuple[str, str]],
        music_path: str | None = None,
        output_path: str = "final_hindi_short.mp4",
        subtitle_path: str | None = None,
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
        if subtitle_path:
            Assembler._burn_subtitles(output_path, subtitle_path)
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
        description="Hindi educational Shorts engine with Claude, Sculta, BoneDry, Jolteon, Manim, and LaTeX"
    )
    parser.add_argument("-p", "--prompt", type=str, default=None, help="Manual topic override")
    parser.add_argument("--list-models", action="store_true", help="Print configured generation tools and exit")
    args = parser.parse_args()

    sg = APISafeguardManager()

    if args.list_models:
        print(json.dumps(
            {
                "script_generation": f"Claude ({sg.claude_model})",
                "3d_animation": "Sculta + BoneDry + Jolteon anime claymation",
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

    # 3. Validate generated DSL before narration or native rendering.
    from sculta_renderer import SceneSourceValidationError, validate_scene_sources

    scenes = enriched.get("scenes", [])
    if not isinstance(scenes, list) or len(scenes) != sg.target_scenes:
        scene_count = len(scenes) if isinstance(scenes, list) else "an invalid number of"
        raise RuntimeError(
            f"Claude returned {scene_count} scenes; expected exactly {sg.target_scenes}."
        )
    for scene_index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise RuntimeError(f"Claude returned a non-object scene at index {scene_index}.")
        if scene.get("math_formula"):
            continue
        try:
            validate_scene_sources(scene)
        except SceneSourceValidationError as error:
            print(f"[Scene {scene_index}] Repairing invalid Sculta/BoneDry source: {error}")
            repaired = sg.healer.repair_scene_sources(scene, str(error))
            scene.update(repaired)
            try:
                validate_scene_sources(scene)
            except SceneSourceValidationError as second_error:
                raise RuntimeError(
                    f"Claude's repaired source for scene {scene_index} is still invalid: "
                    f"{second_error}"
                ) from second_error

    # 4. Synthesize Hindi Voiceover + Calibrate to ~1 Minute (57–64s)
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

    # 5. Save YouTube Metadata for youtube_uploader.py
    save_youtube_metadata(enriched, topic)
    caption_count = prepare_caption_srt(enriched["script"], dur)
    print(f"[Captions] Prepared {caption_count} word-timed Hindi caption beats.")

    # 6. Render every visual scene with Sculta/BoneDry/Jolteon or Manim.
    assets = []
    for i, scene_obj in enumerate(scenes):
        asset = MediaEngine.generate_animated_scene(
            scene_obj,
            idx=i + 1,
        )
        assets.append(asset)

    # 7. Assemble Exact 1-Minute 1080x1920 Moving Short
    if assets:
        Assembler.render(
            audio_file,
            assets,
            output_path="final_hindi_short.mp4",
            subtitle_path="subs_hi.srt",
        )


if __name__ == "__main__":
    asyncio.run(main())