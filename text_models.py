"""OpenAI-compatible Qwen and Kimi text generation for both video pipelines."""

from dataclasses import dataclass, field
import os
import re

import requests


NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MOONSHOT_URL = "https://api.moonshot.ai/v1/chat/completions"
DASHSCOPE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"


class ModelError(RuntimeError):
    """A provider could not return a complete text response."""


@dataclass(frozen=True)
class TextModel:
    name: str
    url: str
    model: str
    key: str = field(repr=False)

    def complete(self, prompt, max_tokens):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self.url == DASHSCOPE_URL:
            payload.update(enable_thinking=False, max_tokens=min(max_tokens, 32768))
        elif self.name == "Qwen":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif "kimi-k3" in self.model:
            payload["reasoning_effort"] = "low"

        label = f"{self.name} ({self.model})"
        print(f"[Text] Requesting {label}", flush=True)
        try:
            response = requests.post(
                self.url, headers={"Authorization": f"Bearer {self.key}", "Accept": "application/json"},
                json=payload, timeout=(15, 240), allow_redirects=False,
            )
        except requests.RequestException as error:
            raise ModelError(f"{label}: {type(error).__name__}") from None
        if response.status_code != 200:
            raise ModelError(f"{label}: HTTP {response.status_code}")
        try:
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") in ("length", "max_tokens"):
                raise ModelError(f"{label}: truncated at {payload['max_tokens']} tokens")
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelError(f"{label}: malformed chat completion") from None
        if not isinstance(content, str) or not content.strip():
            raise ModelError(f"{label}: missing text")
        return content.strip()


def qwen_model():
    key = os.getenv("QWEN_API_KEY", "").strip()
    if not key:
        return None
    model = os.getenv("QWEN_MODEL", "").strip()
    if key.startswith("nvapi-"):
        return TextModel("Qwen", NVIDIA_URL, model or "qwen/qwen4-35b-a3b", key)
    return TextModel("Qwen", DASHSCOPE_URL, model or "qwen-plus", key)


def kimi_model():
    key = os.getenv("KIMI_API_KEY", "").strip()
    if key and not key.startswith("nvapi-"):
        return TextModel("Kimi", MOONSHOT_URL, os.getenv("KIMI_MODEL") or "kimi-k3", key)
    key = key or os.getenv("NVIDIA_API_KEY", "").strip()
    if key:
        return TextModel("Kimi", NVIDIA_URL, os.getenv("NVIDIA_MODEL") or "moonshotai/kimi-k3.1-pro", key)
    return None


def configured_models():
    models = [model for model in (kimi_model(), qwen_model()) if model]
    if not models:
        raise RuntimeError("Set QWEN_API_KEY, KIMI_API_KEY or NVIDIA_API_KEY for text generation.")
    return models


def check_qwen():
    model = qwen_model()
    if not model:
        raise RuntimeError("QWEN_API_KEY is required for this check.")
    result = model.complete(
        "Write one original sentence in Hindi (Devanagari) about two children sharing seeds. "
        "Return only the sentence.", 512,
    )
    if not re.search(r"[\u0900-\u097f]", result):
        raise ModelError("Qwen did not return Hindi text.")
    print(f"Qwen check passed: {model.model} returned Hindi text.")
