"""OpenAI-compatible Qwen and Kimi text generation for both video pipelines."""

from dataclasses import dataclass, field
import json
import os
import re
import time

import requests


NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DASHSCOPE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"


class ModelError(RuntimeError):
    """A provider could not return a complete text response."""

    def __init__(self, message, *, response=None, retryable=False):
        super().__init__(message)
        self.response = response
        self.retryable = retryable


class TruncatedModelError(ModelError):
    """A provider confirmed that its output reached the token limit."""


def read_kimi_stream(response, label, max_tokens, deadline, on_fragment=None):
    content = []
    finish_reason = None
    done = False
    size = 0
    event = []

    def consume(lines):
        nonlocal finish_reason, done, size
        data = "\n".join(lines)
        if data == "[DONE]":
            done = True
            return
        try:
            body = json.loads(data)
            if body.get("error"):
                raise ModelError(f"{label}: stream reported an error")
            choices = body["choices"]
            if not choices:
                return
            choice = choices[0]
            fragment = choice.get("delta", {}).get("content")
            if fragment is not None:
                if not isinstance(fragment, str):
                    raise ValueError("invalid content")
                size += len(fragment)
                if size > 8_000_000:
                    raise ModelError(f"{label}: streamed response exceeded size limit")
                content.append(fragment)
                if on_fragment is not None:
                    on_fragment(fragment)
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelError(f"{label}: malformed stream event") from None

    for line in response.iter_lines(decode_unicode=False):
        if time.monotonic() > deadline:
            raise ModelError(f"{label}: stream exceeded time limit", retryable=True)
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if not line:
            if event:
                consume(event)
                event = []
            if done:
                break
        elif line.startswith("data:"):
            event.append(line[5:].lstrip(" "))
    if event and not done:
        consume(event)
    if finish_reason in ("length", "max_tokens"):
        raise TruncatedModelError(f"{label}: truncated at {max_tokens} tokens", retryable=True)
    if not done or finish_reason != "stop":
        raise ModelError(f"{label}: incomplete stream")
    result = "".join(content).strip()
    if not result:
        raise ModelError(f"{label}: missing text")
    return result


@dataclass(frozen=True)
class TextModel:
    name: str
    url: str
    model: str
    key: str = field(repr=False)

    def complete(self, prompt, max_tokens, *, on_fragment=None):
        streaming = self.name == "Kimi" and self.url == NVIDIA_URL
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": streaming,
        }
        if self.url == DASHSCOPE_URL:
            payload.update(enable_thinking=False, max_tokens=min(max_tokens, 32768))
        elif self.name == "Qwen":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif "kimi-k3" in self.model:
            payload["reasoning_effort"] = "low"
        if self.model == "moonshotai/kimi-k2.5":
            payload["max_tokens"] = min(max_tokens, 32768)

        label = f"{self.name} ({self.model})"
        print(f"[Text] Requesting {label}", flush=True)
        deadline = time.monotonic() + 540
        try:
            response = requests.post(
                self.url, headers={"Authorization": f"Bearer {self.key}", "Accept": "application/json"},
                json=payload, timeout=(15, 240), allow_redirects=False, stream=streaming,
            )
            if response.status_code != 200:
                if streaming:
                    response.close()
                raise ModelError(
                    f"{label}: HTTP {response.status_code}", response=response,
                    retryable=response.status_code == 429 or 500 <= response.status_code < 600,
                )
            if streaming:
                try:
                    return read_kimi_stream(response, label, payload["max_tokens"], deadline, on_fragment)
                finally:
                    response.close()
        except requests.RequestException as error:
            raise ModelError(
                f"{label}: {type(error).__name__}",
                retryable=isinstance(error, (requests.Timeout, requests.ConnectionError)),
            ) from None
        try:
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") in ("length", "max_tokens"):
                raise TruncatedModelError(f"{label}: truncated at {payload['max_tokens']} tokens", retryable=True)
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
    kimi_key = os.getenv("KIMI_API_KEY", "").strip()
    key = kimi_key if kimi_key.startswith("nvapi-") else os.getenv("NVIDIA_API_KEY", "").strip()
    if not key:
        if kimi_key:
            raise RuntimeError("KIMI_API_KEY must be an NVIDIA NIM key; set NVIDIA_API_KEY instead.")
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
