import json
import os
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def check_gemini() -> None:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing required GitHub Actions secret: GEMINI_API_KEY.")
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not re.fullmatch(r"gemini-[a-zA-Z0-9._-]+", model):
        raise ValueError("GEMINI_MODEL must be a Gemini model ID, not a URL.")
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps({
            "contents": [{"parts": [{"text": "Reply with only the word OK."}]}],
            "generationConfig": {"maxOutputTokens": 256},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
        raise RuntimeError(
            f"Gemini generation failed: HTTP {exc.code}. {detail[:1500]}"
        ) from None

    text = "".join(
        part.get("text", "")
        for candidate in result.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
        if not part.get("thought")
    ).strip()
    if not text:
        raise RuntimeError(
            "Gemini returned no generated text. Check safety feedback, model "
            "availability and output-token limits."
        )
    print(f"Gemini text generation succeeded using {model}.")


if __name__ == "__main__":
    check_gemini()
