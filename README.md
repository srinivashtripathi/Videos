# Local Stickman Comedy Shorts

Generates two-person 2D vector comedy Shorts entirely with local script inference, dual-voice speech synthesis, SVG/Chromium rendering, and FFmpeg. No external AI API, GPU, Blender, Manim, Three.js, Kaggle, or Vast.ai is used.

## Pipeline

1. `scripts/local_llm.py` downloads and caches a quantized Qwen3 GGUF, then generates a dialogue and YouTube metadata on CPU through `llama-cpp-python`.
2. `scripts/build_comic_short.py` synthesizes left/right voices with `edge-tts`, computes PCM lip-sync amplitudes, and creates chunked captions and `subs.srt`.
3. `engines/comic_dialogue_renderer.py` renders 1080×1920 SVG scenes at 30 FPS using Playwright/Chromium and FFmpeg.
4. `youtube_uploader.py` uploads the video with its title, description, and tags, requests **public** visibility, and attempts to attach the SRT as native captions.

Generated `video_meta.json`, `subs.srt`, and `final_short.mp4` are local artifacts and are not committed. A topic is added to `used_topics.json` after rendering; the scheduled workflow commits it only after a successful public upload.

## Local setup

Requires Python 3.11+, FFmpeg on `PATH`, and enough RAM/disk for the selected model. Edge TTS and Hugging Face model downloads require internet access; script inference itself is local.

```powershell
python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python -m pip install -r requirements.txt
python -m playwright install chromium
python scripts/build_comic_short.py --lang hi --theme red_car_sunset --llm-preset 4b
```

Use `--llm-preset 1.7b` for lower-memory machines. Set `LOCAL_LLM_PATH` to use an existing GGUF instead of downloading one. `--script-json path/to/plan.json` bypasses the LLM for a hand-written storyboard and does not update `used_topics.json`. `--no-captions` disables burned-in captions but still writes the SRT.

Models:

| Preset | Model | Approximate download |
| --- | --- | --- |
| `4b` (default) | `unsloth/Qwen3-4B-Instruct-2507-GGUF` / `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | 2.5 GB |
| `1.7b` | `bartowski/Qwen_Qwen3-1.7B-GGUF` / `Qwen_Qwen3-1.7B-Q4_K_M.gguf` | 1.1 GB |

GGUF models are cached in the Hugging Face cache and ignored by Git. Do not commit them.

## Automatic public YouTube publishing

`.github/workflows/daily_comic_shorts.yml` runs at **10:00 AM and 7:00 PM IST** and supports manual dispatch. It always requests `privacyStatus: public`, verifies the returned visibility, then commits the used topic. It does not publish if rendering fails, authorization fails, or YouTube returns a different visibility.

Add these GitHub Actions secrets:

- `YOUTUBE_CLIENT_ID`
- `YOUTUBE_CLIENT_SECRET`
- `YOUTUBE_REFRESH_TOKEN`

To authorize locally, put the OAuth desktop client's `client_secret.json` in the repository root (it is ignored) and run `python get_refresh_token.py`. Store the resulting token in GitHub Secrets. Native `captions.insert` requires `https://www.googleapis.com/auth/youtube.force-ssl`; without it, the video still publishes publicly with burned-in captions and the workflow reports that native CC upload was skipped.

Unaudited Google Cloud API projects created after July 28, 2020 may have uploads forced to private by YouTube. The uploader detects this and fails rather than reporting a public success. Complete YouTube's API audit if needed. YouTube classifies eligible vertical uploads up to three minutes long as Shorts.

To make an existing unlisted upload public without uploading a duplicate:

```powershell
python youtube_uploader.py --publish-video-id VIDEO_ID
```

Upload receipts (`sha256-*.upload.json`) protect against repeating an upload after an uncertain result. Inspect a receipt and the channel before retrying.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests use mocked inference and speech synthesis. They do not download a model or upload to YouTube.
