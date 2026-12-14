# Twice-daily YouTube Shorts

The GitHub Actions workflow runs every day at **08:00 and 20:00 UTC** (13:30 and 01:30 India Standard Time). It generates a factual, suspenseful Hindi Short about mathematics, science, social science, general knowledge, or history, then uploads it to YouTube as **public**.

Claude Sonnet 5.5 creates and refines the script and scene directions. Blender renders procedural 3D motion graphics locally on the GitHub Actions runner; shot-specific compositions, camera moves, and deterministic scene variations keep consecutive visuals from repeating. Mathematical scenes use a fixed Manim + LaTeX renderer. No image- or video-generation API is used. Hindi narration captions are grouped into short timed phrases and burned into the final video by FFmpeg/libass using Noto Sans Devanagari. Generated scene clips are validated for portrait dimensions and visible motion before assembly. The completed MP4 is retained as a workflow artifact.

## Required GitHub Actions secrets

Add these under **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `CLAUDE_API_KEY` | Claude API key for topic selection, scripts, and scene directions |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching Google OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | OAuth refresh token with the `youtube.upload` scope |

No NVIDIA, Kimi, FLUX, Wan, fal.ai, or ComfyUI secrets or variables are required. The workflow also uses public Google Trends, Google News, and Reddit feeds for topic discovery, and Edge TTS for Hindi narration.

## Local rendering

Install Blender, FFmpeg with its libass subtitle filter, Noto Sans Devanagari fonts, the packages in `requirements.txt`, and the Manim/LaTeX system dependencies listed in `.github/workflows/autopilot.yml`. Set `CLAUDE_API_KEY` in the environment (or a local `.env` file), then run:

```shell
python engine.py --prompt "A surprising scientific fact"
```

Formula scenes use a fixed Manim template and `MathTex`; model-provided LaTeX commands are allow-listed, and model-generated Python is never executed. Blender uses its Workbench renderer, so the video path does not require a GPU. If Blender is not on `PATH`, set `BLENDER_EXECUTABLE` to its executable path.

## YouTube OAuth setup

Enable **YouTube Data API v3** in Google Cloud, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as the git-ignored `client_secret.json`, install `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token and matching client credentials as the GitHub secrets above. The workflow publishes each upload publicly. Use a manual workflow run with a custom topic to test; public uploads are visible to everyone. GitHub Actions may delay or skip scheduled events during platform incidents, and external API/quota failures cannot be eliminated by repository code.
