# Manual YouTube Shorts Pipeline

The GitHub Actions workflow is **manual-only** (`workflow_dispatch`); it has no cron schedule. The repository's Actions workflow was globally disabled to stop automatic runs. Do not re-enable it while the default branch still contains a scheduled trigger, or that branch's cron may resume.

The pipeline uses Claude to select or develop a topic, write the Hindi narration and storyboard, and produce YouTube metadata. It synthesizes narration with Edge TTS, renders formula scenes with Manim + LaTeX, and prepares Blender scenes for parallel rendering. Blender scene frames are split across a GitHub Actions matrix of up to 10 workers, then FFmpeg and MoviePy assemble the portrait video, burn in Hindi captions, and upload publicly to YouTube.

Blender uses its CPU-friendly **Workbench** renderer with material colors, studio lighting, shadows, cavity shading, and outlines. Frames render at 720x1280 and 12 fps, then encode to 24 fps. Each scene is retried once at reduced resolution if its full-resolution render fails. Workbench is a stylized 3D renderer, not a photorealistic path tracer. The project still uses a limited procedural scene library rather than authored character rigs or a reusable external asset library, so story-specific character animation and professional claymation quality are not guaranteed. The matrix reduces total wall-clock time but cannot guarantee that Blender, GitHub-hosted runners, third-party APIs, or YouTube will never fail.

## Required GitHub Actions secrets

Add these under **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `CLAUDE_API_KEY` | Claude topic, script, storyboard, and metadata generation |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching Google OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | OAuth refresh token with the `youtube.upload` scope |

No NVIDIA, Kimi, FLUX, Wan, fal.ai, or ComfyUI secret is used by this pipeline. Topic discovery uses public feeds; narration uses Edge TTS.

## Running the workflow

Use **Actions → Manual YouTube Shorts Pipeline → Run workflow** and optionally provide a custom topic. This workflow has no schedule and publishes generated videos publicly. GitHub Actions is currently disabled at the repository level; keep it disabled until the default branch is also free of the old scheduled trigger. Once safe, the workflow can be enabled for manual runs without adding a cron schedule.

## Local rendering

Install Blender, FFmpeg with its libass subtitle filter, Noto Sans Devanagari fonts, the Python packages in `requirements.txt`, and the Manim/LaTeX system dependencies listed in `.github/workflows/autopilot.yml`. Set `CLAUDE_API_KEY` in the environment (or a local `.env` file), then run:

```shell
python engine.py --prompt "A surprising scientific fact"
```

Formula scenes use a fixed Manim template and `MathTex`; model-provided LaTeX commands are allow-listed, and model-generated Python is never executed. If Blender is not on `PATH`, set `BLENDER_EXECUTABLE` to its executable path.

## YouTube OAuth setup

Enable **YouTube Data API v3** in Google Cloud, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as the git-ignored `client_secret.json`, install `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token and matching client credentials as the GitHub secrets above. Scheduled Actions can be delayed or skipped during platform incidents, and external API/quota failures are outside this repository's control.
