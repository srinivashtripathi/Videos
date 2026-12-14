# Twice-daily YouTube Shorts

The GitHub Actions workflow runs every day at **08:00 and 20:00 UTC** (13:30 and 01:30 India Standard Time). It scans Google Trends across India, the US, UK, Canada, Australia, Japan, Germany, Brazil, and Mexico; international Google News RSS feeds; and Reddit communities spanning space, science, history, humor, technology, and human-interest stories. Claude ranks fresh candidates for accurate, broad-audience appeal, including funny space-exploration and historical stories when supported by the sources. Scheduled subject rotations are preferences rather than hard filters, so timely stories from other areas remain eligible.

Claude Sonnet 5.5 is prompted for **anime-inspired claymation**: expressive anime silhouettes and framing combined with hand-sculpted clay surfaces and frame-by-frame movement. Blender's **EEVEE PBR** renderer gives the existing procedural 3D props matte, subtly irregular clay-like surfaces and warm studio lighting. It renders 12-fps stop-motion frames at 720x1280 with CPU-friendly sampling, then FFmpeg doubles them to 24 fps; if headless EEVEE fails, the renderer retries with **Cycles CPU**. Mathematical scenes use a fixed Manim + LaTeX renderer. Hindi narration captions are burned into the final video by FFmpeg/libass using Noto Sans Devanagari. Generated scene clips are validated for portrait dimensions and visible motion before assembly. The completed MP4 is retained as a workflow artifact.

Important limitation: the renderer still maps prompts to a small set of procedural science/history shapes; it does not turn shot descriptions into bespoke characters, props, or sets. These changes add a consistent clay-like look and stepped movement, not the detail of a professionally modeled claymation or anime production. No external image/video-generation API or character-asset library is configured, so genuinely story-specific animated characters require adding such a source.

The GitHub runner installs Mesa's software OpenGL/EGL libraries for headless EEVEE. The HDRI is fetched from Poly Haven at render time and checksum-verified; if that download is unavailable, the renderer logs a warning and continues with the local three-point lighting setup.

Renderer research: [Blender EEVEE](https://docs.blender.org/manual/en/latest/render/eevee/index.html) is Blender's real-time PBR final-render engine; [Cycles](https://docs.blender.org/manual/en/latest/render/cycles/index.html) is its physically based path tracer. [Poly Haven's assets are CC0](https://polyhaven.com/license). [Remotion Three](https://www.remotion.dev/docs/three) integrates React Three Fiber into frame-based video rendering, while [HyperFrames](https://github.com/heygen-com/hyperframes) focuses on HTML/CSS/JavaScript composition and video editing; neither replaces Blender as the scene-based 3D renderer used here.

Topic ranking and story structure are designed to improve relevance, retention, and shareability; no automated system can guarantee that a video will go viral. The script generator is instructed to keep jokes grounded, avoid misleading clickbait, and distinguish verified facts from dramatization.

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

Formula scenes use a fixed Manim template and `MathTex`; model-provided LaTeX commands are allow-listed, and model-generated Python is never executed. Blender uses EEVEE with Mesa software rendering on the GitHub Actions runner, so the video path does not require a GPU. If Blender is not on `PATH`, set `BLENDER_EXECUTABLE` to its executable path.

## YouTube OAuth setup

Enable **YouTube Data API v3** in Google Cloud, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as the git-ignored `client_secret.json`, install `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token and matching client credentials as the GitHub secrets above. The workflow publishes each upload publicly. Use a manual workflow run with a custom topic to test; public uploads are visible to everyone. GitHub Actions may delay or skip scheduled events during platform incidents, and external API/quota failures cannot be eliminated by repository code.
