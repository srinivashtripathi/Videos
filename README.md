# Twice-daily YouTube Shorts

The GitHub Actions workflow runs every day at **08:00 and 20:00 UTC** (13:30 and 01:30 India Standard Time). It scans Google Trends across India, the US, UK, Canada, Australia, Japan, Germany, Brazil, and Mexico; international Google News RSS feeds; and Reddit communities spanning space, science, history, humor, technology, and human-interest stories. Claude ranks fresh candidates for accurate, broad-audience appeal, including funny space-exploration and historical stories when supported by the sources. Scheduled subject rotations are preferences rather than hard filters, so timely stories from other areas remain eligible.

Claude Sonnet 5.5 generates Hindi narration, anime-inspired claymation scene designs, and validated native scene instructions. Non-mathematical scenes use **Sculta** for geometry, **Hullyeah** for material maps and collision hulls, **BoneDry** for constrained rigid-part animation, and **Jolteon** for physically based rendering. The four public engine repositories are pinned to commit SHAs in the workflow; no Blender or Pollinations API is used. Mathematical scenes continue to use the fixed Manim + LaTeX renderer. Rendered frames are 480x854 at 12 fps and are encoded/upscaled to 720x1280 at 24 fps. Hindi narration captions are burned in with FFmpeg/libass and Noto Sans Devanagari.

The generated geometry is assembled from native 3D parts, with each part connected through BoneDry joints and Hullyeah collision hulls. Motion is driven through constrained, actuated joints; this is not a free-running gravity simulation or a full skeletal, cloth, hair, or fluid simulation, and it does not guarantee professional studio-quality animation. Claude-generated engine instructions are restricted to allow-listed geometry and motion operations and are checked before native engines run. A smoke render verifies the pinned stack before each scheduled generation.

Topic ranking and story structure are designed to improve relevance, retention, and shareability; no automated system can guarantee that a video will go viral. The script generator is instructed to keep jokes grounded, avoid misleading clickbait, and distinguish verified facts from dramatization.

## Required GitHub Actions secrets

Add these under **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `CLAUDE_API_KEY` | Claude API key for topic selection, scripts, and scene directions |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching Google OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | OAuth refresh token with the `youtube.upload` scope |

No NVIDIA, Kimi, FLUX, Wan, fal.ai, Pollinations, or ComfyUI secrets are required. The workflow also uses public Google Trends, Google News, and Reddit feeds for topic discovery, and Edge TTS for Hindi narration.

## Local generation

Install Rust stable, FFmpeg with its libass subtitle filter, Noto Sans Devanagari fonts, the Python packages in `requirements.txt`, and the Manim/LaTeX system dependencies listed in `.github/workflows/autopilot.yml`. Check out the four engine repositories at the commit SHAs shown in that workflow into a shared `.3d-stack` directory, then build `sculta-mcp`, `hullyeah-mcp`, `bonedry`, and `jolteon-mcp` in release mode. Set `STACK_REPOS` to that directory and `CLAUDE_API_KEY` in the environment (or a local `.env` file), then run:

```shell
python engine.py --prompt "A surprising scientific fact"
```

Formula scenes use a fixed Manim template and `MathTex`; model-provided LaTeX commands are allow-listed, and model-generated Python is never executed. The workflow runs `python -m unittest discover -s tests -v` and a native-engine smoke render before generating a story. Use the `smoke_test_only` manual-workflow input to test the full native stack without generating or publicly uploading a story.

## YouTube OAuth setup

Enable **YouTube Data API v3** in Google Cloud, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as the git-ignored `client_secret.json`, install `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token and matching client credentials as the GitHub secrets above. The workflow publishes each upload publicly. Use a manual workflow run with a custom topic to test; public uploads are visible to everyone. GitHub Actions may delay or skip scheduled events during platform incidents, and external API/quota failures cannot be eliminated by repository code.
