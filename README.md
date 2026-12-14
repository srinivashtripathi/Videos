# Twice-daily YouTube Shorts

The GitHub Actions workflow runs at **08:00 and 20:00 UTC** daily (13:30 and 01:30 India Standard Time). It generates a factual, suspenseful Hindi Short about mathematics, science, social science, general knowledge, or history and uploads it publicly to YouTube.

The generation pipeline uses Claude Sonnet 5.5 for the Hindi script, NVIDIA Build's Moonshot Kimi model for story refinement, and NVIDIA FLUX.3 for vertical keyframes. Formula-based scenes use Manim and LaTeX. For AI motion, the hybrid profile prioritizes fal.ai Wan 3.0 image-to-video at 1080p, falls back to ComfyUI/LTX, and uses animated keyframes when neither provider is configured or available. It tries AI motion for the first four scene slots; `full-video` requires a working motion provider for every non-math scene, while `budget` uses keyframes and camera motion. The rendered MP4 is retained as a workflow artifact.

## Required repository secrets

Add these under **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `CLAUDE_API_KEY` | Claude API key for the Hindi script |
| `NVIDIA_API_KEY` | NVIDIA Build API key for Moonshot Kimi and FLUX.3 |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching Google OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | OAuth refresh token with `youtube.upload` scope |

Optional motion provider secrets:

| Secret | Purpose |
| --- | --- |
| `COMFYUI_BASE_URL` | HTTPS URL of a ComfyUI server with an LTX image-to-video workflow |
| `COMFYUI_API_KEY` | Optional bearer token for the ComfyUI endpoint |
| `FAL_KEY` | fal.ai API key for hosted Wan 3.0 image-to-video; required to enable hosted AI motion |

`NVIDIA_API_KEY` and `FAL_KEY` are separate credentials: NVIDIA Build does not provide the Wan video endpoint used here. Wan 3.0 calls are billed by fal.ai; the scheduled hybrid profile may generate up to four AI-motion clips per video (up to eight per day). Check current fal.ai model pricing and usage limits before adding `FAL_KEY`. NVIDIA settings can be overridden with repository variables: `NVIDIA_TEXT_MODELS` (default `moonshotai/kimi-k2.6,moonshotai/kimi-k2.5`; Kimi 2.5 is tried if 2.6 is unavailable), `NVIDIA_CHAT_BASE_URL` (default `https://integrate.api.nvidia.com/v1`), and `NVIDIA_IMAGE_ENDPOINT` (default `https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.3-image-klein`). Keep API keys in GitHub Secrets, never in the repository.

The current NVIDIA NIM catalog documents Moonshot Kimi and FLUX.3 image generation but does not list a Wan video-generation endpoint. Wan 3.0 is supported through fal.ai's hosted API; NVIDIA image/text access alone does not provide Wan motion generation. See [fal.ai's Wan 3.0 image-to-video API](https://fal.ai/models/alibaba/wan-3.0/image-to-video/api) and [NVIDIA's visual model catalog](https://docs.api.nvidia.com/nim/reference/visual-models-apis) for current model behavior and terms. Model access, availability, usage limits, and license requirements depend on the provider.

## Manim and LaTeX math scenes

Claude may attach a concise LaTeX equation to scenes that explain a mathematical or scientific relationship. The renderer uses a fixed Manim template and `MathTex` to animate the formula. It does **not** execute model-written Python; LaTeX commands are restricted to an allow-list before rendering. GitHub Actions installs Manim's Cairo/Pango and TeX dependencies. Scenes without equations continue through the NVIDIA visual path.

## ComfyUI + LTX

The GitHub Actions runner has no GPU, so ComfyUI must run on a separate GPU host reachable over HTTPS. Create and test an image-to-video workflow with a `LoadImage` node and video-save node, then export **Save (API Format)** as `comfyui_ltx_api_workflow.json`. In the graph, set the positive text-encode node's `text` input to `{{PROMPT}}` and the `LoadImage` node's `image` input to `{{IMAGE}}`. You may set the repository variable `COMFYUI_WORKFLOW_PATH` to another repository-relative path. Keep the service private behind HTTPS and authentication; do not expose an unauthenticated ComfyUI port publicly. LTX checkpoints can require substantial GPU memory/storage, and model weights may have separate license terms.

## YouTube OAuth setup

Enable **YouTube Data API v3** in Google Cloud, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as the git-ignored `client_secret.json`, install `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token and matching client credentials as the GitHub secrets above. OAuth consent-screen testing mode can cause refresh tokens to expire; configure the consent screen for ongoing automation.

## Testing and reliability

Start a manual test from **Actions → Twice-daily YouTube Shorts → Run workflow** and provide a custom topic. `hybrid` is the resilient profile; choose `full-video` only when a funded motion provider is available. After deploying this workflow, remove the now-unused `POLLINATIONS_API_KEY` Actions secret. GitHub Actions may delay or skip scheduled events during platform incidents, and external API/quota failures cannot be eliminated by repository code. To change visibility, use YouTube Studio; the workflow only handles newly generated uploads.
