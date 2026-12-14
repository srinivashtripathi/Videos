# Twice-daily YouTube Shorts

The GitHub Actions workflow runs at **08:00 and 20:00 UTC** daily (13:30 and 01:30 India Standard Time). It generates a factual, suspenseful Hindi Short about mathematics, science, social science, general knowledge, or history and uploads it privately to YouTube for review.

The generation pipeline uses Claude Sonnet 5.5 for Hindi script generation, Kimi's official API for script refinement and scene direction, Black Forest Labs FLUX.2 Pro Preview for vertical keyframes, and Alibaba Model Studio Wan 2.6 image-to-video for cinematic motion. Formula-based scenes use Manim and LaTeX. The scheduled workflow defaults to `full-video`: every non-math scene must have validated AI-generated motion or the run fails rather than silently substituting a still image. Configured fal.ai or ComfyUI/LTX providers may be used as fallbacks. Generated video audio is discarded during assembly so it cannot conflict with Hindi narration; only the narration and optional music are included. The rendered MP4 is retained as a workflow artifact.

## Required repository secrets

Add these under **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `CLAUDE_API_KEY` | Claude API key for the Hindi script |
| `KIMI_API_KEY` | Moonshot API key for Kimi text refinement |
| `FLUX_API_KEY` | Black Forest Labs API key for FLUX.2 Pro Preview keyframes |
| `WAN_API_KEY` | Alibaba Model Studio API key for Wan 2.6 image-to-video |
| `NVIDIA_API_KEY` | Optional fallback for Kimi text or FLUX image generation |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching Google OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | OAuth refresh token with `youtube.upload` scope |

Optional motion fallback secrets:

| Secret | Purpose |
| --- | --- |
| `COMFYUI_BASE_URL` | HTTPS URL of a ComfyUI server with an LTX image-to-video workflow |
| `COMFYUI_API_KEY` | Optional bearer token for the ComfyUI endpoint |
| `FAL_KEY` | fal.ai API key for hosted Wan image-to-video fallback |

Kimi, FLUX, and Wan credentials are provider-specific and cannot be substituted for one another. The Wan key must be issued for the selected Alibaba Model Studio region; the default endpoint is Singapore (`https://dashscope-intl.aliyuncs.com`). Set the `WAN_API_BASE_URL` repository variable if your key is provisioned for a different region. Wan generates 1080P, five-second clips by default; eleven scenes can incur meaningful per-run costs, so check provider pricing and quotas. Useful repository variables include `KIMI_MODEL` (default `kimi-k3.1-pro`), `KIMI_API_BASE_URL` (default `https://api.moonshot.ai/v1`), `FLUX_MODEL` (default `flux-2-pro-preview`), `FLUX_API_BASE_URL` (default `https://api.bfl.ai/v1`), `WAN_MODEL` (default `wan2.6-i2v`), `WAN_API_BASE_URL`, `WAN_TIMEOUT_SECONDS` (default `1200`), and `WAN_POLL_INTERVAL` (default `15`). Keep API keys in GitHub Secrets, never in the repository.

The workflow uses each provider's direct API rather than assuming NVIDIA Build credentials grant access to Kimi, FLUX, or Wan. Check the current [Kimi API docs](https://platform.moonshot.ai/docs), [Black Forest Labs API docs](https://docs.bfl.ai/), and [Alibaba Cloud Model Studio docs](https://www.alibabacloud.com/help/en/model-studio/) for model availability, pricing, regional access, and license terms.

## Manim and LaTeX math scenes

Claude may attach a concise LaTeX equation to scenes that explain a mathematical or scientific relationship. The renderer uses a fixed Manim template and `MathTex` to animate the formula. It does **not** execute model-written Python; LaTeX commands are restricted to an allow-list before rendering. GitHub Actions installs Manim's Cairo/Pango and TeX dependencies. Scenes without equations continue through the FLUX visual path.

## ComfyUI + LTX

The GitHub Actions runner has no GPU, so ComfyUI must run on a separate GPU host reachable over HTTPS. Create and test an image-to-video workflow with a `LoadImage` node and video-save node, then export **Save (API Format)** as `comfyui_ltx_api_workflow.json`. In the graph, set the positive text-encode node's `text` input to `{{PROMPT}}` and the `LoadImage` node's `image` input to `{{IMAGE}}`. You may set the repository variable `COMFYUI_WORKFLOW_PATH` to another repository-relative path. Keep the service private behind HTTPS and authentication; do not expose an unauthenticated ComfyUI port publicly. LTX checkpoints can require substantial GPU memory/storage, and model weights may have separate license terms.

## YouTube OAuth setup

Enable **YouTube Data API v3** in Google Cloud, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as the git-ignored `client_secret.json`, install `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token and matching client credentials as the GitHub secrets above. OAuth consent-screen testing mode can cause refresh tokens to expire; configure the consent screen for ongoing automation.

## Testing and reliability

Start a manual test from **Actions → Twice-daily YouTube Shorts → Run workflow** and provide a custom topic. `full-video` is the default and requires Wan, fal.ai, or ComfyUI/LTX to return a valid moving clip for every non-math scene. `hybrid` limits AI motion to the first four scenes; `budget` uses animated keyframes. GitHub Actions may delay or skip scheduled events during platform incidents, and external API/quota failures cannot be eliminated by repository code. To change visibility, use YouTube Studio; the workflow only handles newly generated uploads.
