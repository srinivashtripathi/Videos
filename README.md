# Twice-daily YouTube Shorts

The GitHub Actions workflow in `.github/workflows/autopilot.yml` runs the video-generation engine at **08:00 and 20:00 UTC every day**. GitHub Actions cron schedules use UTC. Scheduled videos rotate their subject focus across **mathematics, science, social science, general knowledge, and history**, then upload to YouTube with **public** visibility. If trend feeds have no topics in the scheduled subject, the engine uses a curated evergreen question in that subject. Runs use the `full-video` profile, which requires a validated moving AI-generated clip for every scene. The rendered MP4 is also retained as a workflow artifact. When configured, a GPU-hosted ComfyUI LTX workflow is tried first, followed by fal.ai Wan2.2 and Pollinations video models. If every provider fails or returns a still/invalid clip, the run stops rather than publishing an animated-still fallback. The `hybrid` and `budget` profiles retain still-image camera-motion fallbacks for manual runs.

## Repository setup

Add these repository Actions secrets under **Settings → Secrets and variables → Actions**:

| Secret | Value |
| --- | --- |
| `POLLINATIONS_API_KEY` | API key required by the generation engine |
| `CLAUDE_API_KEY` | API key used by Claude to draft the Hindi story |
| `COMFYUI_BASE_URL` | HTTPS URL of your remotely hosted ComfyUI server (for example, your authenticated GPU endpoint) |
| `COMFYUI_API_KEY` | Optional bearer token if your ComfyUI endpoint or reverse proxy requires it |
| `FAL_KEY` | fal.ai API key for hosted Wan2.2 image-to-video generation; add this for the primary motion provider |
| `YOUTUBE_CLIENT_ID` | OAuth 2.0 client ID for a Google Cloud OAuth client |
| `YOUTUBE_CLIENT_SECRET` | Matching OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | Refresh token authorized to upload videos and change their privacy |

In Google Cloud, enable **YouTube Data API v3**, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as `client_secret.json` (it is git-ignored), install the packages from `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token as `YOUTUBE_REFRESH_TOKEN`; use the matching client ID and secret from the downloaded OAuth configuration for the other two YouTube secrets. Reauthorize and replace this secret if the token was created with only the upload scope: making existing videos public requires the `youtube.force-ssl` scope requested by `get_refresh_token.py`. Keep all credentials in GitHub Secrets, not in the repository. OAuth consent-screen testing mode can cause refresh tokens to expire; configure the consent screen appropriately for ongoing automation.

## ComfyUI + LTX video generation

The GitHub Actions runner has no GPU, so ComfyUI must run on a separate GPU host that Actions can reach over HTTPS. Install a current ComfyUI release and the LTX model/version you intend to use on that host, then create and test an **image-to-video** workflow with a `LoadImage` node and a video save node. In ComfyUI, export it using **Save (API Format)** and save the API-format node graph in the repository as `comfyui_ltx_api_workflow.json` (or set the repository variable `COMFYUI_WORKFLOW_PATH` to another repository-relative path). In the exported graph, set the positive text-encode node's `text` input to exactly `{{PROMPT}}` and the `LoadImage` node's `image` input to exactly `{{IMAGE}}`; the graph must save its generated clip as a video output.

Set `COMFYUI_BASE_URL` and, if required, `COMFYUI_API_KEY` in repository Actions secrets. The runner uploads each generated scene keyframe to ComfyUI, queues the configured workflow, polls for completion, downloads its saved video, and checks for portrait dimensions and actual frame motion. Keep the service private behind HTTPS and authentication; do not expose an unauthenticated ComfyUI port to the public internet. LTX checkpoints can require substantial GPU memory/storage, and model weights may have separate license terms. The ComfyUI backend is optional: without a base URL, generation continues through fal.ai and Pollinations.

Claude drafts the story, then Pollinations Text refines its suspense, pacing, and scene continuity; GPT-6 Luna (`openai/gpt-6-luna`) and GLM-5.3 Flash (`z-ai/glm-5.3-flash`) are preferred for that text and motion-prompt refinement. These are **text-only models**, not video generators. Actual clips are generated separately through ComfyUI with your installed LTX workflow, video-capable Pollinations models (Veo 3.1 Fast, Seedance 2.5, Wan 2.2 Fast, and LTX 2.5 Pro, subject to live catalog availability), or fal.ai's hosted Wan2.2 image-to-video endpoint. The hosted video models are paid/metered; Pollinations previously returned HTTP 402 for this repository's video requests, so ensure the Pollinations account has video-generation credits. fal.ai may incur charges; review provider pricing and configure spending limits before enabling scheduled runs. Add `FAL_KEY` under **Settings → Secrets and variables → Actions** to enable fal.ai. The workflow can fall back between providers, but a full-video run fails safely if none returns validated motion. Without a working, funded video API, generation fails and no YouTube upload is attempted.

The story brief is tuned for retention: an immediate visual hook, one clear curiosity question, a fresh clue or payoff every 5-7 seconds, and a factual resolution that loops naturally to the opening. Visual prompts request photorealistic 3D CGI, realistic materials, natural lighting, and physically plausible motion. Generative video can produce a 3D-rendered appearance, but does not guarantee an editable, geometrically consistent 3D scene. Titles and tags should be specific and compelling without misleading viewers. Topic discovery draws from Google News, Google Trends, and Reddit; scheduled runs cycle through mathematics, science, social science, general knowledge, and history, preferring current discovered topics in the scheduled subject. Prompts require factual claims to stay grounded and imagined scenes or dialogue to be treated as dramatization. `CLAUDE_API_KEY` and `POLLINATIONS_API_KEY` are required for a run; `FAL_KEY` is needed to use fal.ai as the primary motion provider. You can start a run manually from **Actions → Twice-daily YouTube Shorts → Run workflow**, optionally supplying a custom topic and generation profile. Scheduled runs use `full-video` and automatically select a topic; `hybrid` and `budget` remain available for manual runs that trade off guaranteed generated motion for faster or lower-cost rendering. To change an already uploaded video's visibility without generating another video, enter its video ID in the `existing_video_id` workflow input. Public visibility takes effect after YouTube finishes processing and any applicable checks.
