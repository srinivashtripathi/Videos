# YouTube Shorts Pipeline

The GitHub Actions workflow runs **twice daily at 08:00 and 20:00 UTC** (13:30 and 01:30 IST), using cron `0 8,20 * * *`. GitHub may delay scheduled starts. Start it manually any time from **Actions → YouTube Shorts Pipeline → Run workflow** and optionally provide a custom topic.

The pipeline uses Claude to select or develop a topic, write the Hindi narration and storyboard, and produce YouTube metadata. It synthesizes narration with Edge TTS, renders formula scenes with Manim + LaTeX, and saves each animated Blender scene once. A GitHub Actions matrix renders **12-frame chunks with up to 20 concurrent workers**, then FFmpeg and MoviePy assemble the portrait video, burn in Hindi captions, and upload publicly to YouTube. Available concurrency depends on your GitHub plan and other running jobs; 20 is a maximum, not a reservation.

Blender uses **Cycles CPU only**; Eevee and Workbench are not selected or used. Rendering uses the official Blender 4.5.0 build, 16 samples, adaptive sampling, OpenImageDenoise, persistent data, and reduced bounce limits. A cold installation tries the main distribution server and public mirrors, accepting only the pinned SHA-256 archive. Frames render at 720x1280 and 12 fps, then encode to 24 fps. A chunk has a 600-second attempt budget and one retry. Completed, nonempty frames are preserved and skipped on retry; frames are never retried at a different resolution. Assembly rejects missing frames before encoding. Narration determines scene length, and clips are retimed rather than looped to preserve lip-sync.

## Reusable character and set library

Before any Claude calls, `prepare_assets.py` downloads the authored **Mannequiny 0.4.0 rig** from GDQuest's GitHub release, verifies its pinned SHA-256, and builds `assets/cache/cartoon_library.blend` once. The workflow caches this library and verifies it on reuse. `assets/LICENSE.txt` records the CC BY 4.0 source and generated YouTube descriptions include the required attribution.

The reusable library contains a clay-shaded character with source Idle/Walking animations and baked Talking/Surprised/Pointing/Thinking actions. Both baking and playback explicitly bind Blender 4.5 animation slots; an unbound legacy action otherwise leaves the rig in its default pose. Presenter scenes use 2-3 timed, blended actions without repeating a single action throughout. Mouth shape keys (`Closed`, `Open_Mid`, `Open_Wide`) use narration amplitude on the final crossfaded timeline; this is not phoneme recognition.

The storyboard contract is shared by drafting, refinement and duration repair. It selects a concrete `visual_subject`, matching `environment`, `shot_type`, `camera_shot` and `gesture_sequence`. Supported story props are asteroid, Sun-centered Venus/quasi-satellite diagram, solar-system poster with a label reveal, telescope, atom, geometry and archive. Sets are Space, Study, History, Lab and Studio; space shots use a dark starfield without a studio floor or a ringed Venus. Supported subjects replace repetitive presenter shots so at most one quarter (rounded up) feature the presenter. Wide, detail and moving-angle compositions alternate. Props and sets are cached, not remodeled per story; model-provided Python is never executed.

Older story packages without these fields infer supported subjects from their scene descriptions and topic, with diagnostic logging. Unsupported subjects still use the limited presenter fallback; the system cannot construct arbitrary requested people or locations. For an older local asset cache, run `python prepare_assets.py --rebuild`. GitHub Actions invalidates the cache when the scene, library builder or storyboard contract changes.

This is a constrained animated presenter library, not arbitrary story-specific characters, a physics simulator, or a guarantee of professional anime/claymation quality. The render farm reduces per-job work but cannot guarantee that Blender, GitHub-hosted runners, third-party APIs, or YouTube will never fail.

## Required GitHub Actions secrets

Add these under **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `CLAUDE_API_KEY` | Claude topic, script, storyboard, and metadata generation |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching Google OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | OAuth refresh token with the `youtube.upload` scope |

No NVIDIA, Kimi, FLUX, Wan, fal.ai, or ComfyUI secret is used by this pipeline. Topic discovery uses public feeds; narration uses Edge TTS.

### Checking an optional Gemini key

Set the optional `GEMINI_API_KEY` secret, then run **Actions → Check Gemini API → Run workflow**. This makes one small text-generation request, without Claude, Blender, or YouTube uploads. The model defaults to `gemini-3.5-flash-lite`; override it with the `GEMINI_MODEL` repository variable if needed. A configured secret alone does not prove that the key has API access or generation quota. This diagnostic does not switch the production script writer from Claude to Gemini.

## Running the workflow

Use **Actions → YouTube Shorts Pipeline → Run workflow** to start a manual run. Normal and scheduled runs upload publicly. Scheduled runs choose a topic automatically, use 12-frame chunks, and do not enable smoke-test mode.

Normal runs verify the YouTube OAuth refresh token before calling Claude or generating narration. Expired, revoked, or mismatched credentials stop preparation without spending Claude credits. This check does not guarantee upload quota, permissions, or later service availability.

- **frames_per_chunk**: defaults to 12 (one second at 12 fps); choose fewer frames on slower runners. Values 1-60 are supported, subject to GitHub's 256-job matrix limit. Jobs beyond the concurrency limit queue normally.
- **smoke_test**: enable this to render a deterministic 36-frame, three-second sample with pulsed test audio, then assemble it into an artifact. This mode makes **no Claude or Edge TTS calls and never uploads to YouTube**. It exercises the same assets, frame worker, denoiser, frame validation, encoding and assembly path.

Jobs use the pinned Ubuntu 24.04 runner image rather than the moving `ubuntu-latest` target. System installs omit recommended extras and have bounded retries/time limits; LaTeX is installed only where formula rendering needs it, not in frame workers, smoke tests or assembly. Frame packages, chunks and the final video have one-day artifact retention. Matrix rendering reduces elapsed time, not total CPU usage; check your plan's Actions minutes, storage and concurrent-job limits before a full run.

## Local rendering

Install Blender, FFmpeg with its libass subtitle filter, Noto Sans Devanagari fonts, the Python packages in `requirements.txt`, and the Manim/LaTeX system dependencies listed in `.github/workflows/autopilot.yml`. Set `CLAUDE_API_KEY` in the environment (or a local `.env` file), then run:

```shell
python engine.py --prompt "A surprising scientific fact"
```

First run `python prepare_assets.py` to prepare and verify the character library. If Blender is not on `PATH`, set `BLENDER_EXECUTABLE` to its executable path before either command. Formula scenes use a fixed Manim template and `MathTex`; model-provided LaTeX commands are allow-listed, and model-generated Python is never executed.

To reproduce the render farm locally without API keys:

```shell
python engine.py --render-smoke-test --prepare-render-package render_package
python render_plan.py --package-dir render_package
python render_scene_job.py --package-dir render_package --scene-index 1 --start-frame 1 --end-frame 12 --output-dir frames
python render_scene_job.py --package-dir render_package --scene-index 1 --start-frame 13 --end-frame 24 --output-dir frames
python render_scene_job.py --package-dir render_package --scene-index 1 --start-frame 25 --end-frame 36 --output-dir frames
python assemble_render_package.py --package-dir render_package --frames-dir frames
```

## YouTube OAuth setup

Enable **YouTube Data API v3** in Google Cloud, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as the git-ignored `client_secret.json`, install `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token and matching client credentials as the GitHub secrets above. External API/quota failures are outside this repository's control.

### Expired authorization and upload recovery

If Google returns `invalid_grant: Token has been expired or revoked`, a new authorization is required; retrying the same token cannot repair it. For an external OAuth consent app left in **Testing**, these refresh tokens normally expire after seven days. Configure the consent app for **Production** if appropriate, then run `python get_refresh_token.py` locally and replace `YOUTUBE_REFRESH_TOKEN` in GitHub Actions secrets. Keep `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET` matched to that OAuth client. Never paste tokens into chat, issues, or source code.

If rendering already succeeded and only `stitch-and-publish` failed at authorization, update the secret and use **Actions → Publish saved render → Run workflow** on `main`. Enter the original run ID and confirm that the video was not already uploaded. While its one-day artifacts are available, this reuses the saved story, narration and rendered frames with the current assembly/caption fixes, without another Claude call or Blender render. This recovery applies to a confirmed authorization rejection before upload; investigate any uncertain upload outcome before confirming to avoid duplicate videos. The recovery workflow checks authorization before assembly and never enables a schedule.

Alternatively, download the `story-tellers-short` video artifact and the `render-package` metadata before they expire. With the three YouTube credentials set in your local environment, upload those saved files:

```shell
python youtube_uploader.py --check-auth
python youtube_uploader.py --video final_hindi_short.mp4 --metadata render_package/video_meta.json
```

The upload flow uses the same OAuth/resumable-upload approach described by the [official YouTube API example](https://github.com/youtube/api-samples/blob/master/python/upload_video.py) and [tokland/youtube-upload](https://github.com/tokland/youtube-upload). A replacement AI provider or uploader cannot repair a revoked Google authorization.
