# Anime-inspired Hindi Moral Stories

The production niche is **original fictional Hindi moral stories**, not science Shorts. Qwen plans the dilemma, clues and ending. Kimi turns that outline into a complete script and storyboard. Each episode has **32 scenes, 2-4 consistent characters and at least three story locations**. Every scene combines Hindi narration with a character's own dialogue; each cast member must speak. The script targets 940-1020 total spoken words, while the actual combined audio must measure **420-480 seconds (7-8 minutes)**.

**Every production episode must have 420-480 seconds of measured speech**. Word counts are only a drafting guide. Both preparation and final assembly enforce duration. Small drift can be corrected with pitch-preserving 0.9-1.1x audio tempo and rescaled captions; larger deviations are rejected, never extended with repeated footage, duplicate dialogue or silent padding. Final encoding can add up to two seconds of frame/audio rounding.

## What the animation actually is

GitHub Actions combines **CPU-painted backgrounds, 2.5D depth parallax and original anime-inspired cutout characters**. The 7-8 minute episodes stay 1280x720 landscape at 24 fps output from 12 fps animation. Characters blink, speak, gesture, walk and exchange props. Dialogue captions identify the speaker. Clothing, hair and a distinct character voice profile remain consistent within a story.

Supported settings are village, market, forest, home, river and field. Location, lighting and weather select fixed scenery prompts; arbitrary model text never becomes an image prompt. Narration and scene index seed each new painting. Coins, seeds, books, lanterns and baskets are drawn with the cast, not baked into the background.

One `artwork` job loads [SDXS DreamShaper](https://huggingface.co/IDKiro/sdxs-512-dreamshaper) (OpenRAIL++, one CPU step, zero guidance), screens each 512x512 image locally with [Falconsai](https://huggingface.co/Falconsai/nsfw_image_detection), and estimates relative depth using [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf). Rejected images get one new seed, then the job stops. Screening is not a guarantee of child suitability. Review an unpublished episode before enabling public distribution.

The models use pinned Hugging Face revisions and safetensors. Actions caches the Hub directory separately from Git and uploads only the scene PNGs and depth maps as `moral-art` for one day. Cache misses, branch scope, eviction, download availability and CPU load affect run time. The render workers need no PyTorch: OpenCV moves nearby pixels farther than distant pixels during alternating pans and zooms, then Python layers the actors and FFmpeg adds timed captions and audio. No Kaggle or hosted image/video inference is used. **Not fully offline:** weight downloads, Qwen, Kimi, Edge TTS and YouTube still need network access.

Character voices use the two available Hindi Edge Neural voice identities (`hi-IN-MadhurNeural` and `hi-IN-SwaraNeural`) with four deterministic voice/pitch/rate profiles. Profiles are unique per cast member and cached with their audio; this distinguishes characters but is not four independent base voice models.

This is limited animation, not diffusion-generated video. The short preview uses the same art pipeline. It does not run AnimateDiff, the legacy Blender presenter or Manim equations. The previous Cycles renderer remains available for legacy packages.

## Scheduled and manual runs

**Actions → Anime Moral Stories → Run workflow**:

- **check_qwen**: makes one live request for a Hindi sentence using only `QWEN_API_KEY`. No fallback, Kimi, narration, rendering or YouTube access. This checks the configured Qwen model, not full-length story generation.
- **custom_prompt**: optional moral-story premise; blank lets the models invent a dilemma. The old trend/science crawler is not used.
- **preview**: makes a short narrated, deterministic example with no story API call and **no YouTube upload**. This still calls Edge TTS. The duration minimum intentionally does not apply to previews.
- **publish**: enabled by default for full episodes. Turn it off to test a complete long-form episode as a downloadable artifact without YouTube authorization or upload. This does not bypass the production duration checks or writing/TTS calls. Scheduled full episodes continue to publish.
- **recovery_run_id**: optionally reuse a previous run's `moral-package`, including its saved story and matching narration. If only the outline was saved, use the same custom prompt to resume Kimi without paying for another outline. Complete Kimi drafts are saved before validation; Qwen can repair unsupported visual enum values without changing dialogue or narration. A confirmed token limit or an invalid complete draft can trigger one bounded retry, retaining both attempts. Incomplete streamed text is saved as `kimi-draft-*.partial`; a newer partial cannot be automatically treated as complete or regenerated on recovery. Inspect and finish it as a valid `story.json` before resuming. Match the original preview setting. For production recovery, check the prior upload and enable **confirm_not_uploaded**. Never recover a video that already uploaded successfully.

The existing twice-daily schedule is retained: **08:00 and 20:00 UTC**, or **13:30 and 01:30 IST**, cron `0 8,20 * * *`. GitHub may delay starts. Production runs upload **publicly**, as previously configured; preview runs never upload. Workflow concurrency prevents scheduled/manual runs from interrupting each other.

Publishing runs check YouTube OAuth before requesting a story. **Every new full episode on Actions requires both providers** (`--require-both`): Qwen produces a Hindi outline and Kimi writes the full storyboard, with at most one rewrite. An unavailable provider stops the run instead of silently switching to one model. Preview and recovery reuse existing stories. Narration and character lines are synthesized separately, with actual word timings, bounded retries and three concurrent scene tasks. Saved lines are reused only when their text, voice profile and rate fingerprint match. A failed/incomplete story package is retained for recovery; an invalid/too-short package cannot reach publishing. API pricing, availability and rate limits depend on the provider and account.

Up to twenty lightweight scene workers run concurrently (32 scene jobs total), subject to your account's available concurrency. They render directly into compressed H.264 clips without storing thousands of JPEG artifacts. Each scene is limited to ten minutes of rendering. Assembly checks every clip, requires audio and landscape resolution, fully decodes the final file and verifies measured length before publishing. Stories/audio and final episodes have three-day retention; intermediate clips have one-day retention. Rendering/API/network/YouTube failures remain possible; inspect failures rather than blindly rerunning uploads. Monitor your GitHub Actions minutes, storage and NVIDIA API usage.

## Required secrets and channel setup

Configure these in **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `QWEN_API_KEY` | Alibaba Cloud Model Studio (Singapore) or an NVIDIA NIM key for Qwen |
| `KIMI_API_KEY` | NVIDIA NIM key for Kimi (preferred when set) |
| `NVIDIA_API_KEY` | NVIDIA NIM key for Kimi when `KIMI_API_KEY` is not an NVIDIA key |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching client secret |
| `YOUTUBE_REFRESH_TOKEN` | Refresh token with `youtube.upload` scope |

Use fresh, unexposed keys for both providers. NVIDIA keys beginning with `nvapi-` go to NVIDIA, not Alibaba Cloud. A non-NVIDIA `QWEN_API_KEY` must be for DashScope Singapore; `KIMI_API_KEY`, if used for Kimi, must be an NVIDIA key. Kimi always uses NVIDIA, preferring an NVIDIA `KIMI_API_KEY` over `NVIDIA_API_KEY`. Optional Actions variables: `QWEN_MODEL` (default `qwen-plus`, or `qwen/qwen4-35b-a3b` on NVIDIA) and `NVIDIA_MODEL` (`moonshotai/kimi-k3.1-pro`). Use model IDs enabled for your account. If NVIDIA retires an endpoint (HTTP 410), check its [live model list](https://integrate.api.nvidia.com/v1/models) and update the matching variable.

The legacy Blender path also uses Kimi for script drafts and Qwen for topic selection, refinement, repair and duration calibration. With one configured provider it handles both roles. Neither pipeline requires Claude or the Anthropic SDK. The optional **Check Gemini API** workflow remains a diagnostic only.

The workflow changes the **content niche and new video metadata**, not your channel's name, About text, banner or existing uploads. Update those in YouTube Studio if desired. Suggested About text: "Original Hindi moral stories about honesty, kindness and life's difficult choices, told through anime-inspired animated fiction." New uploads are declared made for kids because this pipeline explicitly targets children ages 6-12; review channel settings and the content's actual audience in YouTube Studio.

Descriptions disclose fictional stories, AI writing, synthetic narration and limited animation. New titles/tags no longer advertise #Shorts or 3D CGI. No named artist/studio style is requested. The workflow installs FFmpeg from the pinned `imageio-ffmpeg` Python wheel and uses a bundled Noto Sans Devanagari font for captions; it does not depend on Ubuntu apt mirrors or a separate `ffprobe` binary.

## Local use

Install Python 3.11+ and:

```shell
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-moral.txt -r requirements-art.txt -r requirements-parallax.txt
python moral_story.py --require-both --topic "An honest farmer must choose between easy money and a friend's trust"
python -m engines.local_cpu_gen
```

Set the provider environment variables above first. To check Qwen alone, run `python -c "from text_models import check_qwen; check_qwen()"`. The default output is `moral_package`; choose a fresh directory or explicitly pass `--resume` to reuse/edit a saved story and avoid another generation call. If measured speech falls outside 420-480 seconds, a bounded pitch-preserving tempo adjustment targets 425 or 475 seconds; if that requires a rate outside 0.9-1.1, revise `story.json` substantively and resume. Unchanged narration/dialogue lines are reused from the cache. No silence padding or looping is used to meet length.

Render each index from 1 through the package's scene count, then assemble:

```shell
python anime_renderer.py --scene-index 1 --art-dir moral_art
python anime_renderer.py --assemble
```

The first command renders only scene 1; assembly requires **all** scenes. The workflow performs this loop through its scene matrix. Output: `final_moral_story.mp4`. Upload explicitly with:

```shell
python youtube_uploader.py --video final_moral_story.mp4 --metadata moral_package/video_meta.json --made-for-kids
```

Use `--clips-dir PATH` to store intermediate scene clips elsewhere. Hindi captions use the bundled Noto Sans Devanagari font, including when the clips directory is on another drive.

To try the visual style without story APIs or uploading, use a fresh package:

```shell
python moral_story.py --preview
python -m engines.local_cpu_gen
python anime_renderer.py --scene-index 1 --art-dir moral_art
python anime_renderer.py --scene-index 2 --art-dir moral_art
python anime_renderer.py --scene-index 3 --art-dir moral_art
python anime_renderer.py --assemble
```

For a standalone 1080x1920, 30 fps silent portrait clip, call `engines.parallax.animate_image_to_clip("moral_art/scene_001.png", "hook.mp4", duration=5, motion="pan_right", depth_path="moral_art/depth_001.png")`. Other motions: `pan_left`, `zoom_in`, `zoom_out`. Locally, omitting `--art-dir` selects the old drawn sets; omitting `--require-both` permits single-provider generation and fallback. Actions always requires generated art.

## YouTube authorization and recovery

Enable YouTube Data API v3 and configure an OAuth client. With the downloaded client configuration saved as git-ignored `client_secret.json`, run `python get_refresh_token.py`; store its refresh token and matching client credentials in GitHub Secrets. Never share credentials in chat or commit them.

If Google returns `invalid_grant`, refresh authorization with the matching client and update the secret. External OAuth consent apps left in Testing commonly receive refresh tokens that expire after seven days. Configure Production if appropriate. `python youtube_uploader.py --check-auth` tests refresh without uploading.

For the new pipeline, save the `anime-moral-story` final artifact and `moral-package` metadata. A returned YouTube video ID is logged and saved in a per-episode `youtube-publication-*` artifact, even if YouTube does not confirm public visibility. By default, the local receipt filename identifies the stable episode, or uses a SHA-256 video digest when no stable ID is available; an older unkeyed `*.upload.json` receipt blocks a new upload conservatively. Check the receipt and channel before any retry; if a video already exists, use `python youtube_uploader.py --publish-video-id VIDEO_ID` instead of uploading again. An upload with no returned ID can still have an uncertain outcome. For a confirmed authorization rejection, retry only after verifying no video was created; use the saved files without calling story APIs or rendering again.

After this workflow is available on the default branch, **Publish verified moral story** can publish an unuploaded successful production run by ID without regenerating it. It requires explicit confirmation, checks existing receipts, validates the saved episode and retains a publication receipt. Check YouTube and the source logs first; receipt checks cannot rule out every uncertain upload.

New packages carry a stable episode ID across recovery runs. Both publication workflows share a concurrency group and record an upload-attempt artifact before contacting YouTube; a previous attempt or receipt blocks re-upload for 90 days. An attempt without a receipt requires channel inspection and manual reconciliation. Older packages without that identity can still be recovered without publishing, but automatic publication is blocked because their prior uploads cannot be reliably deduplicated.

**Publish saved render** remains a **legacy Blender/Shorts recovery workflow**, not the new moral-story renderer. `engine.py`, `render_plan.py` and the Blender asset tools likewise retain their legacy behavior for existing packages; production now uses `moral_story.py` and `anime_renderer.py`. Old YouTube uploads are not modified or deleted.
