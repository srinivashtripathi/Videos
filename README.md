# Anime-inspired Hindi Moral Stories

The production niche is **original fictional Hindi moral stories**, not science Shorts. Qwen plans the dilemma, clues and ending. Kimi turns that outline into a complete script and storyboard. Each episode has **32 scenes, 2-4 consistent characters and at least three story locations**. Every scene combines Hindi narration with a character's own dialogue; each cast member must speak. The script targets 940-1020 total spoken words, while the actual combined audio must measure **420-480 seconds (7-8 minutes)**.

**Every production episode must have 420-480 seconds of measured speech**. Word counts are only a drafting guide. Both preparation and final assembly enforce duration; an undersized story is rejected before upload, never extended using repeated footage, duplicate dialogue or silent padding. Final encoding can add up to two seconds of frame/audio rounding.

## What the animation actually is

The default is **original anime-inspired limited 2D cutout animation**, at 1280x720 landscape and 24 fps output from 12 fps animation. It uses cel-colored characters, angular hair, expressive eyes, facial emotions, blinking, speaker-timed mouth movement, gestures, walking, prop exchanges, camera cuts and slow camera movement. Dialogue captions identify the speaker. Clothing, hair and a distinct character voice profile remain consistent within a story.

Supported settings are village, market, forest, home, river and field, with location-specific colors, day/sunset/night skies, rain, decorative details and scene variation. Available props are coins, seeds, books, lanterns and baskets. Both models must storyboard within these capabilities rather than promise unrenderable fights, crowds, creatures or arbitrary locations. Roles/names are narrative; they do not create unlimited costume designs. Original drawing code produces the art; there is no image-generation subscription or external image download.

Character voices use the two available Hindi Edge Neural voice identities (`hi-IN-MadhurNeural` and `hi-IN-SwaraNeural`) with four deterministic voice/pitch/rate profiles. Profiles are unique per cast member and cached with their audio; this distinguishes characters but is not four independent base voice models.

**This is not full hand-drawn anime, a diffusion video model, professional studio animation or a guarantee of premium visual quality.** The short preview shows the actual style. This change replaces the single 3D presenter in production, rather than relabeling it "anime." Blender, Eevee, Workbench, Manim and LaTeX are not used by the new production route. The previous Cycles renderer remains available in the repository for legacy packages.

## Scheduled and manual runs

**Actions → Anime Moral Stories → Run workflow**:

- **check_qwen**: makes one live request for a Hindi sentence using only `QWEN_API_KEY`. No fallback, Kimi, narration, rendering or YouTube access. This checks the configured Qwen model, not full-length story generation.
- **custom_prompt**: optional moral-story premise; blank lets the models invent a dilemma. The old trend/science crawler is not used.
- **preview**: makes a short narrated, deterministic example with no story API call and **no YouTube upload**. This still calls Edge TTS. The duration minimum intentionally does not apply to previews.
- **publish**: enabled by default for full episodes. Turn it off to test a complete long-form episode as a downloadable artifact without YouTube authorization or upload. This does not bypass the production duration checks or writing/TTS calls. Scheduled full episodes continue to publish.
- **recovery_run_id**: optionally reuse a previous run's `moral-package`, including its saved story and matching narration. Match the original preview setting. For production recovery, check the prior upload and enable **confirm_not_uploaded**. Never recover a video that already uploaded successfully.

The existing twice-daily schedule is retained: **08:00 and 20:00 UTC**, or **13:30 and 01:30 IST**, cron `0 8,20 * * *`. GitHub may delay starts. Production runs upload **publicly**, as previously configured; preview runs never upload. Workflow concurrency prevents scheduled/manual runs from interrupting each other.

Publishing runs check YouTube OAuth before requesting a story. With both providers configured, Qwen gets one short planning call. If the outline request fails, Kimi writes directly. If the first full draft fails or violates the story contract, Qwen retries when available. With only one provider configured, it writes directly and can retry once. The limit is two full drafts total. Narration and character lines are synthesized separately, with actual word timings, bounded retries and three concurrent scene tasks. Saved lines are reused only when their text, voice profile and rate fingerprint match. A failed/incomplete story package is retained for recovery; an invalid/too-short package cannot reach publishing. API pricing, availability and rate limits depend on the provider and account.

Up to twenty lightweight scene workers run concurrently (32 scene jobs total), subject to your account's available concurrency. They render directly into compressed H.264 clips without storing thousands of JPEG artifacts. Each scene is limited to ten minutes of rendering. Assembly checks every clip, requires audio and landscape resolution, fully decodes the final file and verifies measured length before publishing. Stories/audio and final episodes have three-day retention; intermediate clips have one-day retention. Rendering/API/network/YouTube failures remain possible; inspect failures rather than blindly rerunning uploads. Monitor your GitHub Actions minutes, storage and NVIDIA API usage.

## Required secrets and channel setup

Configure these in **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `QWEN_API_KEY` | Alibaba Cloud Model Studio (Singapore) or an NVIDIA NIM key for Qwen |
| `KIMI_API_KEY` | Moonshot international or an NVIDIA NIM key for Kimi |
| `NVIDIA_API_KEY` | Existing NVIDIA NIM key for Kimi when `KIMI_API_KEY` is unset |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching client secret |
| `YOUTUBE_REFRESH_TOKEN` | Refresh token with `youtube.upload` scope |

Use fresh, unexposed keys for both providers, or at least one for single-provider operation. NVIDIA keys beginning with `nvapi-` go to NVIDIA, not Alibaba Cloud or Moonshot. Other `QWEN_API_KEY` and `KIMI_API_KEY` values must be for DashScope Singapore and Moonshot international respectively. Do not use keys for unrelated gateways. Optional Actions variables: `QWEN_MODEL` (default `qwen-plus`, or `qwen/qwen4-35b-a3b` on NVIDIA), `KIMI_MODEL` (`kimi-k3` on Moonshot) and `NVIDIA_MODEL` (`moonshotai/kimi-k3.1-pro` on NVIDIA). Use model IDs enabled for your account. If NVIDIA retires an endpoint (HTTP 410), check its [live model list](https://integrate.api.nvidia.com/v1/models) and update the matching variable.

The legacy Blender path also uses Kimi for script drafts and Qwen for topic selection, refinement, repair and duration calibration. With one configured provider it handles both roles. Neither pipeline requires Claude or the Anthropic SDK. The optional **Check Gemini API** workflow remains a diagnostic only.

The workflow changes the **content niche and new video metadata**, not your channel's name, About text, banner, audience designation or existing uploads. Update those in YouTube Studio if desired. Suggested About text: "Original Hindi moral stories about honesty, kindness and life's difficult choices, told through anime-inspired animated fiction." Set the channel/video audience truthfully in Studio; family-friendly moral stories are not automatically "made for kids." The uploader continues to use the account's existing audience configuration.

Descriptions disclose fictional stories, AI writing, synthetic narration and limited 2D animation. New titles/tags no longer advertise #Shorts or 3D CGI. Characters and drawings are original; no named artist/studio style is requested. The workflow installs FFmpeg from the pinned `imageio-ffmpeg` Python wheel and uses a bundled Noto Sans Devanagari font for captions; it does not depend on Ubuntu apt mirrors or a separate `ffprobe` binary.

## Local use

Install Python 3.11+ and:

```shell
pip install -r requirements-moral.txt
python moral_story.py --topic "An honest farmer must choose between easy money and a friend's trust"
```

Set the provider environment variables above first. To check Qwen alone, run `python -c "from text_models import check_qwen; check_qwen()"`. The default output is `moral_package`; choose a fresh directory or explicitly pass `--resume` to reuse/edit a saved story and avoid another generation call. If speech is outside 420-480 seconds, revise `story.json` with substantive story development and resume; unchanged narration/dialogue lines are reused from the cache. No artificial slowing, silence padding or looping is used to meet length.

Render each index from 1 through the package's scene count, then assemble:

```shell
python anime_renderer.py --scene-index 1
python anime_renderer.py --assemble
```

The first command renders only scene 1; assembly requires **all** scenes. The workflow performs this loop through its scene matrix. Output: `final_moral_story.mp4`. Upload explicitly with:

```shell
python youtube_uploader.py --video final_moral_story.mp4 --metadata moral_package/video_meta.json
```

To try the visual style without story APIs or uploading:

```shell
python moral_story.py --preview
python anime_renderer.py --scene-index 1
python anime_renderer.py --scene-index 2
python anime_renderer.py --scene-index 3
python anime_renderer.py --assemble
```

## YouTube authorization and recovery

Enable YouTube Data API v3 and configure an OAuth client. With the downloaded client configuration saved as git-ignored `client_secret.json`, run `python get_refresh_token.py`; store its refresh token and matching client credentials in GitHub Secrets. Never share credentials in chat or commit them.

If Google returns `invalid_grant`, refresh authorization with the matching client and update the secret. External OAuth consent apps left in Testing commonly receive refresh tokens that expire after seven days. Configure Production if appropriate. `python youtube_uploader.py --check-auth` tests refresh without uploading.

For the new pipeline, save the `anime-moral-story` final artifact and `moral-package` metadata. If only uploading failed with a confirmed authorization rejection, upload the saved files after fixing authorization, without calling story APIs or rendering again. Investigate uncertain upload outcomes first to avoid duplicates.

**Publish saved render** remains a **legacy Blender/Shorts recovery workflow**, not the new moral-story renderer. `engine.py`, `render_plan.py` and the Blender asset tools likewise retain their legacy behavior for existing packages; production now uses `moral_story.py` and `anime_renderer.py`. Old YouTube uploads are not modified or deleted.
