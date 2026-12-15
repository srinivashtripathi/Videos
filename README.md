# Anime-inspired Hindi Moral Stories

The production niche is **original fictional Hindi moral stories**, not science Shorts. Claude writes a complete dilemma, escalating consequences, a difficult choice, a believable resolution and an earned moral. Each episode has **32 narrated scenes, 2-4 consistent characters and at least three story locations**. Narration targets roughly 7-9 minutes at normal speaking speed.

**Every production episode must have 366-600 seconds of measured narration** (more than six minutes). Word counts are only a drafting guide. Both preparation and final assembly enforce duration; an undersized story is rejected before upload, never extended using repeated footage, duplicate narration or silent padding. Final encoding can add up to two seconds of frame/audio rounding.

## What the animation actually is

The default is **original anime-inspired limited 2D cutout animation**, at 1280x720 landscape and 24 fps output from 12 fps animation. It uses cel-colored characters, angular hair, expressive eyes, facial emotions, blinking, narration-amplitude mouth movement for talking poses, gestures, walking, prop exchanges, camera cuts and slow camera movement. Clothing and hair remain consistent for each character within a story.

Supported settings are village, market, forest, home, river and field, with day/sunset/night and rain. Available props are coins, seeds, books, lanterns and baskets. Claude must storyboard within these capabilities rather than promise unrenderable fights, crowds, creatures or arbitrary locations. Roles/names are narrative; they do not create unlimited costume designs. Original drawing code produces the art; there is no image-generation subscription or external image download.

**This is not full hand-drawn anime, a diffusion video model, professional studio animation or a guarantee of premium visual quality.** The short preview shows the actual style. This change replaces the single 3D presenter in production, rather than relabeling it "anime." Blender, Eevee, Workbench, Manim and LaTeX are not used by the new production route. The previous Cycles renderer remains available in the repository for legacy packages.

## Scheduled and manual runs

**Actions → Anime Moral Stories → Run workflow**:

- **custom_prompt**: optional moral-story premise; blank lets Claude invent a dilemma. The old trend/science crawler is not used.
- **preview**: makes a short narrated, deterministic example with no Claude call and **no YouTube upload**. This still calls Edge TTS. The duration minimum intentionally does not apply to previews.
- **publish**: enabled by default for full episodes. Turn it off to test a complete long-form episode as a downloadable artifact without uploading. This does not bypass the production duration checks or Claude/TTS calls. Scheduled full episodes continue to publish.
- **recovery_run_id**: optionally reuse a previous run's `moral-package`, including its saved story and matching narration. Match the original preview setting. For production recovery, check the prior upload and enable **confirm_not_uploaded**. Never recover a video that already uploaded successfully.

The existing twice-daily schedule is retained: **08:00 and 20:00 UTC**, or **13:30 and 01:30 IST**, cron `0 8,20 * * *`. GitHub may delay starts. Production runs upload **publicly**, as previously configured; preview runs never upload. Workflow concurrency prevents scheduled/manual runs from interrupting each other.

Preparation checks YouTube OAuth before spending Claude credits. Claude gets at most two story attempts, with one SDK retry for transient requests. Narration is generated at normal speed per scene, with actual word timings, bounded retries and three concurrent TTS requests. Saved narration is reused only when its text, voice and rate fingerprint match. A failed/incomplete story package is retained for recovery; an invalid/too-short package cannot reach publishing.

Up to twenty lightweight scene workers run concurrently (32 scene jobs total), subject to your account's available concurrency. They render directly into compressed H.264 clips without storing thousands of JPEG artifacts. Each scene is limited to ten minutes of rendering. Assembly checks every clip, requires audio and landscape resolution, fully decodes the final file and verifies measured length before publishing. Stories/audio and final episodes have three-day retention; intermediate clips have one-day retention. Rendering/API/network/YouTube failures remain possible; inspect failures rather than blindly rerunning uploads. Monitor your GitHub Actions minutes, storage and Claude spending.

## Required secrets and channel setup

Configure these in **Settings → Secrets and variables → Actions**:

| Secret | Purpose |
| --- | --- |
| `CLAUDE_API_KEY` | Original moral-story scripts and storyboards |
| `YOUTUBE_CLIENT_ID` | Google OAuth client ID |
| `YOUTUBE_CLIENT_SECRET` | Matching client secret |
| `YOUTUBE_REFRESH_TOKEN` | Refresh token with `youtube.upload` scope |

No Gemini, Pollinations, NVIDIA or paid image/video model is used. The existing optional **Check Gemini API** workflow remains a diagnostic only, not a production dependency.

The workflow changes the **content niche and new video metadata**, not your channel's name, About text, banner, audience designation or existing uploads. Update those in YouTube Studio if desired. Suggested About text: "Original Hindi moral stories about honesty, kindness and life's difficult choices, told through anime-inspired animated fiction." Set the channel/video audience truthfully in Studio; family-friendly moral stories are not automatically "made for kids." The uploader continues to use the account's existing audience configuration.

Descriptions disclose fictional stories, AI writing, synthetic narration and limited 2D animation. New titles/tags no longer advertise #Shorts or 3D CGI. Characters and drawings are original; no named artist/studio style is requested.

## Local use

Install Python 3.11+, FFmpeg/ffprobe with libass, **Noto Sans Devanagari** and:

```shell
pip install -r requirements-moral.txt
python moral_story.py --topic "An honest farmer must choose between easy money and a friend's trust"
```

Set `CLAUDE_API_KEY` in the environment first. The default output is `moral_package`; choose a fresh directory or explicitly pass `--resume` to reuse/edit a saved story and avoid another Claude call. If narration is outside 366-600 seconds, revise `story.json` with substantive story development and resume; only changed scenes are resynthesized. No artificial slowing, silence padding or looping is used to meet length.

Render each index from 1 through the package's scene count, then assemble:

```shell
python anime_renderer.py --scene-index 1
python anime_renderer.py --assemble
```

The first command renders only scene 1; assembly requires **all** scenes. The workflow performs this loop through its scene matrix. Output: `final_moral_story.mp4`. Upload explicitly with:

```shell
python youtube_uploader.py --video final_moral_story.mp4 --metadata moral_package/video_meta.json
```

To try the visual style without Claude or uploading:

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

For the new pipeline, save the `anime-moral-story` final artifact and `moral-package` metadata. If only uploading failed with a confirmed authorization rejection, upload the saved files after fixing authorization, without calling Claude or rendering again. Investigate uncertain upload outcomes first to avoid duplicates.

**Publish saved render** remains a **legacy Blender/Shorts recovery workflow**, not the new moral-story renderer. `engine.py`, `render_plan.py` and the Blender asset tools likewise retain their legacy behavior for existing packages; production now uses `moral_story.py` and `anime_renderer.py`. Old YouTube uploads are not modified or deleted.
