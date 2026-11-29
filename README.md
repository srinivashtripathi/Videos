# Twice-daily YouTube Shorts

The GitHub Actions workflow in `.github/workflows/autopilot.yml` runs the existing video-generation engine at **08:00 and 20:00 UTC every day**. GitHub Actions cron schedules use UTC. Each generated Short uses AI-generated video motion for every scene by default and uploads to YouTube with **public** visibility; the rendered MP4 is also retained as a workflow artifact. If a video model fails validation, the engine tries other available models and then uses an animated camera-move fallback.

## Repository setup

Add these repository Actions secrets under **Settings → Secrets and variables → Actions**:

| Secret | Value |
| --- | --- |
| `POLLINATIONS_API_KEY` | API key required by the generation engine |
| `CLAUDE_API_KEY` | API key used by Claude to draft the Hindi story |
| `YOUTUBE_CLIENT_ID` | OAuth 2.0 client ID for a Google Cloud OAuth client |
| `YOUTUBE_CLIENT_SECRET` | Matching OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | Refresh token authorized to upload videos and change their privacy |

In Google Cloud, enable **YouTube Data API v3**, configure the OAuth consent screen, and create an OAuth client. For a refresh token, put the downloaded client configuration in the repository root as `client_secret.json` (it is git-ignored), install the packages from `requirements.txt`, and run:

```shell
python get_refresh_token.py
```

Save the printed refresh token as `YOUTUBE_REFRESH_TOKEN`; use the matching client ID and secret from the downloaded OAuth configuration for the other two YouTube secrets. Reauthorize and replace this secret if the token was created with only the upload scope: making existing videos public requires the `youtube.force-ssl` scope requested by `get_refresh_token.py`. Keep all credentials in GitHub Secrets, not in the repository. OAuth consent-screen testing mode can cause refresh tokens to expire; configure the consent screen appropriately for ongoing automation.

Claude drafts the story, then Pollinations Text refines its suspense, pacing, and scene continuity; Pollinations also powers the visual/video generation. The story brief is tuned for retention: an immediate visual hook, one clear curiosity question, a fresh clue or payoff every 5-7 seconds, and a factual resolution that loops naturally to the opening. Titles and tags should be specific and compelling without misleading viewers. Topic discovery draws from Google News, Google Trends, and Reddit across history, science, technology, internet culture, arts, and human stories, and balances the candidate list to avoid repeating one domain. Prompts require factual claims to stay grounded and imagined scenes or dialogue to be treated as dramatization. Both `CLAUDE_API_KEY` and `POLLINATIONS_API_KEY` are required for a run. You can start a run manually from **Actions → Twice-daily YouTube Shorts → Run workflow**, optionally supplying a custom topic and generation profile. Scheduled runs use the `full-video` profile and automatically select a topic; `hybrid` and `budget` remain available for manual runs that trade off AI-generated motion for faster or lower-cost rendering. To change an already uploaded video's visibility without generating another video, enter its video ID in the `existing_video_id` workflow input. Public visibility takes effect after YouTube finishes processing and any applicable checks.
