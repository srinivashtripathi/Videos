# 3D Science Explainer Shorts

Generates fact-based 3D animated explainer Shorts for **space, biology, and general science** topics. Each video is built from:

1. **Curated fact packs** with primary sources (NASA, MedlinePlus, NCBI, peer-reviewed textbooks)
2. **Episode specifications** mapping sourced claims to 3D actions (explode, cutaway, particle paths, labels)
3. **Procedural Blender assets** generated on-demand (no external model dependencies for core episodes)
4. **Deterministic Cycles CPU rendering** via headless Blender on GitHub Actions
5. **Edge-TTS narration** with word-boundary captions (SRT + burned-in)
6. **Public YouTube upload** with source citations and educational disclaimers

## Architecture

```
facts/<topic>.json          → Curated claims with primary sources
episodes/<topic>.json       → Scene beats, assets, actions, narration
scripts/generate_assets.py  → Procedural GLB generation (Blender Python)
engines/blender_explainer_renderer.py → Headless Cycles rendering
scripts/build_explainer_short.py    → Full pipeline orchestration
youtube_uploader.py         → Public YouTube upload + SRT captions
.github/workflows/daily_explainer_shorts.yml → Scheduled + manual runs
```

## Supported Topics (3 niches)

| Topic | Niche | Episode | Fact Pack |
|-------|-------|---------|-----------|
| `mdi_inhaler` | Biology | How a metered-dose inhaler works (canister, valve, aerosol) | MedlinePlus |
| `earth_seasons` | Space | Why Earth has seasons (axial tilt, solstices, equinoxes) | NASA Space Place |
| `cell_biology` | Biology | Inside a human cell (nucleus, ER, Golgi, mitochondria, lysosomes) | NCBI Textbook |

Each topic is **source-grounded**: every narration sentence carries a `claim_id` traceable to a primary source URL.

## Quick Start (Local)

Requires: Python 3.11+, Blender 4.2+, FFmpeg, Edge-TTS internet access.

```powershell
# Install Python deps
pip install -r requirements.txt

# Generate assets (runs Blender Python scripts)
python scripts/generate_assets.py all

# Build a single episode
python scripts/build_explainer_short.py --topic mdi_inhaler --lang en --blender-samples 32

# Output: final_mdi_inhaler.mp4, subs.srt, video_meta.json
```

## GitHub Actions (Scheduled + Manual)

Workflow: **Daily 3D Science Explainer Shorts**

- **Schedules**: 10:00 AM & 7:00 PM IST daily
- **Manual dispatch**: Choose topic (`mdi_inhaler`, `earth_seasons`, `cell_biology`, or `rotate`)
- **Runs on**: Ubuntu latest (CPU only, Blender 4.2 Cycles CPU)
- **Secrets required**: `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN`
- **Always publishes `public`**; fails if YouTube returns different visibility
- **Commits `used_topics.json`** only after successful public upload

## YouTube Secrets Setup

1. Create OAuth 2.0 Desktop client in Google Cloud Console
2. Enable YouTube Data API v3
3. Run locally: `python get_refresh_token.py` (place `client_secret.json` in repo root)
4. Copy refresh token to GitHub Actions secrets:
   - `YOUTUBE_CLIENT_ID`
   - `YOUTUBE_CLIENT_SECRET`
   - `YOUTUBE_REFRESH_TOKEN`

For native SRT caption upload, the OAuth consent screen must include scope `https://www.googleapis.com/auth/youtube.force-ssl`. Without it, burned-in captions still work; native upload is skipped with a warning.

## Adding New Topics

1. **Create fact pack**: `facts/<topic>.json` with `topic_id`, `niche`, `description`, `sources[]` (each with `claim_id`, `text`, `source_url`, `publisher`, `source_review_date`, `scope`), and `disclaimer`.
2. **Create episode**: `episodes/<topic>.json` with `episode_id`, `aspect`, `fps`, `assets[]` (with `parts` mapping), and `beats[]` (each with `start`, `duration`, `narration`, `claim_ids[]`, `actions[]`).
3. **Add assets** if needed: extend `scripts/generate_assets.py` with a new `create_<topic>_asset()` function.
3. **Test**: `python scripts/build_explainer_short.py --topic <topic> --blender-samples 16`
4. **Dispatch workflow** manually to verify full pipeline.

## Educational Integrity

- **No hallucination**: LLM never generates facts; only writes narration from approved `claim_ids`.
- **Explicit scope**: Each source declares its `scope` (e.g., "metered-dose inhaler, not dry-powder").
- **Disclaimers**: Every video description includes topic-specific disclaimer + "educational simplification" notice.
- **Visual abstraction**: Particle trails show direction/sequence, not measured physics. Cutaway planes are labeled as educational cross-sections.

## Repository Structure

```
.
├── facts/                    # Curated fact packs (source of truth)
├── episodes/                 # Episode specifications (scene graph + narration)
├── assets/                   # Generated GLB assets (gitignored, regenerated)
├── scripts/
│   ├── build_explainer_short.py   # Main pipeline
│   ├── generate_assets.py         # Procedural Blender asset generation
├── engines/
│   └── blender_explainer_renderer.py  # Headless Blender Cycles renderer
├── youtube_uploader.py       # Public upload + SRT captions
├── get_refresh_token.py      # OAuth helper
├── .github/workflows/
│   └── daily_explainer_shorts.yml   # Scheduled + manual CI
├── tests/
│   └── test_explainer_pipeline.py   # Schema, facts, captions tests
├── used_topics.json          # Published topic history (auto-committed)
├── requirements.txt
└── README.md
```

## Testing

```powershell
python -m pytest tests/ -v
```

Tests cover: fact pack loading, episode validation against fact packs, caption timing, SRT formatting, and asset script presence.

## License

Code: MIT. Generated videos inherit source licenses; fact pack sources are public domain (US government) or educational fair use. Procedural assets are CC0.