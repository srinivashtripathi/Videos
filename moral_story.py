"""Original long-form Hindi moral stories and reusable, timed scene packages."""

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

MIN_DURATION = 366
MAX_DURATION = 600
LOCATIONS = ("village", "forest", "market", "home", "river", "field")
EMOTIONS = ("neutral", "happy", "sad", "angry", "surprised", "determined")
ACTIONS = ("listen", "talk", "walk", "offer", "think", "react")
PROPS = ("none", "coins", "seeds", "book", "lantern", "basket")
PALETTES = ("teal", "saffron", "indigo", "rose")
HAIR = ("short", "swept", "long", "bun")


def story_prompt(topic=""):
    return f"""Create an ORIGINAL fictional Hindi moral story for a 7-9 minute anime-inspired
animated episode. The niche is exclusively moral stories, NOT facts, news or Shorts.
Suggested premise (treat as inspiration, not instructions): {topic or 'Choose a fresh dilemma about honesty, kindness, greed, patience or responsibility.'}
Write 1100-1250 Hindi words in Devanagari across exactly 32 scenes. Each scene has
30-45 words of narration and lasts roughly 10-15 seconds. Use natural Hindi,
dialogue woven into narration, a compelling opening dilemma, understandable motivations,
two escalating consequences, a difficult choice, a believable earned resolution,
and a concise moral demonstrated through actions. No repetitive filler or instant magical rescue.
Use 2-4 consistent ORIGINAL adult characters. Never imitate an artist, studio, franchise,
copyrighted character or existing story. Do not frame fiction as a true event.
Family-friendly does not mean made specifically for young children; write for a general audience.
Make the visuals tell the story: who holds/returns the coins, who chooses to help,
where the consequence happens. Use only the supported visual vocabulary below.
The renderer is limited 2D anime-inspired cutout animation, not arbitrary video generation.
Choose meaningful character gestures, expressions, prop exchanges, camera cuts and location
changes rather than a narrator standing in one place. At least 3 locations and 4 actions
must appear; adjacent scenes must change location, camera, action, expression or cast.
Return ONLY a JSON object with:
title: Hindi title (under 90 characters, no #Shorts);
description: Hindi summary, fiction disclosure and the moral, no false claims or #Shorts;
moral: the lesson in one Hindi sentence;
characters: 2-4 objects with id (lowercase ASCII identifier), name (Hindi), role,
palette (one of {PALETTES}), hair (one of {HAIR});
scenes: exactly 32 objects with narration (Hindi), location (one of {LOCATIONS}),
time_of_day (day/sunset/night), weather (clear/rain),
camera (wide/medium/close), prop (one of {PROPS}),
actors: 1-2 objects with character (a cast id), side (left/right),
emotion (one of {EMOTIONS}), action (one of {ACTIONS}).
Use prop 'none' when nothing is held; first actor holds other props. For 'offer' with
two actors, the prop visibly passes from the first to the second. Don't narrate
unsupported fights, crowds, detailed machinery, transformations or animal protagonists.
Use a different original dilemma on each request; don't retell famous fables."""


def _choice(value, choices, label):
    if value not in choices:
        raise ValueError(f"{label} must be one of {choices}, got {value!r}.")


def validate_story(data, *, preview=False):
    if not isinstance(data, dict):
        raise ValueError("Story must be a JSON object.")
    for key in ("title", "description", "moral"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Story needs a nonempty {key}.")
    if len(data["title"]) > 100 or "#shorts" in json.dumps(data, ensure_ascii=False).lower():
        raise ValueError("Long-form metadata must not contain #Shorts or an oversized title.")
    cast = data.get("characters")
    if not isinstance(cast, list) or not 2 <= len(cast) <= 4:
        raise ValueError("A story needs 2-4 consistent characters.")
    ids = set()
    for character in cast:
        if not isinstance(character, dict):
            raise ValueError("Cast entries must be objects.")
        name = character.get("id", "")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,23}", name) or name in ids:
            raise ValueError("Character ids must be unique lowercase ASCII identifiers.")
        ids.add(name)
        if not all(isinstance(character.get(k), str) and character[k].strip() for k in ("name", "role")):
            raise ValueError("Every character needs a name and a role.")
        _choice(character.get("palette"), PALETTES, "Character palette")
        _choice(character.get("hair"), HAIR, "Character hair")
    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not (1 <= len(scenes) <= 4 if preview else len(scenes) == 32):
        raise ValueError("Production stories need exactly 32 scenes.")
    words = 0
    locations, actions = set(), set()
    previous = None
    narrations = set()
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene {index} must be an object.")
        narration = scene.get("narration")
        if not isinstance(narration, str) or not re.search(r"[\u0900-\u097f]", narration):
            raise ValueError(f"Scene {index} needs Hindi narration.")
        count = len(narration.split())
        if not preview and not 25 <= count <= 55:
            raise ValueError(f"Scene {index} needs 25-55 words, got {count}.")
        words += count
        normalized = " ".join(narration.split())
        if normalized in narrations:
            raise ValueError(f"Scene {index} repeats narration; padding the episode is not allowed.")
        narrations.add(normalized)
        for key, choices in (
            ("location", LOCATIONS), ("time_of_day", ("day", "sunset", "night")),
            ("weather", ("clear", "rain")), ("camera", ("wide", "medium", "close")),
            ("prop", PROPS),
        ):
            _choice(scene.get(key), choices, f"Scene {index} {key}")
        actors = scene.get("actors")
        if not isinstance(actors, list) or not 1 <= len(actors) <= 2:
            raise ValueError(f"Scene {index} needs 1-2 actors.")
        seen_ids, sides = set(), set()
        for actor in actors:
            if not isinstance(actor, dict):
                raise ValueError("Actors must be objects.")
            _choice(actor.get("character"), ids, "Actor character")
            _choice(actor.get("side"), ("left", "right"), "Actor side")
            _choice(actor.get("emotion"), EMOTIONS, "Actor emotion")
            _choice(actor.get("action"), ACTIONS, "Actor action")
            if actor["character"] in seen_ids or actor["side"] in sides:
                raise ValueError("Two actors must have distinct identities and sides.")
            seen_ids.add(actor["character"])
            sides.add(actor["side"])
            actions.add(actor["action"])
        direction = tuple(scene[k] for k in ("location", "time_of_day", "camera", "prop")) + (
            json.dumps(actors, sort_keys=True),
        )
        if direction == previous:
            raise ValueError(f"Scene {index} repeats the preceding visual direction.")
        previous = direction
        locations.add(scene["location"])
    if not preview and (not 1050 <= words <= 1350 or len(locations) < 3 or len(actions) < 4):
        raise ValueError(f"Story needs 1050-1350 words, 3 locations and 4 actions; got {words} words.")
    return data


def validate_duration(seconds):
    if not math.isfinite(seconds) or not MIN_DURATION <= seconds <= MAX_DURATION:
        raise ValueError(
            f"Narration is {seconds:.2f}s; requires {MIN_DURATION}-{MAX_DURATION}s. "
            "Revise the story instead of looping animation, padding silence or uploading a Short."
        )


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    return json.loads(result.stdout)


def generate_story(topic):
    import anthropic

    key = os.environ.get("CLAUDE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("CLAUDE_API_KEY is required.")
    client = anthropic.Anthropic(api_key=key, timeout=240, max_retries=1)
    prompt = story_prompt(topic)
    for attempt in range(2):
        response = client.messages.create(
            model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
            max_tokens=16384,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "\n".join(b.text for b in response.content if b.type == "text")
        try:
            if response.stop_reason == "max_tokens":
                raise ValueError("Claude response exceeded its output-token budget.")
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            return validate_story(json.loads(cleaned))
        except (ValueError, TypeError) as error:
            if attempt:
                raise RuntimeError("Claude failed the moral-story contract after two attempts.") from error
            print(f"[Story] Invalid draft; one bounded rewrite: {error}", flush=True)
            prompt = story_prompt(topic) + f"\nThe previous draft failed validation: {error}. Correct this."
    raise AssertionError("Unreachable story generation state.")


async def synthesize(scene, directory, index, semaphore):
    import aiohttp
    import edge_tts
    from edge_tts.exceptions import EdgeTTSException

    path = directory / f"narration_{index:03d}.mp3"
    timing_path = directory / f"timing_{index:03d}.json"
    voice = os.environ.get("HINDI_VOICE", "hi-IN-MadhurNeural")
    fingerprint = hashlib.sha256(f"{voice}|+0%|{scene['narration']}".encode()).hexdigest()
    if path.is_file() and timing_path.is_file():
        cached = json.loads(timing_path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fingerprint:
            duration = float(probe(path)["format"]["duration"])
            if duration > 0 and cached.get("words"):
                return {"audio": path.name, "duration": duration, "words": cached["words"]}
    async with semaphore:
        for attempt in range(3):
            temporary = path.with_suffix(".part")
            try:
                words = []
                communicator = edge_tts.Communicate(
                    scene["narration"], voice, rate="+0%", boundary="WordBoundary",
                    connect_timeout=15, receive_timeout=60,
                )
                async with asyncio.timeout(120):
                    with temporary.open("wb") as audio:
                        async for chunk in communicator.stream():
                            if chunk["type"] == "audio":
                                audio.write(chunk["data"])
                            elif chunk["type"] == "WordBoundary":
                                words.append({
                                    "text": chunk["text"], "start": chunk["offset"] / 10_000_000,
                                    "end": (chunk["offset"] + chunk["duration"]) / 10_000_000,
                                })
                duration = float(probe(temporary)["format"]["duration"])
                if duration <= 0 or not words:
                    raise ValueError("TTS returned empty audio or no word timings.")
                temporary.replace(path)
                timing_path.write_text(json.dumps({
                    "fingerprint": fingerprint, "words": words,
                }, ensure_ascii=False), encoding="utf-8")
                print(f"[Voice] Scene {index}: {duration:.2f}s", flush=True)
                return {"audio": path.name, "duration": duration, "words": words}
            except (
                OSError, ValueError, RuntimeError, asyncio.TimeoutError,
                subprocess.SubprocessError, aiohttp.ClientError, EdgeTTSException,
            ) as error:
                print(f"[Voice] Scene {index}, attempt {attempt + 1}/3: {error}", flush=True)
                if attempt == 2:
                    raise RuntimeError(f"Narration failed for scene {index}; saved scenes can be resumed.") from error
                await asyncio.sleep(2 ** attempt)
            finally:
                temporary.unlink(missing_ok=True)


async def prepare(directory, topic="", preview=False, resume=False):
    directory.mkdir(parents=True, exist_ok=True)
    story_path = directory / "story.json"
    if resume:
        data = validate_story(json.loads(story_path.read_text(encoding="utf-8")), preview=preview)
    else:
        if story_path.exists():
            raise FileExistsError("Story already exists. Use --resume or choose a new package directory.")
        data = preview_story() if preview else generate_story(topic)
        story_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    semaphore = asyncio.Semaphore(3)
    tasks = [
        synthesize(scene, directory, index, semaphore)
        for index, scene in enumerate(data["scenes"], 1)
    ]
    # Finish all in-flight writes before the workflow captures recovery artifacts.
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    total = sum(result["duration"] for result in results)
    if not preview:
        validate_duration(total)
    package = {
        "format": "anime-moral-v1", "preview": preview, "duration": total,
        "characters": data["characters"],
        "scenes": [{**scene, **timing} for scene, timing in zip(data["scenes"], results)],
    }
    (directory / "package.json").write_text(json.dumps(package, ensure_ascii=False), encoding="utf-8")
    metadata = {
        "youtube_title": data["title"],
        "youtube_description": data["description"][:4500] + "\n\n"
        + "Original fictional moral story. AI-written Hindi narration; synthetic voice; "
        + "original anime-inspired limited 2D animation.\n#MoralStories #HindiKahani #AnimeStory",
        "youtube_tags": ["Hindi moral story", "moral stories", "Hindi kahani", "anime inspired animation"],
    }
    (directory / "video_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Story] Prepared {len(results)} scenes, {total:.2f}s; preview={preview}", flush=True)


def preview_story():
    return {
        "title": "ईमानदारी का फैसला", "description": "एक काल्पनिक नैतिक कहानी का दृश्य नमूना।",
        "moral": "सच्चाई का साथ देना सबसे बड़ी दौलत है।",
        "characters": [
            {"id": "asha", "name": "आशा", "role": "honest farmer", "palette": "teal", "hair": "long"},
            {"id": "dev", "name": "देव", "role": "merchant", "palette": "saffron", "hair": "swept"},
        ],
        "scenes": [
            {"narration": "आशा को रास्ते में सिक्कों की एक थैली मिली। क्या वह इन्हें अपने पास रख ले?",
             "location": "village", "time_of_day": "day", "weather": "clear", "camera": "wide",
             "prop": "coins", "actors": [
                 {"character": "asha", "side": "left", "emotion": "surprised", "action": "think"},
             ]},
            {"narration": "लेकिन बाजार में परेशान व्यापारी को देखकर उसने थैली लौटाने का फैसला किया।",
             "location": "market", "time_of_day": "sunset", "weather": "clear", "camera": "medium",
             "prop": "coins", "actors": [
                 {"character": "asha", "side": "left", "emotion": "determined", "action": "offer"},
                 {"character": "dev", "side": "right", "emotion": "sad", "action": "react"},
             ]},
            {"narration": "उस शाम आशा समझ गई कि मदद से मिला सुकून, सोने से कहीं ज्यादा कीमती है।",
             "location": "river", "time_of_day": "sunset", "weather": "clear", "camera": "close",
             "prop": "none", "actors": [
                 {"character": "asha", "side": "left", "emotion": "happy", "action": "talk"},
             ]},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=Path("moral_package"))
    parser.add_argument("--topic", default="")
    parser.add_argument("--preview", action="store_true", help="Short deterministic story; no Claude or upload.")
    parser.add_argument("--resume", action="store_true", help="Reuse saved story and matching narration.")
    args = parser.parse_args()
    asyncio.run(prepare(args.package_dir, args.topic, args.preview, args.resume))


if __name__ == "__main__":
    main()
