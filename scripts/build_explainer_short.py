"""Build 3D explainer shorts: fact script -> assets -> Blender render -> narration -> YouTube."""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engines.blender_explainer_renderer import render_episode

FPS = 30
SAMPLE_RATE = 16000
WORK_DIR = Path("build_explainer")
USED_FILE = Path("used_topics.json")

VOICE_PRESETS = {
    "en": {"narrator": os.getenv("VOICE_NARRATOR", "en-US-AndrewNeural")},
}

VALID_ACTIONS = {"show", "hide", "highlight", "explode", "cutaway", "move", "rotate", 
                 "particle_path", "label", "camera"}

async def synth_line_mp3(text: str, voice: str, rate: str, out_mp3: Path):
    await edge_tts.Communicate(text, voice=voice, rate=rate).save(str(out_mp3))

def decode_mono_pcm(mp3_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(mp3_path),
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-",
    ])
    return np.frombuffer(raw, dtype=np.float32).copy()

def write_wav_16bit(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE):
    peak = float(np.max(np.abs(samples))) if samples.size else 1.0
    normalized = samples * (0.92 / peak) if peak > 1e-4 else samples
    pcm16 = np.clip(normalized * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())

def _fmt_srt_time(seconds: float) -> str:
    milliseconds = int(round(max(0.0, seconds) * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"

def _chunk_caption_line(text: str, start_t: float, end_t: float, max_words: int = 5) -> list[dict]:
    words = text.split()
    if not words or end_t <= start_t:
        return []
    groups = [words[i:i + max_words] for i in range(0, len(words), max_words)]
    weights = [len(g) for g in groups]
    duration = end_t - start_t
    chunks = []
    cursor = start_t
    for i, (group, weight) in enumerate(zip(groups, weights)):
        end = end_t if i == len(groups) - 1 else cursor + duration * weight / sum(weights)
        chunks.append({"start": round(cursor, 3), "end": round(end, 3), "text": " ".join(group)})
        cursor = end
    return chunks

def _load_fact_pack(topic_id: str) -> dict:
    fact_path = Path(f"facts/{topic_id}.json")
    if not fact_path.exists():
        raise FileNotFoundError(f"Fact pack not found: {fact_path}")
    return json.loads(fact_path.read_text(encoding="utf-8"))

def _load_episode(topic_id: str) -> dict:
    episode_path = Path(f"episodes/{topic_id}.json")
    if not episode_path.exists():
        raise FileNotFoundError(f"Episode not found: {episode_path}")
    return json.loads(episode_path.read_text(encoding="utf-8"))

def _validate_episode(episode: dict, fact_pack: dict) -> dict:
    """Validate episode against schema and fact pack."""
    # Check all claim_ids reference valid sources
    claim_ids = {c["claim_id"] for c in fact_pack.get("sources", [])}
    for beat in episode.get("beats", []):
        for claim_id in beat.get("claim_ids", []):
            if claim_id not in claim_ids:
                raise ValueError(f"Beat {beat['id']} references unknown claim_id: {claim_id}")
    
    # Validate actions
    for beat in episode.get("beats", []):
        for action in beat.get("actions", []):
            if action.get("type") not in VALID_ACTIONS:
                raise ValueError(f"Invalid action type: {action.get('type')} in beat {beat['id']}")
    
    return episode

def _load_used_topics(path: Path) -> list[str]:
    if not path.exists():
        return []
    topics = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(topics, list) or not all(isinstance(t, str) for t in topics):
        raise ValueError(f"{path} must contain a JSON list of strings.")
    return topics

async def _synthesize_narration(beats: list[dict], voice: str, work_dir: Path) -> tuple[np.ndarray, list[dict]]:
    """Synthesize narration for all beats, return combined audio and caption timing."""
    work_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    cursor = 0.0
    
    for i, beat in enumerate(beats):
        text = beat.get("narration", "").strip()
        if not text:
            continue
        
        mp3_file = work_dir / f"beat_{i:02d}.mp3"
        await synth_line_mp3(text, voice, "+0%", mp3_file)
        pcm = decode_mono_pcm(mp3_file)
        if not pcm.size:
            raise RuntimeError(f"TTS returned no audio for beat {beat['id']}.")
        
        start = max(0.0, cursor)
        end = start + len(pcm) / SAMPLE_RATE
        clips.append((beat, pcm, start, end))
        cursor = end + 0.1  # small gap between beats
    
    if not clips:
        raise ValueError("No narration audio generated.")
    
    return clips

def build_audio_and_captions(beats: list[dict], voice: str, work_dir: Path) -> tuple[np.ndarray, list[dict]]:
    clips = asyncio.run(_synthesize_narration(beats, voice, work_dir))
    
    total_duration = clips[-1][3] + 0.5
    total_samples = int(np.ceil(total_duration * SAMPLE_RATE))
    
    track = np.zeros(total_samples, dtype=np.float32)
    captions = []
    
    for beat, pcm, start, end in clips:
        start_sample = int(round(start * SAMPLE_RATE))
        end_sample = min(total_samples, start_sample + len(pcm))
        track[start_sample:end_sample] += pcm[:end_sample - start_sample]
        
        # Generate caption chunks for this beat
        captions.extend(_chunk_caption_line(beat["narration"], start, end))
    
    return track, captions

def write_srt(captions: list[dict], srt_path: Path):
    blocks = [
        f"{i}\n{fmt_srt_time(c['start'])} --> {fmt_srt_time(c['end'])}\n{c['text']}\n"
        for i, c in enumerate(captions, 1)
    ]
    srt_path.write_text("\n".join(blocks), encoding="utf-8")

def fmt_srt_time(seconds: float) -> str:
    milliseconds = int(round(max(0.0, seconds) * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"

def build_video(topic_id: str, language: str = "en", output_path: Path = None, 
                blender_samples: int = 64, blender_denoise: bool = True) -> dict:
    """Build complete explainer video for a topic."""
    
    fact_pack = _load_fact_pack(topic_id)
    episode = _load_episode(topic_id)
    episode = _validate_episode(episode, fact_pack)
    
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate assets if needed (run Blender script)
    assets_dir = ROOT / "assets"
    for asset in episode.get("assets", []):
        asset_path = assets_dir / asset["uri"]
        if not asset_path.exists():
            print(f"[Assets] Generating {asset['id']}...")
            subprocess.run([
                sys.executable, str(ROOT / "scripts" / "generate_assets.py"), 
                asset["id"]
            ], check=True, cwd=str(ROOT))
    
    # Synthesize narration and captions
    voice = VOICE_PRESETS.get(language, VOICE_PRESETS["en"])["narrator"]
    print(f"[TTS] Synthesizing narration with {voice}...")
    track, captions = build_audio_and_captions(episode["beats"], voice, WORK_DIR)
    
    # Write master WAV
    wav_path = WORK_DIR / "narration_master.wav"
    write_wav_16bit(wav_path, track)
    
    # Write SRT
    srt_path = Path("subs.srt")
    write_srt(captions, srt_path)
    
    # Render video with Blender
    print("[Blender] Rendering frames...")
    frames_dir = render_episode(
        episode_json=Path(f"episodes/{topic_id}.json"),
        output_dir=WORK_DIR / "render",
        resolution=(1080, 1920),
        fps=episode.get("fps", 30),
        engine="CYCLES",
        device="CPU",
        samples=blender_samples,
        denoising=blender_denoise
    )
    
    # Encode video with FFmpeg
    if output_path is None:
        output_path = Path(f"final_{topic_id}.mp4")
    
    fps = episode.get("fps", 30)
    frame_pattern = frames_dir / "frame_%04d.png"
    duration = max(b["start"] + b["duration"] for b in episode["beats"])
    
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(fps),
        "-i", str(frame_pattern),
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{duration:.3f}",
        "-movflags", "+faststart",
        str(output_path)
    ]
    
    print("[FFmpeg] Encoding video...")
    subprocess.run(cmd, check=True)
    
    # Prepare metadata for YouTube
    meta = {
        "video_file": str(output_path),
        "srt_file": str(srt_path),
        "language": language,
        "youtube_title": fact_pack.get("title", episode["title"])[:100],
        "youtube_description": (
            f"{fact_pack.get('description', '')}\n\n"
            f"Sources:\n" + 
            "\n".join(f"- {s['source_title']}: {s['source_url']}" for s in fact_pack.get("sources", [])) +
            f"\n\n{fact_pack.get('disclaimer', '')}\n\n"
            f"#Shorts #Science #Education #{fact_pack.get('niche', '').title()}"
        )[:4900],
        "youtube_tags": ["shorts", "science", "education", fact_pack.get("niche", ""), "animation", "3d"][:15],
        "topic_id": topic_id,
        "claim_ids": [c["claim_id"] for c in fact_pack.get("sources", [])]
    }
    
    Path("video_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    
    print(f"[Done] Video: {output_path} ({duration:.1f}s)")
    return meta

def main():
    parser = argparse.ArgumentParser(description="Build 3D explainer science shorts")
    parser.add_argument("--topic", required=True, help="Topic ID (e.g., mdi_inhaler, earth_seasons, cell_biology)")
    parser.add_argument("--lang", default=os.getenv("EXPLAINER_LANGUAGE", "en"), choices=["en"])
    parser.add_argument("--blender-samples", type=int, default=64)
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    
    build_video(
        topic_id=args.topic,
        language=args.lang,
        output_path=Path(args.out) if args.out else None,
        blender_samples=args.blender_samples,
        blender_denoise=not args.no_denoise
    )

if __name__ == "__main__":
    main()