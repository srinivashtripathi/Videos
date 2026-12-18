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

from engines.comic_dialogue_renderer import render_comic_dialogue_video
from scripts.local_llm import generate_banter_plan

FPS = 30
SAMPLE_RATE = 16000
WORK_DIR = Path("build_comic")
USED_FILE = Path("used_topics.json")

VOICE_PRESETS = {
    "en": {"left": "en-US-AndrewNeural", "right": "en-US-AriaNeural"},
    "hi": {"left": "hi-IN-MadhurNeural", "right": "hi-IN-SwaraNeural"},
}
VALID_EXPRS = {
    "neutral", "happy_closed", "wince", "shocked", "angry", "annoyed", "worried",
    "sad", "smirk", "excited", "curious", "kissy", "grit_teeth",
}
VALID_POSES = {"idle", "gesture", "defensive", "point_up", "point_forward", "chin_think", "shrug"}
VALID_CAMERAS = {"wide", "wide_pullback", "closeup_left", "closeup_right"}


async def synth_line_mp3(text: str, voice: str, rate: str, out_mp3: Path) -> None:
    await edge_tts.Communicate(text, voice=voice, rate=rate).save(str(out_mp3))


def decode_mono_pcm(mp3_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(mp3_path),
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-",
    ])
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_wav_16bit(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    peak = float(np.max(np.abs(samples))) if samples.size else 1.0
    normalized = samples * (0.92 / peak) if peak > 1e-4 else samples
    pcm16 = np.clip(normalized * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def rms_per_frame(samples: np.ndarray, total_frames: int, fps: int = FPS, sr: int = SAMPLE_RATE) -> list[float]:
    amplitudes = []
    for frame in range(total_frames):
        start = int(frame * sr / fps)
        end = int((frame + 1) * sr / fps)
        segment = samples[start:end]
        amplitudes.append(float(np.sqrt(np.mean(segment ** 2))) if segment.size else 0.0)
    peak = max(amplitudes, default=0.0)
    if peak < 1e-5:
        return [0.0] * total_frames
    return [round(min(1.0, amplitude / peak), 3) for amplitude in amplitudes]


def _fmt_srt_time(seconds: float) -> str:
    milliseconds = int(round(max(0.0, seconds) * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def _chunk_caption_line(text: str, start_t: float, end_t: float, speaker: str, max_words: int = 5) -> list[dict]:
    words = text.split()
    if not words or end_t <= start_t:
        return []
    groups = [words[index : index + max_words] for index in range(0, len(words), max_words)]
    weights = [len(group) for group in groups]
    duration = end_t - start_t
    chunks = []
    cursor = start_t
    for index, (group, weight) in enumerate(zip(groups, weights)):
        end = end_t if index == len(groups) - 1 else cursor + duration * weight / sum(weights)
        chunks.append({"start": round(cursor, 3), "end": round(end, 3), "text": " ".join(group), "speaker": speaker})
        cursor = end
    return chunks


def _sanitize_choice(value: object, valid: set[str], fallback: str) -> str:
    clean = str(value or "").strip().lower()
    return clean if clean in valid else fallback


def _sanitize_rate(value: object) -> str:
    match = re.fullmatch(r"([+-])(\d{1,2})%", str(value or "").strip())
    if not match:
        return "+8%"
    return f"{match.group(1)}{min(20, int(match.group(2)))}%"


def _safe_gap(value: object) -> float:
    try:
        gap = float(value)
    except (TypeError, ValueError):
        gap = 0.16
    return max(-0.18, min(0.65, gap))


async def _synthesize_clips(lines: list[dict], voices: dict[str, str], work_dir: Path) -> list[tuple[dict, np.ndarray, float, float]]:
    clips = []
    cursor = 0.08
    for index, line in enumerate(lines):
        text = str(line.get("text", "")).strip()
        if not text:
            continue
        speaker = "right" if str(line.get("speaker", "left")).lower() == "right" else "left"
        mp3_file = work_dir / f"line_{index:02d}_{speaker}.mp3"
        await synth_line_mp3(text, voices[speaker], _sanitize_rate(line.get("rate")), mp3_file)
        pcm = decode_mono_pcm(mp3_file)
        if not pcm.size:
            raise RuntimeError(f"TTS returned no audio for dialogue line {index + 1}.")
        start = max(0.0, cursor)
        end = start + len(pcm) / SAMPLE_RATE
        clips.append((line, pcm, start, end))
        cursor = end + _safe_gap(line.get("gap_after"))
    if not clips:
        raise ValueError("The storyboard contains no non-empty dialogue lines.")
    return clips


def build_audio_and_timeline(plan: dict, lang: str, show_captions: bool, work_dir: Path | None = None) -> tuple[dict, Path, list[dict]]:
    voices = {
        "left": os.getenv("VOICE_LEFT", VOICE_PRESETS.get(lang, VOICE_PRESETS["en"])["left"]),
        "right": os.getenv("VOICE_RIGHT", VOICE_PRESETS.get(lang, VOICE_PRESETS["en"])["right"]),
    }
    work_dir = work_dir or WORK_DIR
    work_dir.mkdir(parents=True, exist_ok=True)
    clips = asyncio.run(_synthesize_clips(plan["lines"], voices, work_dir))
    if not clips:
        raise ValueError("The storyboard contains no non-empty dialogue lines.")
    total_duration = clips[-1][3] + 0.35
    total_samples = int(np.ceil(total_duration * SAMPLE_RATE))
    total_frames = int(np.ceil(total_duration * FPS))
    track_left = np.zeros(total_samples, dtype=np.float32)
    track_right = np.zeros(total_samples, dtype=np.float32)
    beats = []
    captions = []

    for index, (line, pcm, start, end) in enumerate(clips):
        speaker = "right" if str(line.get("speaker", "left")).lower() == "right" else "left"
        start_sample = int(round(start * SAMPLE_RATE))
        end_sample = min(total_samples, start_sample + len(pcm))
        track = track_right if speaker == "right" else track_left
        track[start_sample:end_sample] += pcm[: end_sample - start_sample]
        camera = _sanitize_choice(line.get("camera"), VALID_CAMERAS, "wide")
        beat_end = clips[index + 1][2] if index + 1 < len(clips) else total_duration
        beats.append({
            "start": round(start if index else 0.0, 3),
            "end": round(max(start + 0.1, beat_end), 3),
            "speaker": speaker,
            "camera": camera,
            "left_expr": _sanitize_choice(line.get("left_expr"), VALID_EXPRS, "neutral"),
            "right_expr": _sanitize_choice(line.get("right_expr"), VALID_EXPRS, "neutral"),
            "left_pose": _sanitize_choice(line.get("left_pose"), VALID_POSES, "idle"),
            "right_pose": _sanitize_choice(line.get("right_pose"), VALID_POSES, "idle"),
            "show_sign_inset": camera == "wide",
        })
        caption_end = min(end, clips[index + 1][2] - 0.02) if index + 1 < len(clips) else end
        if caption_end > start:
            captions.extend(_chunk_caption_line(str(line["text"]).strip(), start, caption_end, speaker))

    wav_path = work_dir / "dialogue_master.wav"
    write_wav_16bit(wav_path, track_left + track_right)
    spec = {
        "fps": FPS, "total_frames": total_frames, "theme": plan.get("theme", "red_car_sunset"),
        "pov_text": plan.get("pov_text", "Pov: wait till the end 🤣"),
        "sign_text": plan.get("sign_text", "BOULEVARD|ST"), "show_captions": show_captions,
        "captions": captions, "beats": beats,
        "amp_left": rms_per_frame(track_left, total_frames), "amp_right": rms_per_frame(track_right, total_frames),
    }
    return spec, wav_path, captions


def write_srt(captions: list[dict], srt_path: Path) -> None:
    blocks = [
        f"{index}\n{_fmt_srt_time(caption['start'])} --> {_fmt_srt_time(caption['end'])}\n{caption['text']}\n"
        for index, caption in enumerate(captions, start=1)
    ]
    srt_path.write_text("\n".join(blocks), encoding="utf-8")


def _load_used_topics(path: Path) -> list[str]:
    if not path.exists():
        return []
    topics = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(topics, list) or not all(isinstance(topic, str) for topic in topics):
        raise ValueError(f"{path} must contain a JSON list of strings.")
    return topics


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Qwen3 + 2D vector stickman comedy Shorts builder")
    parser.add_argument("--lang", default=os.getenv("SHORT_LANGUAGE", "hi"), choices=["hi", "en"])
    parser.add_argument("--theme", default=os.getenv("COMIC_THEME", "red_car_sunset"), choices=["red_car_sunset", "cafe_booth"])
    parser.add_argument("--llm-preset", default=os.getenv("LOCAL_LLM_PRESET", "4b"), choices=["4b", "1.7b"])
    parser.add_argument("--script-json", default="", help="Use a hand-written JSON dialogue plan instead of the LLM")
    parser.add_argument("--inset-video", default="", help="Optional MP4 looped inside the road sign on wide shots")
    parser.add_argument("--no-captions", action="store_true", help="Disable burned-in captions; subs.srt is still generated")
    parser.add_argument("--out", default="final_short.mp4")
    args = parser.parse_args()

    used = _load_used_topics(USED_FILE)
    if args.script_json:
        script_path = Path(args.script_json)
        if not script_path.is_file():
            parser.error(f"Script JSON not found: {script_path}")
        plan = json.loads(script_path.read_text(encoding="utf-8"))
    else:
        plan = generate_banter_plan(args.lang, args.theme, used_topics=used, preset_key=args.llm_preset)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "last_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    spec, wav_path, captions = build_audio_and_timeline(plan, args.lang, show_captions=not args.no_captions)
    write_srt(captions, Path("subs.srt"))
    render_comic_dialogue_video(
        spec=spec, audio_wav=wav_path, out_mp4=Path(args.out),
        inset_video=Path(args.inset_video) if args.inset_video else None,
    )
    Path("video_meta.json").write_text(json.dumps({
        "video_file": args.out, "srt_file": "subs.srt", "language": args.lang,
        "youtube_title": plan["youtube_title"], "youtube_description": plan["youtube_description"],
        "youtube_tags": plan.get("youtube_tags", ["shorts", "comedy", "animation"]),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.script_json:
        used.append(plan["topic"])
        USED_FILE.write_text(json.dumps(used, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Title='{plan['youtube_title']}' | Duration={spec['total_frames'] / FPS:.1f}s | Output={args.out}")


if __name__ == "__main__":
    main()
