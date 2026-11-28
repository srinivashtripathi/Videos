import re
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    concatenate_videoclips,
)
from moviepy.video import fx as vfx


ROOT = Path(__file__).resolve().parent
CANVAS = (1080, 1920)


def parse_srt(path: Path):
    entries = []
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", text.strip())
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3:
            continue
        stamp = lines[1]
        match = re.match(
            r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})",
            stamp,
        )
        if not match:
            continue

        def seconds(value):
            h, m, s = value.replace(",", ".").split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)

        entries.append((seconds(match.group(1)), seconds(match.group(2)), " ".join(lines[2:])))
    return entries


def subtitle_groups(entries, words_per_group=5):
    groups = []
    for i in range(0, len(entries), words_per_group):
        chunk = entries[i:i + words_per_group]
        if chunk:
            groups.append((chunk[0][0], chunk[-1][1], " ".join(e[2] for e in chunk)))
    return groups


def find_hindi_font():
    candidates = [
        r"C:\Windows\Fonts\Nirmala.ttf",
        r"C:\Windows\Fonts\NirmalaS.ttf",
        r"C:\Windows\Fonts\NirmalaB.ttf",
        r"C:\Windows\Fonts\seguiemj.ttf",
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def draw_subtitle(text, size=58):
    font_path = find_hindi_font()
    font = ImageFont.truetype(font_path, size=size) if font_path else ImageFont.load_default()
    line_width = 940
    words = text.split()
    lines, line = [], []
    for word in words:
        trial = " ".join(line + [word])
        bbox = ImageDraw.Draw(Image.new("RGBA", (10, 10))).multiline_textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] > line_width and line:
            lines.append(" ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        lines.append(" ".join(line))

    dummy = Image.new("RGBA", (line_width, 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.multiline_textbbox((0, 0), "\n".join(lines), font=font, spacing=14)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 28, 18
    canvas = Image.new("RGBA", (tw + pad_x * 2, th + pad_y * 2), (18, 25, 38, 205))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((0, 0, canvas.width - 1, canvas.height - 1), radius=26, fill=(18, 25, 38, 205))
    draw.multiline_text(
        (pad_x - bbox[0], pad_y - bbox[1]),
        "\n".join(lines),
        font=font,
        fill=(255, 255, 255, 255),
        spacing=14,
        align="center",
        stroke_width=1,
        stroke_fill=(255, 255, 255, 100),
    )
    return np.asarray(canvas)


def build_scene(index, duration):
    image_path = ROOT / f"scene_{index}.jpg"
    base = ImageClip(str(image_path)).set_duration(duration)
    base = base.resize(CANVAS)
    direction = 1 if index % 2 else -1

    def moving_frame(get_frame, t):
        frame = get_frame(t).copy()
        h, w, _ = frame.shape

        zoom = 1.06 + 0.035 * (t / duration)
        zoomed_w, zoomed_h = int(w * zoom), int(h * zoom)
        import cv2
        zoomed = cv2.resize(frame, (zoomed_w, zoomed_h), interpolation=cv2.INTER_LANCZOS4)
        progress = t / max(duration, 0.01)
        max_x = zoomed_w - w
        x = int(max_x * (0.5 + 0.5 * direction * np.sin(progress * np.pi)))
        y = int((zoomed_h - h) * (0.5 + 0.18 * np.sin(t * 1.4 + index)))
        return zoomed[y:y + h, x:x + w]

    scene = base.fl(moving_frame)
    rng = np.random.default_rng(300 + index)
    particles = rng.uniform(0, 1, (34, 5))
    particles[:, 0] *= CANVAS[0]
    particles[:, 1] *= CANVAS[1]

    def add_effects(get_frame, t):
        frame = get_frame(t).copy()
        h, w, _ = frame.shape
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
        vignette = np.clip((dist - 0.48) * 0.55, 0, 0.18)
        frame = frame.astype(np.float32) * (1 - vignette[..., None])

        for px, py, vx, vy, phase in particles:
            x = int((px + vx * 150 * t + 12 * np.sin(t * 2 + phase * 10)) % w)
            y = int((py - vy * 260 * t + h) % h)
            radius = 4 + int(3 * (0.5 + 0.5 * np.sin(t * 3 + phase * 8)))
            y0, y1 = max(0, y - radius), min(h, y + radius)
            x0, x1 = max(0, x - radius), min(w, x + radius)
            patch = frame[y0:y1, x0:x1]
            glow = 0.65 + 0.35 * np.sin(t * 4 + phase * 8)
            patch[:] = patch * (1 - 0.38 * glow) + np.array([255, 224, 130]) * (0.38 * glow)

        return np.clip(frame, 0, 255).astype(np.uint8)

    return scene.fl(add_effects)


def main():
    audio_path = ROOT / "audio_hi.mp3"
    srt_path = ROOT / "subs_hi.srt"
    if not audio_path.exists():
        raise FileNotFoundError(f"Missing voiceover: {audio_path}")

    voice = AudioFileClip(str(audio_path))
    scene_duration = voice.duration / 7
    clips = []
    for i in range(1, 8):
        scene = build_scene(i, scene_duration)
        if i > 1:
            scene = scene.crossfadein(0.28)
        clips.append(scene)

    video = concatenate_videoclips(clips, method="compose", padding=-0.28)
    video = video.set_duration(voice.duration)

    entries = parse_srt(srt_path)
    subtitle_clips = []
    for start, end, text in subtitle_groups(entries, words_per_group=4):
        overlay = draw_subtitle(text)
        subtitle = ImageClip(overlay, transparent=True)
        subtitle = subtitle.set_start(start).set_end(end).set_position(("center", 1585))
        fade = min(0.12, max(0.01, (end - start) / 4))
        subtitle = subtitle.crossfadein(fade).crossfadeout(fade)
        subtitle_clips.append(subtitle)

    final = CompositeVideoClip([video] + subtitle_clips, size=CANVAS)
    final = final.set_audio(voice)
    final.write_videofile(
        str(ROOT / "final_hindi_short.mp4"),
        fps=30,
        codec="libx264",
        audio_codec="aac",
        preset="medium",
        bitrate="10M",
        threads=4,
    )
    final.close()
    voice.close()
    print(ROOT / "final_hindi_short.mp4")


if __name__ == "__main__":
    main()
