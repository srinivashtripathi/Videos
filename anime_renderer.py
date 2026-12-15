"""Original cel-colored, multi-character limited animation; no Blender or image API."""

import argparse
from array import array
from bisect import bisect_right
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from PIL import Image, ImageDraw, ImageOps

from moral_story import FFMPEG, probe, validate_encoded_duration

SIZE = (1280, 720)
FPS = 12
INK = "#263344"
COLORS = {
    "teal": ("#258b91", "#155368", "#ffe4af"),
    "saffron": ("#e6a544", "#a25535", "#fff0cb"),
    "indigo": ("#6267a5", "#363660", "#d9e8ef"),
    "rose": ("#c46e86", "#813e63", "#ffe0bb"),
}
EYE_COLORS = {"brown": "#72503e", "teal": "#4d747b", "amber": "#a66e35", "violet": "#675b98"}
LOCATION_SKIES = {
    "village": ((104, 191, 229), (249, 226, 160)),
    "forest": ((106, 190, 169), (193, 222, 141)),
    "market": ((245, 166, 135), (250, 219, 168)),
    "home": ((194, 151, 192), (252, 214, 178)),
    "river": ((113, 196, 226), (190, 226, 217)),
    "field": ((250, 191, 102), (237, 226, 150)),
}
HAIR_COLORS = {"teal": "#30334c", "saffron": "#68443a", "indigo": "#302d5d", "rose": "#753953"}


def background(scene):
    location = scene["location"]
    day_sky = LOCATION_SKIES[location]
    time_sky = {
        "day": ((110, 185, 218), (240, 233, 188)),
        "sunset": ((94, 103, 158), (255, 190, 132)),
        "night": ((21, 33, 65), (76, 96, 123)),
    }[scene["time_of_day"]]
    amount = {"day": 0.0, "sunset": 0.35, "night": 0.78}[scene["time_of_day"]]
    sky = tuple(
        tuple(round(base * (1 - amount) + tint * amount) for base, tint in zip(day, evening))
        for day, evening in zip(day_sky, time_sky)
    )
    image = Image.new("RGB", SIZE)
    draw = ImageDraw.Draw(image)
    for y in range(720):
        blend = min(1, y / 570)
        draw.line((0, y, 1280, y), fill=tuple(round(a + (b - a) * blend) for a, b in zip(*sky)))
    draw.ellipse((945, 75, 1040, 170), fill="#fff2c3")
    for offset, color in ((0, "#8bacb4"), (110, "#668d98"), (230, "#477581")):
        draw.polygon([(-100, 470 + offset // 4), (160, 235 + offset // 3),
                      (390, 400), (650, 200 + offset // 3), (930, 390),
                      (1130, 270), (1400, 455), (1400, 720), (-100, 720)], fill=color)
    draw.rectangle((0, 485, 1280, 720), fill="#a2ad75")
    location = scene["location"]

    def tree(x, y, scale=1):
        draw.polygon([(x - 12 * scale, y), (x + 12 * scale, y),
                      (x + 7 * scale, y - 180 * scale), (x - 7 * scale, y - 180 * scale)], fill="#685348")
        for dx, dy, r, color in ((-45, -165, 75, "#38675d"), (40, -180, 85, "#427766"),
                                  (0, -235, 78, "#578872"), (-20, -235, 46, "#6b9a7a")):
            draw.ellipse((x + (dx-r)*scale, y + (dy-r)*scale,
                          x + (dx+r)*scale, y + (dy+r)*scale), fill=color)

    def house(x, y, scale=1):
        draw.rectangle((x, y, x + 250*scale, y + 180*scale), fill="#edd6a4", outline=INK, width=3)
        draw.polygon([(x-28*scale, y), (x+125*scale, y-105*scale),
                      (x+278*scale, y)], fill="#a15f54", outline=INK)
        draw.polygon([(x+125*scale, y-105*scale), (x+278*scale, y),
                      (x+210*scale, y), (x+110*scale, y-88*scale)], fill="#804e4e")
        draw.rectangle((x+100*scale, y+65*scale, x+155*scale, y+180*scale), fill="#594f51")
        for dx in (30, 185):
            draw.rectangle((x+dx*scale, y+60*scale, x+(dx+38)*scale, y+110*scale), fill="#77aab4", outline=INK, width=2)

    if location in ("village", "market"):
        house(65, 315, 0.9)
        house(855, 285, 1.15)
        draw.polygon([(570, 465), (690, 465), (1000, 720), (180, 720)], fill="#dfc49a")
        if location == "market":
            for x, color in ((40, "#b86665"), (850, "#548f95")):
                draw.rectangle((x+15, 390, x+340, 540), fill="#b68e64", outline=INK, width=3)
                draw.rectangle((x+15, 260, x+26, 540), fill="#6c5a51")
                draw.rectangle((x+325, 260, x+337, 540), fill="#6c5a51")
                for stripe in range(7):
                    draw.polygon([(x+stripe*50, 260), (x+(stripe+1)*50, 260),
                                  (x+(stripe+1)*50+18, 330), (x+stripe*50-10, 330)],
                                 fill=color if stripe % 2 else "#f2dfb6")
                for item in range(9):
                    px = x+45+item*30
                    draw.ellipse((px, 370-(item % 2)*12, px+24, 398), fill="#dca754", outline="#9e6843")
            draw.line((55, 205, 1225, 205), fill="#a56469", width=4)
            for index, x in enumerate(range(75, 1230, 170)):
                draw.polygon(
                    [(x, 207), (x+24, 207), (x+12, 226)],
                    fill=("#f3d16f", "#ef9aa2", "#a9d8ce")[index % 3],
                )
        tree(690, 460, 0.7)
    elif location == "forest":
        draw.polygon([(540, 460), (690, 460), (950, 720), (200, 720)], fill="#bcaa7c")
        for x, y, scale in ((30, 570, 1.5), (230, 470, 1.0), (1060, 500, 1.2), (1250, 580, 1.7)):
            tree(x, y, scale)
        for x in range(10, 1280, 90):
            draw.ellipse((x, 600 + (x % 60), x+45, 645+(x % 60)), fill="#648a65")
        for x, y, color in ((145, 605, "#f3d16f"), (345, 570, "#ef9aa2"),
                            (875, 620, "#f4e8a4"), (1110, 575, "#eaa9d0")):
            draw.ellipse((x-8, y-8, x+8, y+8), fill=color)
    elif location == "river":
        draw.polygon([(690, 465), (890, 465), (1280, 720), (460, 720)], fill="#6aa8b2")
        for y in range(500, 720, 30):
            draw.line((690-(y-465)//2, y, 880+(y-465), y), fill="#bbd9cc", width=2)
        tree(160, 480, 1.0)
        draw.ellipse((1050, 480, 1220, 540), fill="#a7b3a5")
    elif location == "field":
        for row in range(6):
            y = 480+row*40
            draw.polygon([(0, y), (1280, y+12), (1280, y+32), (0, y+20)], fill="#879752" if row % 2 else "#c0aa5e")
            for x in range(0, 1280, 45):
                draw.line((x, y+22, x+4, y-10), fill="#e2cc7a", width=3)
                draw.line((x+4, y, x-6, y-8), fill="#eee09d", width=3)
        house(950, 350, 0.55)
        for x in range(35, 1280, 120):
            draw.ellipse((x, 515+(x % 3)*18, x+16, 531+(x % 3)*18), fill="#f4d676")
    else:
        draw.rectangle((0, 0, 1280, 540), fill="#c6a889")
        for y in range(540, 720, 35):
            draw.rectangle((0, y, 1280, y+32), fill="#a18069")
        draw.rectangle((120, 80, 460, 350), fill="#655c59", outline=INK, width=6)
        draw.rectangle((135, 95, 445, 335), fill=sky[0])
        draw.line((290, 90, 290, 340), fill="#e6cc9f", width=10)
        draw.line((130, 215, 450, 215), fill="#e6cc9f", width=10)
        draw.polygon([(100, 70), (205, 70), (160, 355), (95, 355)], fill="#d88978")
        draw.polygon([(370, 70), (475, 70), (480, 355), (415, 355)], fill="#d88978")
        draw.rectangle((890, 180, 1150, 500), fill="#765e54", outline=INK, width=3)
        for y in (250, 350, 450):
            draw.line((900, y, 1140, y), fill="#c3a47b", width=10)
            for x in range(910, 1120, 35):
                draw.rectangle((x, y-60, x+22, y-6), fill="#587e84" if x % 2 else "#c88a60")
    return image


def actor_image(character, actor, progress, seconds, mouth=0, speaking=False):
    scale = 2
    image = Image.new("RGBA", (320*scale, 560*scale))
    draw = ImageDraw.Draw(image)
    base, shade, trim = COLORS[character["palette"]]

    def polygon(points, fill, outline=INK, width=2):
        draw.polygon([(round(x*scale), round(y*scale)) for x, y in points], fill=fill)
        if outline:
            draw.line([(round(x*scale), round(y*scale)) for x, y in (*points, points[0])],
                      fill=outline, width=width*scale, joint="curve")

    def ellipse(box, fill, outline=INK, width=2):
        draw.ellipse(tuple(round(v*scale) for v in box), fill=fill, outline=outline, width=width*scale)

    def line(points, fill=INK, width=3):
        draw.line([(round(x*scale), round(y*scale)) for x, y in points], fill=fill, width=width*scale, joint="curve")

    skin, shadow = "#efc3a1", "#d99b88"
    hair_color = HAIR_COLORS[character["palette"]]
    long_hair = character["hair"] in ("long", "bun")
    if long_hair:
        polygon([(101, 80), (88, 130), (82, 245), (235, 245), (226, 105), (203, 70)], hair_color)
    swing = math.sin(seconds*4) * 13 if actor["action"] == "walk" else 0
    for x, offset in ((125, swing), (195, -swing)):
        polygon([(x-22, 370), (x+22, 370), (x+19+offset, 515), (x-21+offset, 515)], "#37465b")
        polygon([(x-23+offset, 505), (x+21+offset, 505), (x+30+offset, 535), (x-30+offset, 535)], "#594e55")
    polygon([(112, 208), (207, 208), (233, 376), (87, 376)], base)
    polygon([(189, 213), (207, 208), (233, 376), (189, 376), (173, 307)], shade, None)
    polygon([(112, 208), (160, 249), (207, 208), (188, 200), (135, 200)], trim)
    polygon([(102, 329), (218, 329), (222, 349), (98, 349)], trim)
    line([(120, 270), (110, 316)], shade, 3)
    line([(182, 288), (200, 318)], shade, 3)
    ellipse((139, 162, 181, 220), skin)
    polygon([(140, 171), (181, 171), (174, 193), (144, 186)], shadow, None)
    beat = math.sin(math.pi * min(1, progress * 1.8)) ** 2
    action = actor["action"]
    emotion = actor["emotion"]
    left_hand = (81 + math.sin(seconds*2)*4, 328)
    right_hand = (238, 328)
    if action == "offer":
        right_hand = (240 + 33*min(progress*3, 1), 270)
    elif action == "think":
        right_hand = (184, 176 + math.sin(seconds*2)*2)
    elif action == "react":
        if emotion == "sad":
            left_hand, right_hand = (98, 345), (222, 345)
        elif emotion == "surprised":
            left_hand, right_hand = (115-20*beat, 270-95*beat), (205+20*beat, 270-95*beat)
        else:
            left_hand, right_hand = (88, 335), (249, 280-80*beat)
    elif action == "talk":
        right_hand = (245+14*math.sin(seconds*2), 270-20*math.sin(seconds*2))
    elif action == "walk":
        left_hand, right_hand = (85-swing, 325), (235+swing, 325)
    for shoulder, hand, elbow in (
        ((113, 227), left_hand, (87, (230+left_hand[1])/2)),
        ((207, 227), right_hand, (235, (230+right_hand[1])/2)),
    ):
        line([shoulder, elbow, hand], INK, 27)
        line([shoulder, elbow, hand], base, 22)
        ellipse((hand[0]-11, hand[1]-10, hand[0]+11, hand[1]+13), skin, width=1)
    ellipse((100, 105, 121, 145), skin)
    ellipse((200, 105, 221, 145), skin)
    polygon([(111, 85), (135, 64), (187, 67), (210, 92), (205, 151),
             (186, 178), (161, 190), (137, 180), (114, 151)], skin)
    polygon([(199, 98), (210, 92), (205, 151), (186, 178), (161, 190),
             (176, 169), (190, 140)], shadow, None)
    blink = seconds % 4.7 > 4.5
    for x in (136, 184):
        if blink:
            line([(x-15, 128), (x, 131), (x+14, 127)], width=3)
        else:
            eye_height = 11 if emotion == "angry" else 17
            polygon([(x-17, 122), (x-7, 116), (x+11, 118), (x+17, 126),
                     (x+12, 129+eye_height), (x-10, 130+eye_height)], "#fff9ee", width=2)
            iris = EYE_COLORS[character["eye_color"]]
            ellipse((x-8, 118, x+10, 131+eye_height), iris, width=1)
            ellipse((x-4, 121, x+5, 135+eye_height/2), "#243443", width=1)
            ellipse((x-5, 120, x+1, 126), "#ffffff", outline=None)
            line([(x-18, 122), (x-7, 116), (x+12, 118), (x+18, 124)], width=3)
        tilt = 6 if emotion == "angry" else (-5 if emotion in ("sad", "surprised") else 0)
        line([(x-15, 107-tilt), (x+13, 108+tilt)], hair_color, 3)
    line([(160, 137), (156, 151), (162, 153)], "#b67c74", 2)
    if mouth > 0.1 and (action == "talk" or speaking):
        ellipse((150, 161, 170, 165+mouth*17), "#793e51", width=1)
        ellipse((154, 168+mouth*7, 166, 170+mouth*13), "#df8d92", outline=None)
    elif emotion == "surprised":
        ellipse((154, 162, 166, 176), "#793e51", width=1)
    elif emotion in ("sad", "angry"):
        line([(150, 171), (160, 167), (172, 171)], width=2)
    else:
        line([(149, 163), (158, 168), (169, 166), (174, 162)], "#a15862", 2)
    polygon([(106, 113), (97, 88), (110, 54), (130, 57), (146, 36),
             (175, 46), (203, 47), (220, 76), (215, 122), (197, 92),
             (178, 113), (182, 78), (151, 110), (149, 78), (124, 112),
             (126, 87)], hair_color)
    if character["hair"] == "swept":
        polygon([(101, 81), (121, 43), (188, 30), (211, 52), (153, 64), (115, 101)], hair_color)
    elif character["hair"] == "bun":
        ellipse((188, 24, 238, 76), hair_color)
        line([(201, 60), (224, 67)], trim, 4)
    elif character["hair"] == "short":
        line([(118, 63), (147, 50), (178, 53)], "#5a5265", 3)
    else:
        line([(111, 82), (124, 59), (145, 52)], "#5a5265", 3)
    image = image.resize((320, 560), Image.Resampling.LANCZOS)
    # Keep the thinking hand at the chin and carry props in the lowered hand.
    grip_x, grip_y = left_hand if action == "think" else right_hand
    if character["age_group"] == "child":
        child = image.resize((274, 486), Image.Resampling.LANCZOS)
        image = Image.new("RGBA", (320, 560))
        image.paste(child, ((320-child.width)//2, 560-child.height))
        grip_x = (320-child.width)//2 + grip_x * child.width / 320
        grip_y = 560-child.height + grip_y * child.height / 560
    if actor["side"] == "right":
        image = ImageOps.mirror(image)
        grip_x = 320-grip_x
    return image, (grip_x, grip_y)


def prop_image(name):
    image = Image.new("RGBA", (90, 90))
    d = ImageDraw.Draw(image)
    if name in ("coins", "seeds"):
        d.polygon([(22, 20), (67, 20), (59, 38), (76, 77), (65, 86), (18, 85), (10, 72), (29, 38)],
                  fill="#b98761", outline=INK, width=2)
        d.line((27, 38, 63, 38), fill="#5c4d48", width=4)
        for x, y in ((27, 60), (43, 69), (50, 52)):
            d.ellipse((x, y, x+16, y+13), fill="#f3ce6b" if name == "coins" else "#7c915b", outline="#806343", width=2)
    elif name == "book":
        d.polygon([(10, 20), (43, 30), (80, 20), (80, 75), (43, 85), (10, 75)],
                  fill="#f1ddb5", outline=INK, width=3)
        d.line((43, 30, 43, 85), fill="#b08368", width=3)
    elif name == "basket":
        d.arc((10, 4, 80, 75), 180, 360, fill="#7f5a46", width=6)
        d.polygon([(5, 35), (85, 35), (72, 83), (18, 83)], fill="#c69a66", outline=INK, width=2)
        for y in (47, 60, 73):
            d.line((15, y, 77, y), fill="#8d704f", width=2)
    elif name == "lantern":
        d.arc((25, 0, 65, 35), 180, 360, fill=INK, width=5)
        d.rectangle((20, 25, 70, 80), fill="#f3cd73", outline=INK, width=5)
        d.polygon([(20, 25), (45, 13), (70, 25)], fill="#6f6b6b", outline=INK)
        d.ellipse((35, 40, 55, 70), fill="#fff1b1")
    return image


def frame(scene, cast, seconds, duration, mouth=0, base=None, active_speaker=None, camera=None):
    progress = min(1, seconds / max(duration, 0.01))
    image = camera.frame(progress) if camera else (base if base is not None else background(scene)).copy()
    d = ImageDraw.Draw(image)
    if not camera and scene["location"] != "home":
        for cloud in range(3):
            x = (cloud*440 + seconds*7) % 1500-130
            y = 80+cloud*45
            d.ellipse((x, y, x+135, y+25), fill="#e4e5d7")
    actors = scene["actors"]
    poses = []
    for actor in actors:
        x = (330 if actor["side"] == "left" else 780) if len(actors) == 2 else 550
        if actor["action"] == "walk":
            x += (progress-0.5)*130 * (1 if actor["side"] == "left" else -1)
        y = 170+math.sin(seconds*2)*2
        speaking = active_speaker == actor["character"]
        actor_mouth = mouth if speaking or (active_speaker is None and actor["action"] == "talk") else 0
        figure, hand = actor_image(
            cast[actor["character"]], actor, progress, seconds, actor_mouth, speaking,
        )
        if camera:
            shadow = ImageDraw.Draw(image, "RGBA")
            for radius, opacity in ((93, 18), (80, 22), (68, 30)):
                shadow.ellipse((x-radius, y+481-radius/7, x+radius, y+481+radius/7),
                               fill=(34, 29, 49, opacity))
        image.paste(figure, (round(x-160), round(y-55)), figure)
        poses.append((x-160+hand[0], y-55+hand[1]))
    if scene["prop"] != "none":
        x, y = poses[0]
        if actors[0]["action"] == "offer" and len(poses) == 2:
            transfer = max(0, min(1, (progress-0.4)*4))
            x += (poses[1][0]-x)*transfer
            y += (poses[1][1]-y)*transfer - math.sin(transfer*math.pi)*30
        prop = prop_image(scene["prop"])
        image.paste(prop, (round(x-45), round(y-20)), prop)
    if scene["weather"] == "rain":
        overlay = Image.new("RGBA", SIZE, (30, 45, 80, 35))
        rain = ImageDraw.Draw(overlay)
        for drop in range(95):
            x = (drop*163-seconds*80) % 1280
            y = (drop*97+seconds*350) % 720
            rain.line((x, y, x-10, y+24), fill=(200, 221, 237, 130), width=2)
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    if scene["time_of_day"] == "night":
        image = Image.blend(image, Image.new("RGB", SIZE, "#23365f"), 0.16)
    zoom = {"wide": 1.0, "medium": 1.18, "close": 1.42}[scene["camera"]]
    if not camera:
        zoom += progress*0.035
    if zoom == 1:
        return image
    width, height = round(1280/zoom), round(720/zoom)
    center_x = 640 if len(actors) == 2 else 550
    left = max(0, min(1280-width, center_x-width//2))
    top = 40 if zoom > 1.1 else 0
    return image.crop((left, top, left+width, top+height)).resize(SIZE, Image.Resampling.BICUBIC)


def ass_time(seconds):
    centiseconds = max(0, round(seconds*100))
    return f"{centiseconds//360000}:{centiseconds//6000%60:02}:{centiseconds//100%60:02}.{centiseconds%100:02}"


def captions(words, path, cast):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 0
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Devanagari,30,&H00FFFFFF,&H00FFFFFF,&H00202A37,&H90202A37,0,0,0,0,100,100,0,0,3,2,0,2,85,85,28,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    groups = []
    for word in words:
        if not groups or groups[-1][0]["speaker"] != word["speaker"] or len(groups[-1]) >= 6:
            groups.append([])
        groups[-1].append(word)
    lines = []
    for group in groups:
        text = " ".join(w["text"] for w in group)
        text = text.replace("\\", "").replace("{", "").replace("}", "").replace("\n", " ")
        speaker = group[0]["speaker"]
        label = "कथावाचक" if speaker == "narrator" else cast[speaker]["name"]
        label = label.replace("\\", "").replace("{", "").replace("}", "").replace("\n", " ")
        lines.append(
            f"Dialogue: 0,{ass_time(group[0]['start'])},{ass_time(group[-1]['end'])},"
            f"Default,,0,0,0,,{{\\b1}}{label}: {{\\b0}}{text}\n"
        )
    path.write_text(header + "".join(lines), encoding="utf-8")


def caption_font_dir(output):
    bundled_fonts = Path(__file__).resolve().parent / "assets" / "fonts"
    try:
        relative_font_dir = os.path.relpath(bundled_fonts, output.resolve())
        font_dir = relative_font_dir.replace("\\", "/")
    except ValueError:
        relative_font_dir = None
        font_dir = None
    if (
        font_dir is not None
        and relative_font_dir is not None
        and not any(character in relative_font_dir for character in r":,;'[]")
        and "\\" not in relative_font_dir
    ):
        return font_dir

    staged_fonts = output / "fonts"
    staged_fonts.mkdir(exist_ok=True)
    for font_file in bundled_fonts.iterdir():
        if font_file.is_file():
            staged_file = staged_fonts / font_file.name
            temporary_file = staged_fonts / f".{font_file.name}.{os.getpid()}.partial"
            try:
                shutil.copy2(font_file, temporary_file)
                temporary_file.replace(staged_file)
            finally:
                temporary_file.unlink(missing_ok=True)
    return "fonts"


def audio_amplitudes(path):
    pcm = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "12000", "-"],
        check=True, capture_output=True, timeout=60,
    )
    samples = array("h", pcm.stdout)
    step = 12000//FPS
    return [
        min(1, math.sqrt(sum(v*v for v in samples[i:i+step])/max(1, len(samples[i:i+step])))/3500)
        for i in range(0, len(samples), step)
    ]


def render_scene(directory, index, output, art_dir=None):
    package = json.loads((directory / "package.json").read_text(encoding="utf-8"))
    scene = package["scenes"][index-1]
    cast = {c["id"]: c for c in package["characters"]}
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"scene_{index:03d}.mp4"
    temporary = output / f"scene_{index:03d}.partial.mp4"
    ass_path = output / f"scene_{index:03d}.ass"
    captions(scene["words"], ass_path, cast)
    amplitudes = audio_amplitudes(directory / scene["audio"])
    word_starts = [word["start"] for word in scene["words"]]
    duration = scene["duration"]
    camera = None
    if art_dir is not None:
        from engines.parallax import DepthCamera, MOTIONS

        with Image.open(art_dir / f"scene_{index:03d}.png") as image, \
             Image.open(art_dir / f"depth_{index:03d}.png") as depth:
            camera = DepthCamera(image, depth, SIZE, MOTIONS[(index - 1) % len(MOTIONS)])
    base = None if camera else background(scene)
    log_path = output / f"scene_{index:03d}.log"
    # cwd makes the ASS filename portable, including on Windows.
    font_dir = caption_font_dir(output)
    command = [
        FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "1280x720", "-r", str(FPS), "-i", "-",
        "-i", str((directory / scene["audio"]).resolve()),
        "-vf", f"ass={ass_path.name}:fontsdir={font_dir},fps=24",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-ac", "2",
        "-t", f"{duration:.6f}", "-movflags", "+faststart", temporary.name,
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=output, stdin=subprocess.PIPE, stderr=log)
        started = time.monotonic()
        try:
            for number in range(math.ceil(duration*FPS)):
                if time.monotonic()-started > 600:
                    raise TimeoutError(f"Scene {index} exceeded its 600-second render budget.")
                mouth = amplitudes[number] if number < len(amplitudes) else 0
                current = number/FPS
                word_index = bisect_right(word_starts, current) - 1
                active_speaker = ""
                if word_index >= 0:
                    word = scene["words"][word_index]
                    if word["start"] <= current <= word["end"] and word["speaker"] != "narrator":
                        active_speaker = word["speaker"]
                process.stdin.write(
                    frame(scene, cast, current, duration, mouth, base, active_speaker, camera).tobytes()
                )
            process.stdin.close()
            if process.wait(timeout=90):
                raise RuntimeError(f"FFmpeg failed; see {log_path}.")
        except BaseException:
            process.kill()
            process.wait()
            temporary.unlink(missing_ok=True)
            raise
    validate_video(temporary, duration, tolerance=0.15)
    temporary.replace(target)
    print(f"[Anime] Rendered {target}: {duration:.2f}s", flush=True)


def validate_video(path, expected=None, tolerance=0.5):
    data = probe(path)
    videos = [s for s in data["streams"] if s["codec_type"] == "video"]
    audio = [s for s in data["streams"] if s["codec_type"] == "audio"]
    duration = float(data["format"]["duration"])
    if len(videos) != 1 or not audio or (videos[0]["width"], videos[0]["height"]) != SIZE:
        raise ValueError(f"{path} must have 1280x720 video and narration.")
    if expected is not None and abs(duration-expected) > tolerance:
        raise ValueError(f"{path} is {duration:.3f}s; expected {expected:.3f}s.")
    subprocess.run([FFMPEG, "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
                   check=True, capture_output=True, timeout=180)
    return duration


def assemble(directory, clips, target):
    package = json.loads((directory / "package.json").read_text(encoding="utf-8"))
    paths = [clips / f"scene_{i:03d}.mp4" for i in range(1, len(package["scenes"])+1)]
    for path, scene in zip(paths, package["scenes"]):
        validate_video(path, scene["duration"], tolerance=0.15)
    listing = clips / "concat.txt"
    listing.write_text("".join(f"file '{path.name}'\n" for path in paths), encoding="utf-8")
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "1",
         "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(target)],
        check=True, capture_output=True, timeout=180,
    )
    duration = validate_video(target, package["duration"], tolerance=2)
    if not package["preview"]:
        validate_encoded_duration(duration, package["duration"])
    print(f"[Anime] Final episode: {duration:.2f}s, {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=Path("moral_package"))
    parser.add_argument("--clips-dir", type=Path, default=Path("moral_clips"))
    parser.add_argument("--art-dir", type=Path, help="Require CPU-painted backgrounds and depth maps.")
    parser.add_argument("--scene-index", type=int)
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("final_moral_story.mp4"))
    args = parser.parse_args()
    if args.assemble:
        assemble(args.package_dir, args.clips_dir, args.output)
    elif args.scene_index:
        render_scene(args.package_dir, args.scene_index, args.clips_dir, args.art_dir)
    else:
        parser.error("Choose --scene-index or --assemble.")


if __name__ == "__main__":
    main()
