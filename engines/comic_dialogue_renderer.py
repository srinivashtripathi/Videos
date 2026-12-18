"""Deterministic SVG stickman renderer driven by Playwright and FFmpeg."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;width:1080px;height:1920px;overflow:hidden;background:#161b35}
svg{position:absolute;inset:0;font-family:"Noto Sans","Noto Sans Devanagari","DejaVu Sans",sans-serif}
#pov-pill{position:absolute;top:62px;left:50%;transform:translateX(-50%);max-width:90%;padding:20px 36px;background:#fff;border:6px solid #171717;border-radius:55px;font-size:48px;font-weight:900;text-align:center;z-index:15;white-space:pre-wrap;box-shadow:0 8px 0 #0004}
#caption-box{position:absolute;bottom:185px;left:50%;transform:translateX(-50%);max-width:88%;padding:16px 32px;background:rgba(14,14,18,.86);color:#ffe64d;border:4px solid #fff;border-radius:26px;font-size:48px;font-weight:900;line-height:1.24;text-align:center;box-shadow:0 10px 24px #0006;text-shadow:0 3px 0 #000;z-index:12;display:none;font-family:"Noto Sans","Noto Sans Devanagari","DejaVu Sans","Noto Color Emoji",sans-serif}
.line{stroke:#171923;stroke-width:14;stroke-linecap:round;stroke-linejoin:round;fill:none}.thin{stroke-width:8}.face{stroke:#171923;stroke-width:8;stroke-linecap:round;fill:none}
</style></head><body><svg id="scene" viewBox="0 0 1080 1920" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="sky" x2="0" y2="1"><stop stop-color="#fc9272"/><stop offset=".55" stop-color="#fde68a"/><stop offset="1" stop-color="#a7d8e8"/></linearGradient><linearGradient id="cafe" x2="0" y2="1"><stop stop-color="#38516c"/><stop offset="1" stop-color="#edbe91"/></linearGradient></defs>
<rect id="background" width="1080" height="1920" fill="url(#sky)"/><circle id="sun" cx="850" cy="380" r="135" fill="#fff2a8"/>
<path id="hills" d="M0 900L190 650 360 870 580 590 810 870 980 650 1080 770V1250H0Z" fill="#737f8c"/>
<path id="road" d="M0 1070H1080V1920H0Z" fill="#404654"/><path id="road-lines" d="M0 1640H1080" stroke="#ffe59a" stroke-width="20" stroke-dasharray="115 85"/>
<g id="room" visibility="hidden"><rect width="1080" height="1920" fill="url(#cafe)"/><rect x="100" y="260" width="880" height="560" rx="25" fill="#a7d8e8" stroke="#201d28" stroke-width="25"/><path d="M540 260V820M100 540H980" stroke="#fff1d5" stroke-width="25"/><rect y="1450" width="1080" height="470" fill="#845036"/></g>
<g id="car"><path d="M55 1440L95 1190Q120 1060 280 1025L780 1025Q930 1060 985 1190L1030 1440V1690H55Z" fill="#dc3944" stroke="#301d26" stroke-width="18"/><path d="M220 1050L300 790H790L870 1050" fill="#a8e2ea" stroke="#301d26" stroke-width="18"/><path d="M0 1580Q540 1490 1080 1580V1920H0Z" fill="#a71f31"/><circle cx="195" cy="1610" r="55" fill="#facc15"/><circle cx="885" cy="1610" r="55" fill="#facc15"/></g>
<g id="booth" visibility="hidden"><path d="M0 1160Q0 930 150 930H930Q1080 930 1080 1160V1700H0Z" fill="#b52d49" stroke="#411e2c" stroke-width="18"/><path d="M0 1490H1080V1920H0Z" fill="#cf9a5f" stroke="#533423" stroke-width="18"/></g>
<g id="left-person" transform="translate(285 1030)"><circle r="108" fill="#ffd1ae" stroke="#171923" stroke-width="14"/><path d="M-95-40Q-95-145 20-115Q105-120 100-35Q45-85-95-40" fill="#24202a"/><g class="eyes"><circle cx="-40" cy="0" r="10" fill="#171923"/><circle cx="40" cy="0" r="10" fill="#171923"/></g><path class="brows face" d="M-65-28L-20-28M20-28L65-28"/><path class="mouth face" d="M-25 55Q0 65 25 55"/><path d="M-70 115Q0 80 70 115L105 410H-105Z" fill="#38a4df" stroke="#171923" stroke-width="14"/><path class="arm-back line" d="M-65 160L-150 300L-70 350"/><path class="arm-front line" d="M65 160L145 300L70 350"/></g>
<g id="right-person" transform="translate(795 1030)"><circle r="108" fill="#f3bd96" stroke="#171923" stroke-width="14"/><path d="M-105 25Q-135-145 0-135Q135-145 105 25L75 75Q100-55 0-70Q-95-50-75 75Z" fill="#422733"/><g class="eyes"><circle cx="-40" cy="0" r="10" fill="#171923"/><circle cx="40" cy="0" r="10" fill="#171923"/></g><path class="brows face" d="M-65-28L-20-28M20-28L65-28"/><path class="mouth face" d="M-25 55Q0 65 25 55"/><path d="M-70 115Q0 80 70 115L105 410H-105Z" fill="#f2a3b9" stroke="#171923" stroke-width="14"/><path class="arm-back line" d="M-65 160L-145 300L-70 350"/><path class="arm-front line" d="M65 160L150 300L70 350"/></g>
<g id="sign" transform="translate(805 490)"><path d="M95 240V640" stroke="#343a43" stroke-width="30"/><rect width="235" height="235" rx="20" fill="#238665" stroke="#fff" stroke-width="13"/><text id="sign-top" x="117" y="95" fill="white" font-size="38" font-weight="900" text-anchor="middle">BOULEVARD</text><text id="sign-bottom" x="117" y="160" fill="white" font-size="38" font-weight="900" text-anchor="middle">ST</text></g>
</svg><div id="pov-pill"></div><div id="caption-box"></div><script>
const SPEC=__SPEC__; const $=id=>document.getElementById(id);
const people={left:$('left-person'),right:$('right-person')};
function expression(side,expr){const p=people[side],m=p.querySelector('.mouth'),b=p.querySelector('.brows'),eyes=p.querySelector('.eyes');
 m.setAttribute('d',expr==='sad'||expr==='worried'?'M-25 65Q0 40 25 65':expr==='angry'||expr==='grit_teeth'?'M-30 55H30':expr==='shocked'?'M0 42A20 25 0 1 1 0 92A20 25 0 1 1 0 42':'M-25 55Q0 65 25 55');
 b.setAttribute('d',expr==='angry'||expr==='annoyed'?'M-65-35L-20-20M20-20L65-35':expr==='worried'||expr==='sad'?'M-65-20L-20-35M20-35L65-20':'M-65-28L-20-28M20-28L65-28');
 eyes.style.visibility=expr==='happy_closed'||expr==='wince'?'hidden':'visible';
 if(expr==='happy_closed'||expr==='wince'){b.setAttribute('d','M-65 0Q-40 20-15 0M15 0Q40 20 65 0')}}
function pose(side,value){const p=people[side],flip=side==='left'?1:-1;let d='M65 160L145 300L70 350';
 if(value==='point_up')d='M65 160L120 20L110-130';if(value==='point_forward')d='M65 160L180 170L260 145';
 if(value==='chin_think')d='M65 160L130 220L25 80';if(value==='shrug')d='M65 160L190 85L235 105';
 if(value==='defensive')d='M65 160L150 210L-45 260';if(value==='gesture')d='M65 160L170 235L220 180';
 p.querySelector('.arm-front').setAttribute('d',d);p.querySelector('.arm-front').style.transform=`scaleX(${flip})`}
window.renderFrame=function(frameIdx){const t=frameIdx/SPEC.fps;const beat=SPEC.beats.find(b=>t>=b.start&&t<b.end)||SPEC.beats[SPEC.beats.length-1]||{camera:'wide',speaker:'left'};
 const cafe=SPEC.theme==='cafe_booth';$('room').style.visibility=cafe?'visible':'hidden';$('booth').style.visibility=cafe?'visible':'hidden';['background','sun','hills','road','road-lines','car','sign'].forEach(id=>$(id).style.visibility=cafe?'hidden':'visible');
 const close=beat.camera==='closeup_left'||beat.camera==='closeup_right';const scale=close?1.42:beat.camera==='wide_pullback'?.88:1;
 const x=beat.camera==='closeup_left'?-120:beat.camera==='closeup_right'?-510:0;const y=close?-390:0;
 ['car','booth'].forEach(id=>$(id).setAttribute('transform',`translate(${x} ${y}) scale(${scale})`));
 $('left-person').setAttribute('transform',`translate(${285*scale+x} ${1030*scale+y}) scale(${scale})`);
 $('right-person').setAttribute('transform',`translate(${795*scale+x} ${1030*scale+y}) scale(${scale})`);
 ['left','right'].forEach(side=>{const p=people[side],amp=(SPEC['amp_'+side]||[])[frameIdx]||0;expression(side,beat[side+'_expr']||'neutral');pose(side,beat[side+'_pose']||'idle');
 p.querySelector('.mouth').setAttribute('d',amp>.16?`M-27 52Q0 ${75+amp*40} 27 52Q0 45-27 52`:p.querySelector('.mouth').getAttribute('d'))});
 $('sign').style.opacity=beat.show_sign_inset===false?'.25':'1';$('pov-pill').textContent=SPEC.pov_text||'';
 const parts=(SPEC.sign_text||'BOULEVARD|ST').split('|');$('sign-top').textContent=parts[0];$('sign-bottom').textContent=parts[1]||'';
 const cap=$('caption-box');const active=SPEC.show_captions!==false&&(SPEC.captions||[]).find(c=>t>=c.start&&t<c.end);
 if(active){cap.style.display='block';cap.style.color=active.speaker==='right'?'#fff':'#ffe64d';cap.style.borderColor=active.speaker==='right'?'#5eead4':'#facc15';cap.textContent=active.text}else cap.style.display='none';
};renderFrame(0);</script></body></html>'''


def render_comic_dialogue_video(spec: dict, audio_wav: Path, out_mp4: Path, inset_video: Path | None = None) -> None:
    """Render raw RGB frames through FFmpeg; no GPU or external AI service is used."""
    if inset_video is not None:
        raise NotImplementedError("Video sign insets are not supported by the vector-only renderer.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is required on PATH.")
    if not Path(audio_wav).is_file():
        raise FileNotFoundError(f"Dialogue audio not found: {audio_wav}")
    total_frames = int(spec["total_frames"])
    fps = int(spec.get("fps", 30))
    if total_frames < 1 or fps < 1 or len(spec.get("beats", [])) == 0:
        raise ValueError("A non-empty timeline and positive frame rate are required.")
    from playwright.sync_api import sync_playwright

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="comic_frames_") as directory:
        page_path = Path(directory) / "scene.html"
        font_path = (ROOT / "assets" / "fonts" / "NotoSansDevanagari.ttf").as_uri()
        html = PAGE.replace("</style>", f'@font-face{{font-family:"Noto Sans Devanagari";src:url("{font_path}")}}</style>')
        page_path.write_text(html.replace("__SPEC__", json.dumps(spec, ensure_ascii=False)), encoding="utf-8")
        command = [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1080x1920", "-r", str(fps), "-i", "-", "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-t", f"{total_frames / fps:.6f}", "-movflags", "+faststart", str(out_mp4),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True, args=["--font-render-hinting=none"])
                page = browser.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=1)
                page.goto(page_path.as_uri(), wait_until="load")
                page.evaluate("document.fonts.ready")
                for frame in range(total_frames):
                    page.evaluate("frame => window.renderFrame(frame)", frame)
                    process.stdin.write(_decode_png(page.screenshot(type="png")))
                browser.close()
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the stickman video.")
        except Exception:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            process.kill()
            process.wait()
            raise


def _decode_png(data: bytes) -> bytes:
    import io
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB").tobytes()
