import json
import os
import re
from pathlib import Path
from typing import Any

MODEL_PRESETS = {
    "4b": {
        "repo_id": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "filename": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    },
    "1.7b": {
        "repo_id": "bartowski/Qwen_Qwen3-1.7B-GGUF",
        "filename": "Qwen_Qwen3-1.7B-Q4_K_M.gguf",
    },
}

_LLM_INSTANCE: Any = None
_LOADED_PRESET: str | None = None


def resolve_preset(preset_key: str | None = None) -> str:
    chosen = (preset_key or os.getenv("LOCAL_LLM_PRESET", "4b")).strip().lower()
    return chosen if chosen in MODEL_PRESETS else "4b"


def _get_model_path(preset_key: str) -> Path:
    preset = MODEL_PRESETS[preset_key]
    custom_path = os.getenv("LOCAL_LLM_PATH", "").strip()
    if custom_path:
        path = Path(custom_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"LOCAL_LLM_PATH does not point to a model: {path}")
        return path

    from huggingface_hub import hf_hub_download

    print(f"[Local LLM] Ensuring {preset['repo_id']} / {preset['filename']} is cached...", flush=True)
    return Path(hf_hub_download(repo_id=preset["repo_id"], filename=preset["filename"]))


def load_local_llm(preset_key: str | None = None):
    global _LLM_INSTANCE, _LOADED_PRESET

    from llama_cpp import Llama

    chosen = resolve_preset(preset_key)
    if _LLM_INSTANCE is None or _LOADED_PRESET != chosen:
        model_path = _get_model_path(chosen)
        threads = max(1, os.cpu_count() or 2)
        print(f"[Local LLM] Loading {model_path.name} on CPU ({threads} threads)...", flush=True)
        _LLM_INSTANCE = Llama(
            model_path=str(model_path),
            n_ctx=4096,
            n_threads=threads,
            n_batch=512,
            n_gpu_layers=0,
            verbose=False,
        )
        _LOADED_PRESET = chosen
    return _LLM_INSTANCE


def _clean_yt_text(text: object, max_len: int) -> str:
    cleaned = str(text or "").replace("<", "").replace(">", "").strip()
    return cleaned[:max_len].strip()


def _extract_json(raw: str) -> dict:
    no_think = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", no_think):
        try:
            value, _ = decoder.raw_decode(no_think[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError(f"Local LLM output contained no valid JSON object:\n{no_think[:300]}")


def _validate_plan(plan: dict, theme: str, lang: str) -> dict:
    if not isinstance(plan, dict):
        raise ValueError("The storyboard must be a JSON object.")
    lines = plan.get("lines")
    if not isinstance(lines, list):
        raise ValueError("Missing 'lines' array in LLM output.")

    valid_lines = [
        line for line in lines
        if isinstance(line, dict) and isinstance(line.get("text"), str) and line["text"].strip()
    ]
    if not 6 <= len(valid_lines) <= 14:
        raise ValueError(f"Expected 6-14 non-empty dialogue lines; received {len(valid_lines)}.")

    plan = dict(plan)
    plan["lines"] = valid_lines
    plan["theme"] = theme
    plan["topic"] = _clean_yt_text(plan.get("topic") or "funny-car-chat", 80)
    plan["pov_text"] = _clean_yt_text(plan.get("pov_text") or "Pov: wait till the end 🤣", 75)
    plan["sign_text"] = _clean_yt_text(plan.get("sign_text") or "BOULEVARD|ST", 22)

    default_tags = "#Shorts #Comedy #HindiComedy #Animation" if lang == "hi" else "#Shorts #Comedy #Animation"
    title = _clean_yt_text(plan.get("youtube_title") or plan["pov_text"], 100)
    if "#shorts" not in title.lower():
        title = _clean_yt_text(f"{title[:92].strip()} #Shorts", 100)
    plan["youtube_title"] = title
    plan["youtube_description"] = _clean_yt_text(
        plan.get("youtube_description") or f"{plan['pov_text']}\n{default_tags}", 4500
    )

    tags = plan.get("youtube_tags")
    if not isinstance(tags, list) or not tags:
        tags = (
            ["shorts", "comedy", "hindi comedy", "animation", "stickman", "funny dialogue"]
            if lang == "hi"
            else ["shorts", "comedy", "animation", "stickman", "funny dialogue", "pov"]
        )
    kept = []
    seen = set()
    total_chars = 0
    for item in tags:
        tag = _clean_yt_text(str(item), 40)
        if not tag or tag.casefold() in seen:
            continue
        cost = len(tag) + (1 if kept else 0)
        if total_chars + cost > 480:
            break
        kept.append(tag)
        seen.add(tag.casefold())
        total_chars += cost
    plan["youtube_tags"] = kept
    return plan


def generate_banter_plan(
    lang: str,
    theme: str,
    used_topics: list[str],
    preset_key: str | None = None,
    max_attempts: int = 3,
) -> dict:
    """Generate a two-person stickman comedy storyboard and YouTube metadata on CPU."""
    llm = load_local_llm(preset_key)
    recent = ", ".join(used_topics[-25:]) if used_topics else "None"
    lang_rule = (
        "Write pov_text, youtube_title, youtube_description, and every line's text in natural "
        "conversational Hindi using Devanagari script. Keep JSON keys and enum values in English."
        if lang == "hi"
        else "Write pov_text, youtube_title, youtube_description, and every line's text in snappy, natural everyday English."
    )
    no_think_suffix = " /no_think" if resolve_preset(preset_key) == "1.7b" else ""
    user_prompt = f"""Write ONE fresh, funny 45-60 second two-person comedy dialogue skit NOT in: [{recent}].
{lang_rule}

Structure (8 to 11 snappy lines): casual question, sweet or overly logical setup, cheeky twist,
deadpan comeback, shocked reaction, then a fast escalating argument with a 1-4 word punchline.

Rules:
- speaker: "left" (male) or "right" (female)
- camera: "wide", "closeup_right", "closeup_left", or "wide_pullback"
- left_expr / right_expr: neutral | happy_closed | wince | shocked | angry | annoyed | worried | sad | smirk | excited | curious | kissy | grit_teeth
- left_pose / right_pose: idle | gesture | defensive | point_up | point_forward | chin_think | shrug
- gap_after: float between -0.15 and 0.40
- rate: "+4%" to "+14%"

Return ONLY this JSON structure:
{{
  "topic": "short english topic slug",
  "pov_text": "Pov: short funny premise + 1 emoji",
  "sign_text": "HIGHWAY|ST",
  "theme": "{theme}",
  "youtube_title": "Funny punchy title under 75 chars #Shorts",
  "youtube_description": "1 short hook line + hashtags #Shorts #Comedy #Animation",
  "youtube_tags": ["shorts", "comedy", "stickman", "animation", "funny"],
  "lines": [{{
    "speaker": "left", "text": "Opening line here", "camera": "wide",
    "left_expr": "curious", "right_expr": "happy_closed",
    "left_pose": "gesture", "right_pose": "idle", "gap_after": 0.16, "rate": "+6%"
  }}]
}}{no_think_suffix}"""
    system_prompt = (
        "You are a viral animated stickman comedy Shorts writer (two people bantering in a red car or cafe). "
        "Output ONLY valid JSON matching the requested schema. No explanations, no markdown fences."
    )

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            print(f"[Local LLM] Generating script (attempt {attempt}/{max_attempts})...", flush=True)
            response = llm.create_chat_completion(
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                temperature=0.7 if attempt == 1 else 0.5,
                top_p=0.8,
                top_k=20,
                max_tokens=1800,
                response_format={"type": "json_object"},
            )
            content = response["choices"][0]["message"]["content"]
            plan = _validate_plan(_extract_json(content), theme=theme, lang=lang)
            print(f"[Local LLM] Ready: topic='{plan['topic']}', lines={len(plan['lines'])}", flush=True)
            return plan
        except Exception as exc:
            last_err = exc
            print(f"[Local LLM] Attempt {attempt} failed: {exc}", flush=True)
    raise RuntimeError(f"Local LLM failed to produce a valid script after {max_attempts} attempts: {last_err}")
