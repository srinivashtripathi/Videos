"""Paint storyboard backgrounds and estimate relative depth once per episode on CPU."""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


MODEL_ID = "IDKiro/sdxs-512-dreamshaper"
MODELS = {
    MODEL_ID: "76f720262bb051da75666b22c902a78c8e16c763",
    "depth-anything/Depth-Anything-V2-Small-hf": "5426e4f0f36572d16453bbda7a8389317b1bef99",
    "Falconsai/nsfw_image_detection": "96cb0d0342c7afb80cab76ecc58b265fa44da256",
}
SETS = {
    "village": "quiet Indian village lane, terracotta roofs, mango trees, distant hills",
    "market": "empty open air fruit market, striped awnings, colorful stalls, marigolds",
    "home": "cozy Indian cottage interior, wooden floor, bookshelves, curtained window",
    "forest": "peaceful woodland clearing, tall leafy trees, wildflowers and moss",
    "river": "grassy riverbank path, winding blue river, distant footbridge and hills",
    "field": "golden wheat field, dirt path, distant farmhouse, flowering hedges",
}


def background_prompt(scene):
    light = {"day": "bright daylight", "sunset": "amber sunset", "night": "blue moonlight"}[scene["time_of_day"]]
    weather = {"clear": "clear air", "rain": "soft rain, wet reflections"}[scene["weather"]]
    return (
        f"Anime background painting, {SETS[scene['location']]}, {light}, {weather}, "
        "vibrant hand-painted children's storybook scenery, layered perspective, "
        "empty open foreground, detailed edges, gentle light, landscape only, no people, no text"
    )


def snapshot(repo):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo, revision=MODELS[repo], allow_patterns=["*.json", "*.txt", "*.safetensors"],
        ignore_patterns=["vae_large/*"], max_workers=3,
    )


@lru_cache(maxsize=1)
def get_cpu_image_pipe():
    import torch
    from diffusers import StableDiffusionPipeline

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot(MODEL_ID), torch_dtype=torch.float32, use_safetensors=True,
        local_files_only=True,
    ).to("cpu")
    pipe.set_progress_bar_config(disable=True)
    return pipe


@lru_cache(maxsize=2)
def vision_model(repo):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, AutoModelForImageClassification

    path = snapshot(repo)
    model = AutoModelForDepthEstimation if repo.startswith("depth-anything/") else AutoModelForImageClassification
    return (
        AutoImageProcessor.from_pretrained(path, use_fast=False, local_files_only=True),
        model.from_pretrained(path, use_safetensors=True, local_files_only=True).eval(),
    )


def accepted_background(image):
    import torch

    processor, classifier = vision_model("Falconsai/nsfw_image_detection")
    with torch.inference_mode():
        logits = classifier(**processor(images=image, return_tensors="pt")).logits[0]
    normal = int(classifier.config.label2id["normal"])
    return logits.softmax(dim=0)[normal].item() >= 0.95


def generate_image_cpu(prompt, out_img, seed=42):
    import torch

    pipe = get_cpu_image_pipe()
    for attempt in range(2):
        with torch.inference_mode():
            result = pipe(
                prompt=prompt, num_inference_steps=1, guidance_scale=0.0, width=512, height=512,
                generator=torch.Generator(device="cpu").manual_seed(seed + attempt),
            )
        image = result.images[0]
        if not any(result.nsfw_content_detected or []) and accepted_background(image):
            path = Path(out_img)
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
            return path
        print("[Art] Background rejected by local image screening.", flush=True)
    raise ValueError("Both backgrounds failed image screening; stopping before publication.")


def normalize_depth(depth):
    if not np.isfinite(depth).all():
        raise ValueError("Depth inference returned non-finite values.")
    low, high = np.percentile(depth, (2, 98))
    if high <= low:
        raise ValueError("Depth inference returned no usable variation.")
    return Image.fromarray(np.clip((depth - low) * (255 / (high - low)), 0, 255).astype(np.uint8))


def estimate_depth(image):
    import torch

    processor, model = vision_model("depth-anything/Depth-Anything-V2-Small-hf")
    with torch.inference_mode():
        depth = model(**processor(images=image, return_tensors="pt")).predicted_depth[0]
    return normalize_depth(depth.numpy()).resize(image.size, Image.Resampling.BICUBIC)


def paint_package(directory, output):
    package = json.loads((directory / "package.json").read_text(encoding="utf-8"))
    for index, scene in enumerate(package["scenes"], 1):
        prompt = background_prompt(scene)
        seed = int.from_bytes(hashlib.sha256(f"{index}:{scene['narration']}".encode()).digest()[:4], "big")
        path = generate_image_cpu(prompt, output / f"scene_{index:03d}.png", seed)
        with Image.open(path) as image:
            estimate_depth(image).save(output / f"depth_{index:03d}.png")
        print(f"[Art] Painted and depth-mapped scene {index}: {scene['location']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=Path("moral_package"))
    parser.add_argument("--output", type=Path, default=Path("moral_art"))
    args = parser.parse_args()
    paint_package(args.package_dir, args.output)
