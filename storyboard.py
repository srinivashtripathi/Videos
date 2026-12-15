import math


ENVIRONMENTS = ("Studio", "Space", "Study", "History", "Lab")
ACTIONS = ("Idle", "Talking", "Walking", "Surprised", "Pointing", "Thinking")
SUBJECTS = ("asteroid", "venus_orbit", "poster", "telescope", "atom", "geometry", "archive")
CAMERAS = ("wide", "detail", "orbit")
STORYBOARD_RULES = (
    "Every scene must include image_prompt, motion_prompt, environment, visual_subject, "
    "shot_type, camera_shot, and gesture_sequence. "
    f"environment must be one of {ENVIRONMENTS}. "
    f"visual_subject must be one of {SUBJECTS}, or 'none' if no available prop fits. "
    "Use poster/Study for handwriting, labels and illustrations; telescope/Space for "
    "astronomical discovery; asteroid/Space for the rock itself; venus_orbit/Space for "
    "the Sun-centered Venus/quasi-satellite diagram. Never give Venus Saturn's rings. "
    "The fixed scientific labels built into poster and orbit props are allowed; "
    "do not request generated overlay text or invented labels. "
    "Use atom/Lab, geometry/Lab or archive/History only for matching narration. "
    "shot_type is 'subject' (no presenter, prop fills frame) or 'presenter' "
    "(presenter beside the prop). At least three of every four shots with available "
    "subjects must be subject-only: do not show a talking person throughout. "
    f"camera_shot must be one of {CAMERAS}; change composition between adjacent beats. "
    f"gesture_sequence is 2-3 different actions from {ACTIONS}, in story order: "
    "anticipation, emphasis, reaction. Do not repeat one gesture through the scene. "
    "Describe only these supported assets, not imaginary children, custom likenesses, "
    "characters acting together, or physics simulations the renderer cannot produce."
)


def infer_subject(text):
    text = text.lower()
    for subject, words in (
        ("poster", ("poster", "illustrat", "handwrit", "notebook", "misread", "label")),
        ("telescope", ("telescope", "observatory", "astronomer")),
        ("venus_orbit", ("orbit", "quasi-satellite", "quasi satellite", "venus")),
        ("asteroid", ("asteroid", "space rock", "clay rock", "meteor", "zoozve")),
        ("atom", ("atom", "electron", "molecule")),
        ("geometry", ("geometry", "equation", "mathemat", "polyhedron")),
        ("archive", ("history", "historical", "ancient", "empire", "archive")),
    ):
        if any(word in text for word in words):
            return subject
    return "none"


def direct_storyboard(scenes, topic=""):
    directed = []
    presenters = 0
    for position, original in enumerate(scenes, 1):
        if not isinstance(original, dict):
            raise ValueError(f"Storyboard scene {position} must be an object.")
        scene = dict(original)
        index = int(scene.get("scene_index", position))
        text = f"{scene.get('image_prompt', '')} {scene.get('motion_prompt', '')}"
        subject = scene.get("visual_subject")
        if subject not in (*SUBJECTS, "none"):
            subject = infer_subject(text)
            if subject == "none":
                subject = (
                    "asteroid" if any(word in topic.lower() for word in ("zoozve", "asteroid", "venus"))
                    else infer_subject(topic)
                )
            print(f"[Storyboard] Scene {index}: inferred supported subject {subject}.")
        environment = scene.get("environment")
        matching_set = {
            "poster": "Study", "telescope": "Space", "venus_orbit": "Space",
            "asteroid": "Space", "atom": "Lab", "geometry": "Lab", "archive": "History",
        }.get(subject)
        if matching_set:
            environment = matching_set
        elif environment not in ENVIRONMENTS:
            environment = "Studio"
            print(f"[Storyboard] Scene {index}: no matching subject; using presenter-only studio.")
        shot = scene.get("shot_type")
        if shot not in ("subject", "presenter"):
            shot = "presenter" if subject == "none" or index % 4 == 0 else "subject"
        if subject == "none":
            shot = "presenter"
        elif shot == "presenter" and (
            presenters >= math.ceil(len(scenes) / 4)
            or directed and directed[-1]["shot_type"] == "presenter"
        ):
            shot = "subject"
            print(f"[Storyboard] Scene {index}: replacing repetitive presenter shot with its subject.")
        presenters += shot == "presenter"
        camera = scene.get("camera_shot")
        if camera not in CAMERAS or directed and camera == directed[-1]["camera_shot"]:
            camera = CAMERAS[(index - 1) % len(CAMERAS)]
            if directed and camera == directed[-1]["camera_shot"]:
                camera = CAMERAS[index % len(CAMERAS)]
        gestures = scene.get("gesture_sequence")
        if not isinstance(gestures, list) or not 2 <= len(gestures) <= 3 or any(
            name not in ACTIONS for name in gestures
        ) or len(set(gestures)) != len(gestures):
            emphasis = scene.get("character_action")
            if emphasis not in ACTIONS or emphasis == "Idle":
                emphasis = "Surprised" if any(w in text.lower() for w in ("shock", "surpris", "reveal")) else "Pointing"
            gestures = ["Thinking", emphasis, "Talking"]
            gestures = list(dict.fromkeys(gestures))
            if len(gestures) < 2:
                gestures.append("Idle")
        previous_presenter = next(
            (s for s in reversed(directed) if s["shot_type"] == "presenter"), None
        )
        if shot == "presenter" and previous_presenter and gestures == previous_presenter["gesture_sequence"]:
            gestures = gestures[1:] + gestures[:1]
        scene.update(
            scene_index=index, visual_subject=subject, environment=environment,
            shot_type=shot, camera_shot=camera, gesture_sequence=gestures,
        )
        print(
            f"[Storyboard] Scene {index}: {shot}, {subject}, set={environment}, "
            f"camera={camera}, gestures={' > '.join(gestures)}."
        )
        directed.append(scene)
    return directed


def gesture_beats(actions, end_frame, overlap=4):
    if not actions or end_frame < len(actions) * 2:
        raise ValueError("A gesture timeline needs actions and at least two frames per action.")
    return [
        (
            name,
            1 + index * end_frame // len(actions),
            min(end_frame, (index + 1) * end_frame // len(actions) + overlap),
        )
        for index, name in enumerate(actions)
    ]
