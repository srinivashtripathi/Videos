import math
import struct
import wave


def narration_envelopes(wav_path, scene_count, frame_count):
    """Map narration amplitude to each scene's final crossfaded timeline."""
    if scene_count < 1 or frame_count < 1:
        raise ValueError("Scene and frame counts must be positive.")
    with wave.open(str(wav_path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError("Lip-sync requires mono 16-bit PCM WAV.")
        rate = audio.getframerate()
        samples = struct.unpack(
            f"<{audio.getnframes()}h", audio.readframes(audio.getnframes())
        )
    duration = len(samples) / rate
    overlap = 0.25 if scene_count > 1 else 0
    scene_duration = (duration + (scene_count - 1) * overlap) / scene_count
    envelopes = []
    for index in range(scene_count):
        start = index * (scene_duration - overlap)
        values = []
        for frame in range(frame_count):
            left = int((start + frame * scene_duration / frame_count) * rate)
            right = int((start + (frame + 1) * scene_duration / frame_count) * rate)
            segment = samples[left:right]
            rms = math.sqrt(sum(value * value for value in segment) / max(1, len(segment)))
            values.append(rms / 32768)
        envelopes.append(values)
    peak = max((value for values in envelopes for value in values), default=0)
    return [
        [
            0.0 if value < 0.01 else min(1.0, value / max(peak * 0.8, 0.01))
            for value in values
        ]
        for values in envelopes
    ]
