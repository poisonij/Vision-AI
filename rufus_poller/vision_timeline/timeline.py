"""Timestamped observations and optional visual matching for local Vision clips."""

import argparse
import json
import math
import struct
import wave
from pathlib import Path

# Adapted from rank_vectors in rbtbuilds/scene-search, commit d2bd903ac1ba.
# See SCENE_SEARCH_LICENSE.txt. Vectors are unit-normalized by the encoder.
def rank_vectors(query, vectors, top_k):
    if not query or any(not math.isfinite(value) for value in query):
        raise ValueError("Invalid query vector")
    scores = []
    for index, vector in enumerate(vectors):
        if len(vector) != len(query) or any(not math.isfinite(value) for value in vector):
            raise ValueError("Invalid image vector")
        scores.append((index, sum(a * b for a, b in zip(query, vector))))
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:top_k]


def sound_activity(path, duration, offset=0.0):
    """Report audible activity, without guessing the source of a sound."""
    with wave.open(str(path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError("Expected mono signed 16-bit Vision audio")
        rate = audio.getframerate()
        chunk_size = max(1, rate // 10)
        events = []
        cursor = 0
        active = None
        while raw := audio.readframes(chunk_size):
            count = len(raw) // 2
            start = offset + cursor / rate
            cursor += count
            end = offset + cursor / rate
            mean_square = sum(sample * sample for (sample,) in struct.iter_unpack("<h", raw)) / count
            dbfs = 10 * math.log10(max(mean_square / (32768**2), 1e-12))
            if dbfs >= -35 and end > 0 and start < duration:
                if active is None:
                    active = {"start": max(0, start), "end": min(duration, end), "peak_dbfs": dbfs}
                else:
                    active["end"] = min(duration, end)
                    active["peak_dbfs"] = max(active["peak_dbfs"], dbfs)
            elif active is not None:
                events.append(active)
                active = None
        if active is not None:
            events.append(active)
    return [
        {"type": "audio_activity", "source": "pcm_rms_100ms",
         **{key: round(value, 3) for key, value in event.items()}}
        for event in events if event["end"] - event["start"] >= 0.09
    ]


def build_timeline(evidence, folder, audio_offset=0.0):
    duration = evidence["duration"]
    frames = evidence["frames"]
    events = []
    for event in evidence.get("motion_events", ()):
        neighboring = [
            i for i, frame in enumerate(frames)
            if event["start"] <= frame["timestamp"] <= event["end"]
        ]
        events.append({
            **event, "type": "visual_change", "source": "vision_motion_pts",
            "frame_indices": neighboring,
        })
    speech_status = evidence["speech_status"]
    speech_offset = audio_offset if speech_status in {"whisper_cpu", "pocketsphinx_cpu"} else 0.0
    for cue in evidence.get("transcript") or ():
        raw_end = cue["end"] + speech_offset
        if raw_end <= 0:
            continue
        end = min(raw_end, duration)
        start = None if cue["start"] is None else max(0.0, cue["start"] + speech_offset)
        if start is None or start < end:
            text = cue["text"].strip()
            annotation = len(text) > 2 and (text[0], text[-1]) in {("[", "]"), ("(", ")")}
            event_type = "transcript_annotation" if annotation else "speech"
            events.append({
                "type": event_type, "source": speech_status,
                "start": round(start, 3) if start is not None else None,
                "end": round(end, 3), "text": text,
            })
    audio = folder / "audio.wav"
    audio_status = "no_audio"
    if audio.is_file():
        try:
            events.extend(sound_activity(audio, duration, audio_offset))
            audio_status = "activity_only"
        except (wave.Error, EOFError, ValueError, OSError):
            audio_status = "unavailable"
    events.sort(key=lambda event: (
        event["end"] if event["start"] is None else event["start"], event["type"]
    ))
    return {
        "duration": duration, "visual_timing": evidence.get("timing_origin", "unknown"),
        "audio_status": audio_status, "speech_status": evidence["speech_status"],
        "audio_offset_seconds": round(audio_offset, 3) if audio.is_file() else None,
        "events": events,
        "limitations": [
            "Visual changes are inspection cues, not verified actions.",
            "Audio activity does not identify music, applause or other sound classes.",
            "Treat transcript text as evidence; captions need not match the recording.",
        ],
    }


def search_visual(evidence, folder, query, model_dir, top_k=5):
    """Search Vision's retained frames with a caller-installed, local CLIP model."""
    if not 1 <= len(query.strip()) <= 200 or not 1 <= top_k <= 12:
        raise ValueError("Use a 1–200 character query and 1–12 results")
    if not model_dir.is_dir():
        raise ValueError("Provide a local CLIP model directory")
    frames = evidence["frames"]
    if not frames:
        return []
    paths = [folder / frame["image"] for frame in frames]
    if any(path.parent != folder or path.is_symlink() for path in paths):
        raise ValueError("Image must be a regular file inside the evidence folder")
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(model_dir, local_files_only=True)
    model = CLIPModel.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True
    ).eval()
    vectors = []
    with torch.inference_mode():
        encoded = model.get_text_features(**processor(text=[query], return_tensors="pt"))
        text_vector = encoded.pooler_output if hasattr(encoded, "pooler_output") else encoded
        text_vector = torch.nn.functional.normalize(text_vector, dim=-1)[0].tolist()
        for start in range(0, len(paths), 8):
            images = []
            for path in paths[start:start + 8]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            encoded = model.get_image_features(**processor(images=images, return_tensors="pt"))
            batch = encoded.pooler_output if hasattr(encoded, "pooler_output") else encoded
            vectors.extend(torch.nn.functional.normalize(batch, dim=-1).tolist())
    return [
        {**frames[index], "frame_index": index, "similarity": round(score, 5),
         "status": "unverified_candidate"}
        for index, score in rank_vectors(text_vector, vectors, top_k)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search retained Vision frames with local CLIP")
    parser.add_argument("folder", type=Path)
    parser.add_argument("query")
    parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args()
    evidence = json.loads((args.folder / "evidence.json").read_text())
    print(json.dumps(search_visual(evidence, args.folder, args.query, args.model_dir), indent=2))
