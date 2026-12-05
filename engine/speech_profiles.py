"""Resolve the tested local Whisper installation and supported speech modes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SpeechMode = Literal["standard", "accuracy", "off"]


@dataclass(frozen=True)
class SpeechProfile:
    executable: Path
    model: Path


def resolve_profile(installations: Path, mode: SpeechMode) -> SpeechProfile | None:
    if mode == "off":
        return None
    model_name = {"standard": "ggml-tiny.en.bin", "accuracy": "ggml-base.en.bin"}[mode]
    candidates = sorted(
        installations.glob("whisper-1.8.3.*"),
        key=lambda directory: directory.stat().st_mtime,
        reverse=True,
    )
    for directory in candidates:
        executable = directory / "build" / "bin" / "whisper-cli"
        model = directory / "models" / model_name
        if executable.is_file() and model.is_file():
            return SpeechProfile(executable, model)
    return None
