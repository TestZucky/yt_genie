"""Subtitle Studio controller — orchestrates transcribing a standalone
uploaded video and burning in a styled, word-corrected, draggable-position
subtitle track. Parallel to chapters_controller.py but works on a local
video file instead of a YouTube URL, and has no LLM step: transcription
timings are used as-is, only the words themselves are ever corrected.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import Config
from src.exceptions import InputValidationError
from src.models import MediaInfo, Transcript
from src.subtitle_studio import generate_cues, normalize_style, render_subtitled_video
from src.transcription import get_provider
from src.utils.ffmpeg_utils import probe_media, require_binaries


@dataclass
class SubtitleTranscription:
    media: MediaInfo
    transcript: Transcript


def transcribe_video(config: Config, video_path: str) -> SubtitleTranscription:
    require_binaries()
    media = probe_media(video_path)
    if media.width <= 0 or media.height <= 0:
        raise InputValidationError(
            f"{video_path} has no video stream — Subtitle Studio needs a video file, not audio-only."
        )
    transcript = get_provider(config).transcribe(video_path)
    return SubtitleTranscription(media=media, transcript=transcript)


def render(
    config: Config,
    video_path: str,
    transcript: Transcript,
    video_width: int,
    video_height: int,
    style_overrides: dict,
    temp_dir: Path,
    output_path: str,
) -> tuple[str, dict]:
    style = normalize_style(style_overrides)
    cues = generate_cues(transcript, style, video_width, video_height, temp_dir)
    media = probe_media(video_path)
    render_subtitled_video(video_path, cues, output_path, config.encoding, media.duration, source_fps=media.fps)
    return output_path, style
