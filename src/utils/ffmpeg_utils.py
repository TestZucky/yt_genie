"""Thin wrappers around ffmpeg / ffprobe: probing media, running commands with
proper error surfacing. No dependency on ffmpeg-python — we build argv lists
directly so exact filter graphs stay auditable.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from src.exceptions import FFmpegNotFoundError, MediaProbeError, RenderError
from src.logging_setup import get_logger
from src.models import MediaInfo

logger = get_logger("ffmpeg_utils")


def require_binaries() -> None:
    missing = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
    if missing:
        raise FFmpegNotFoundError(
            f"Required binaries not found on PATH: {', '.join(missing)}. "
            "Install ffmpeg (e.g. `brew install ffmpeg`) and try again."
        )


def probe_media(path: str | Path) -> MediaInfo:
    path = Path(path)
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError(f"ffprobe timed out probing {path}") from exc

    if result.returncode != 0:
        raise MediaProbeError(f"ffprobe failed on {path}: {result.stderr.strip()}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"ffprobe returned invalid JSON for {path}") from exc

    fmt = data.get("format", {})
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if video_stream is None and audio_stream is None:
        raise MediaProbeError(f"{path} has no video or audio streams — is it a valid media file?")

    duration = float(fmt.get("duration") or (video_stream or audio_stream or {}).get("duration") or 0.0)
    if duration <= 0:
        raise MediaProbeError(f"{path} reports zero or unknown duration")

    width = int(video_stream.get("width", 0)) if video_stream else 0
    height = int(video_stream.get("height", 0)) if video_stream else 0

    fps = 0.0
    if video_stream:
        rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
        try:
            num, den = rate.split("/")
            fps = float(num) / float(den) if float(den) != 0 else 0.0
        except (ValueError, ZeroDivisionError):
            fps = 0.0

    return MediaInfo(
        path=str(path),
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        has_audio=audio_stream is not None,
    )


def run_ffmpeg(args: list[str], *, description: str, timeout: int = 900) -> None:
    """Run an ffmpeg command (args should NOT include the leading 'ffmpeg').
    Raises RenderError with captured stderr on failure.
    """
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    logger.debug("Running ffmpeg (%s): %s", description, " ".join(cmd))
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RenderError(f"ffmpeg timed out during: {description}") from exc

    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-40:])
        raise RenderError(f"ffmpeg failed during '{description}':\n{tail}")
