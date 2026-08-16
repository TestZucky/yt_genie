"""Synchronization between the three independently-recorded OBS sources.

screen.mp4 is treated as the reference timeline (t=0). camera_offset_seconds
and audio_offset_seconds describe how far the camera / audio streams need to
be shifted to line up with the screen stream:

    aligned_stream_time = source_stream_time + offset

- offset > 0: the source stream is "ahead" of screen and needs to be DELAYED
  to line up (we apply ffmpeg -itsoffset on that input).
- offset < 0: the source stream is "behind" and needs its head TRIMMED
  (we apply -ss on that input before the -i).
- offset == 0: no adjustment.

This module only computes the ffmpeg input-side args and validates the
resulting usable duration — it does not do any scaling/composition, which is
video_renderer's job.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.exceptions import InputValidationError
from src.logging_setup import get_logger
from src.models import MediaInfo

logger = get_logger("synchronization")


@dataclass
class StreamInputArgs:
    """ffmpeg input-side args for one source, expressed as a list to splice
    directly before `-i <path>`. Empty list if no adjustment is needed.
    """

    pre_input_args: list[str]
    path: str


@dataclass
class SyncPlan:
    screen: StreamInputArgs
    camera: StreamInputArgs
    audio: StreamInputArgs
    usable_duration: float  # seconds of aligned timeline all three streams cover


def _offset_args(offset_seconds: float, path: str) -> StreamInputArgs:
    if offset_seconds > 0:
        return StreamInputArgs(pre_input_args=["-itsoffset", f"{offset_seconds:.3f}"], path=path)
    if offset_seconds < 0:
        return StreamInputArgs(pre_input_args=["-ss", f"{abs(offset_seconds):.3f}"], path=path)
    return StreamInputArgs(pre_input_args=[], path=path)


def build_sync_plan(
    screen_info: MediaInfo,
    camera_info: MediaInfo,
    audio_info: MediaInfo,
    camera_offset_seconds: float,
    audio_offset_seconds: float,
) -> SyncPlan:
    screen_args = _offset_args(0.0, screen_info.path)
    camera_args = _offset_args(camera_offset_seconds, camera_info.path)
    audio_args = _offset_args(audio_offset_seconds, audio_info.path)

    # Usable duration = shortest of the three streams once each stream's own
    # offset is accounted for. Aligned end-of-content for a delayed
    # (offset>0) stream is offset + duration; for a trimmed (offset<0)
    # stream it's duration - |offset|.
    screen_end = screen_info.duration

    def aligned_end(duration: float, offset: float) -> float:
        if offset >= 0:
            return offset + duration
        return max(duration + offset, 0.0)  # offset negative here

    camera_end = aligned_end(camera_info.duration, camera_offset_seconds)
    audio_end = aligned_end(audio_info.duration, audio_offset_seconds)

    usable_duration = min(screen_end, camera_end, audio_end)
    if usable_duration <= 1.0:
        raise InputValidationError(
            "Configured sync offsets leave less than 1 second of overlapping "
            f"content across screen ({screen_end:.1f}s), camera ({camera_end:.1f}s) "
            f"and audio ({audio_end:.1f}s). Check sync.camera_offset_seconds / "
            "sync.audio_offset_seconds in config/settings.yaml."
        )

    logger.info(
        "Sync plan: usable_duration=%.1fs (screen=%.1fs camera=%.1fs audio=%.1fs, "
        "camera_offset=%.2fs audio_offset=%.2fs)",
        usable_duration, screen_end, camera_end, audio_end,
        camera_offset_seconds, audio_offset_seconds,
    )

    return SyncPlan(screen=screen_args, camera=camera_args, audio=audio_args, usable_duration=usable_duration)
