"""Pipeline controller — orchestrates every stage in order and is the single
entry point used by both the CLI (src/main.py) and the web UI
(src/webui/app.py). Keeping this as one place that calls the stage modules
means either front end stays a thin "View" over the same "Model" logic.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from src.captions import generate_caption_cues
from src.clip_selection import select_clips
from src.config import Config
from src.exceptions import InputValidationError, RenderError, ShortsGeneratorError
from src.logging_setup import get_logger
from src.models import ClipCandidate, MediaInfo, Transcript, Word
from src.synchronization import build_sync_plan
from src.transcription import get_provider
from src.utils.ffmpeg_utils import probe_media, require_binaries
from src.video_renderer import render_clip

logger = get_logger("controller")

ProgressCallback = Callable[[str, dict], None]


@dataclass
class PipelineResult:
    clips: list[ClipCandidate]
    output_paths: list[str]
    failed_clips: list[dict] = field(default_factory=list)
    clips_json_path: str = ""
    # Render context, kept so a caller (e.g. the web UI) can re-render a single
    # clip later — e.g. after the user corrects a misheard caption word.
    transcript: Transcript | None = None
    screen_path: str = ""
    camera_path: str = ""
    resolved_audio_path: str | None = None
    camera_offset_seconds: float = 0.0
    audio_offset_seconds: float = 0.0
    temp_dir: str = ""


def _noop_progress(_stage: str, _data: dict) -> None:
    return None


def _shift_transcript(transcript: Transcript, offset_seconds: float) -> Transcript:
    """Shift a transcript recorded on audio.wav's own clock onto the screen
    (reference) timeline: reference_time = audio_time + audio_offset_seconds.
    """
    if offset_seconds == 0:
        return transcript
    shifted_segments = []
    for seg in transcript.segments:
        words = [
            Word(text=w.text, start=w.start + offset_seconds, end=w.end + offset_seconds, probability=w.probability)
            for w in seg.words
        ]
        shifted_segments.append(
            dataclasses.replace(seg, start=seg.start + offset_seconds, end=seg.end + offset_seconds, words=words)
        )
    return dataclasses.replace(transcript, segments=shifted_segments)


def validate_inputs(screen_path: str, camera_path: str, audio_path: str | None) -> None:
    for label, path in (("screen", screen_path), ("camera", camera_path)):
        if not path or not Path(path).is_file():
            raise InputValidationError(f"{label} file not found: {path}")
        if Path(path).stat().st_size == 0:
            raise InputValidationError(f"{label} file is empty: {path}")

    if audio_path is not None:
        if not Path(audio_path).is_file():
            raise InputValidationError(f"audio file not found: {audio_path}")
        if Path(audio_path).stat().st_size == 0:
            raise InputValidationError(f"audio file is empty: {audio_path}")


def _resolve_audio_source(
    audio_path: str | None,
    camera_info: MediaInfo,
    screen_info: MediaInfo,
    configured_audio_offset: float,
    camera_offset: float,
) -> tuple[str | None, float]:
    """Per the quality requirements, handle a missing standalone audio.wav by
    falling back to an embedded audio track. Returns (path_to_use, effective_offset)
    where effective_offset is expressed on the SAME clock the chosen source
    actually uses (audio.wav's own offset, camera's offset, or 0 for screen).
    """
    if audio_path is not None:
        return audio_path, configured_audio_offset
    if camera_info.has_audio:
        logger.warning("No audio.wav provided — falling back to camera's embedded audio track")
        return camera_info.path, camera_offset
    if screen_info.has_audio:
        logger.warning("No audio.wav provided — falling back to screen's embedded audio track")
        return screen_info.path, 0.0
    logger.warning("No audio source found anywhere — Shorts will be rendered silent")
    return None, 0.0


def run_pipeline(
    config: Config,
    screen_path: str,
    camera_path: str,
    audio_path: str | None,
    output_dir: str | None = None,
    on_progress: ProgressCallback = _noop_progress,
) -> PipelineResult:
    started_at = time.time()
    on_progress("validating", {"message": "Validating input files"})

    require_binaries()
    validate_inputs(screen_path, camera_path, audio_path)

    screen_info = probe_media(screen_path)
    camera_info = probe_media(camera_path)
    logger.info("screen: %.1fs %dx%d | camera: %.1fs %dx%d", screen_info.duration, screen_info.width, screen_info.height, camera_info.duration, camera_info.width, camera_info.height)

    camera_offset = config.sync.get("camera_offset_seconds", 0.0)
    configured_audio_offset = config.sync.get("audio_offset_seconds", 0.0)
    resolved_audio_path, effective_audio_offset = _resolve_audio_source(
        audio_path, camera_info, screen_info, configured_audio_offset, camera_offset
    )

    audio_info = probe_media(resolved_audio_path) if resolved_audio_path else None

    on_progress("syncing", {"message": "Computing stream synchronization"})
    sync_plan = build_sync_plan(
        screen_info,
        camera_info,
        audio_info or screen_info,  # if no audio at all, sync against screen so plan still validates
        camera_offset_seconds=camera_offset,
        audio_offset_seconds=effective_audio_offset if audio_info else 0.0,
    )

    on_progress("transcribing", {"message": "Transcribing audio (this can take a few minutes)"})
    provider = get_provider(config)
    transcribe_source = resolved_audio_path or screen_path
    raw_transcript = provider.transcribe(transcribe_source)
    transcript = _shift_transcript(raw_transcript, effective_audio_offset)

    on_progress("selecting_clips", {"message": "Asking Claude to select the strongest clips"})
    clips = select_clips(config, transcript, source_duration=sync_plan.usable_duration)
    on_progress("clips_selected", {"message": f"Selected {len(clips)} clip(s)", "clips": [c.to_dict() for c in clips]})

    out_dir = Path(output_dir or config.pipeline.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(config.pipeline.temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    rendered: list[tuple[ClipCandidate, str]] = []
    failed_clips: list[dict] = []

    for i, clip in enumerate(clips, start=1):
        on_progress("rendering", {"message": f"Rendering short {i}/{len(clips)}: {clip.title}", "index": i})
        try:
            cues = generate_caption_cues(clip, transcript, config, temp_dir, clip_index=i)

            output_path = str(out_dir / f"short_{i:02d}.mp4")
            render_clip(
                config=config,
                clip_index=i,
                clip=clip,
                screen_path=screen_path,
                camera_path=camera_path,
                audio_path=resolved_audio_path,
                camera_offset_seconds=camera_offset,
                audio_offset_seconds=effective_audio_offset,
                cues=cues,
                output_path=output_path,
                temp_dir=temp_dir,
            )
            rendered.append((clip, output_path))
        except ShortsGeneratorError as exc:
            logger.error("Clip %d ('%s') failed to render: %s", i, clip.title, exc)
            failed_clips.append({"index": i, "title": clip.title, "error": str(exc)})
        except Exception as exc:  # unexpected — still don't kill the whole batch
            logger.exception("Unexpected error rendering clip %d", i)
            failed_clips.append({"index": i, "title": clip.title, "error": f"Unexpected error: {exc}"})

    if not rendered:
        raise RenderError("All clips failed to render — see logs above for per-clip errors.")

    output_paths = [path for _clip, path in rendered]

    clips_json_path = out_dir / "clips.json"
    clips_payload = {
        "generated_at": time.time(),
        "source": {"screen": screen_path, "camera": camera_path, "audio": audio_path},
        "elapsed_seconds": round(time.time() - started_at, 1),
        "clips": [
            {**clip.to_dict(), "output_path": output_path}
            for clip, output_path in rendered
        ],
        "failed_clips": failed_clips,
    }
    clips_json_path.write_text(json.dumps(clips_payload, indent=2), encoding="utf-8")

    if config.pipeline.get("cleanup_temp_on_success", True) and not failed_clips:
        # Clear contents but keep the directory itself (and its .gitkeep) —
        # rmtree()'ing temp_dir outright deletes the tracked placeholder file.
        for child in temp_dir.iterdir():
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        logger.info("Cleaned up temp directory")

    on_progress("done", {"message": "Done", "output_paths": output_paths, "failed_clips": failed_clips})

    return PipelineResult(
        clips=[clip for clip, _path in rendered],
        output_paths=output_paths,
        failed_clips=failed_clips,
        clips_json_path=str(clips_json_path),
        transcript=transcript,
        screen_path=screen_path,
        camera_path=camera_path,
        resolved_audio_path=resolved_audio_path,
        camera_offset_seconds=camera_offset,
        audio_offset_seconds=effective_audio_offset,
        temp_dir=str(temp_dir),
    )
