"""Local web UI — a thin FastAPI "View" over each service's controller
(controller.run_pipeline for Shorts, chapters_controller.run_chapter_pipeline
for the Chapter Generator). Single-job-per-service model (this is a personal
local tool, not a multi-tenant service): each service runs at most one job at
a time, tracked in its own in-memory JobState guarded by its own lock — so a
Shorts render and a chapter generation run can proceed independently.

Run with:  python -m src.main --ui   (or: make dev)
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.captions import generate_caption_cues
from src.chapters_controller import run_chapter_pipeline
from src.config import load_settings
from src.controller import run_pipeline
from src.exceptions import ShortsGeneratorError
from src.logging_setup import get_logger, setup_logging
from src.subtitle_controller import render as render_subtitled_video
from src.subtitle_controller import transcribe_video
from src.subtitle_studio import DEFAULT_STYLE
from src.video_renderer import render_clip

logger = get_logger("webui")

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".wav", ".m4a", ".aac", ".mp3"}
SUBTITLE_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}

app = FastAPI(title="YouTube Shorts Generator")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@dataclass
class JobState:
    status: str = "idle"  # idle | running | done | error
    stage: str = ""
    message: str = ""
    clips: list = field(default_factory=list)
    output_paths: list = field(default_factory=list)
    failed_clips: list = field(default_factory=list)
    clips_json_path: str = ""
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


_job = JobState()
_job_lock = threading.Lock()

# Render context from the most recent successful Shorts run — kept so a clip's
# captions can be corrected and that one clip re-rendered without redoing the
# whole pipeline. Cleared whenever a new run starts (its source files get
# wiped from disk at that point, so any stale context would be unusable).
_last_run_context: dict = {}
_last_run_lock = threading.Lock()


@dataclass
class ChapterJobState:
    status: str = "idle"  # idle | running | done | error
    stage: str = ""
    message: str = ""
    video_id: str = ""
    video_title: str = ""
    chapters: list = field(default_factory=list)
    formatted_text: str = ""
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


_chapter_job = ChapterJobState()
_chapter_job_lock = threading.Lock()


class ChapterRunRequest(BaseModel):
    youtube_url: str


try:
    _config = load_settings()
    setup_logging(level=_config.logging.get("level", "INFO"), json_output=bool(_config.logging.get("json", False)))
except FileNotFoundError:
    _config = None

_INPUT_DIR = Path("input")
_INPUT_DIR.mkdir(parents=True, exist_ok=True)
_OUTPUT_DIR = Path(_config.pipeline.output_dir) if _config else Path("output")
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(_OUTPUT_DIR)), name="outputs")


@app.get("/")
def index():
    # Cache-bust static assets with their mtime, so a plain browser refresh
    # always picks up CSS/JS edits during local development — no manual
    # version bumps, and no stale-cache confusion.
    html = (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    for asset in ("style.css", "app.js", "chapters.js", "subtitles.js", "nav.js"):
        mtime = int((BASE_DIR / "static" / asset).stat().st_mtime)
        html = html.replace(f"/static/{asset}", f"/static/{asset}?v={mtime}")
    return HTMLResponse(html)


@app.get("/api/config-summary")
def api_config_summary():
    return {
        "config_available": _config is not None,
        "num_shorts": _config.pipeline.num_shorts if _config else 3,
        "llm_provider": _config.llm.provider if _config else "openai",
        "llm_model": _config.llm.model if _config else "gpt-4o",
        "whisper_model": _config.transcription.model_size if _config else "small.en",
        "chapters_min": _config.chapters.min_chapters if _config else 3,
        "chapters_max": _config.chapters.max_chapters if _config else 12,
    }


def _clear_dir(directory: Path) -> None:
    """Wipes a run directory's contents (keeping .gitkeep) so each new job
    starts without leftover input uploads or Shorts from the previous run.
    """
    for child in directory.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _save_upload(upload: UploadFile, label: str) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in UPLOAD_EXTENSIONS:
        raise HTTPException(400, f"{label}: unsupported file type '{suffix or upload.filename}'")

    dest = _INPUT_DIR / (upload.filename or f"{label}{suffix}")
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    upload.file.close()
    logger.info("Saved upload for %s -> %s", label, dest)
    return str(dest)


def _run_job(screen_path: str, camera_path: str, audio_path: str | None) -> None:
    def on_progress(stage: str, data: dict) -> None:
        with _job_lock:
            _job.stage = stage
            _job.message = data.get("message", stage)
            if stage == "clips_selected":
                _job.clips = data.get("clips", [])

    try:
        config = load_settings()
        result = run_pipeline(
            config=config,
            screen_path=screen_path,
            camera_path=camera_path,
            audio_path=audio_path,
            on_progress=on_progress,
        )
        with _job_lock:
            _job.status = "done"
            # Overwrite with the actually-rendered clips, in the same order as
            # output_paths — the "clips_selected" progress event set this to the
            # full pre-render selection, which drifts out of sync with
            # output_paths whenever a clip fails to render (see loop below).
            _job.clips = [c.to_dict() for c in result.clips]
            _job.output_paths = result.output_paths
            _job.failed_clips = result.failed_clips
            _job.clips_json_path = result.clips_json_path
            _job.finished_at = time.time()
            _job.message = f"Generated {len(result.output_paths)} Short(s)"
        with _last_run_lock:
            _last_run_context.clear()
            _last_run_context.update({
                "config": config,
                "clips": result.clips,
                "output_paths": result.output_paths,
                "transcript": result.transcript,
                "screen_path": result.screen_path,
                "camera_path": result.camera_path,
                "resolved_audio_path": result.resolved_audio_path,
                "camera_offset_seconds": result.camera_offset_seconds,
                "audio_offset_seconds": result.audio_offset_seconds,
                "temp_dir": result.temp_dir,
            })
    except ShortsGeneratorError as exc:
        logger.error("Pipeline failed: %s", exc)
        with _job_lock:
            _job.status = "error"
            _job.error = str(exc)
            _job.finished_at = time.time()
    except Exception as exc:  # noqa: BLE001 - surface unexpected errors to the UI too
        logger.exception("Unexpected pipeline failure")
        with _job_lock:
            _job.status = "error"
            _job.error = f"Unexpected error: {exc}\n{traceback.format_exc(limit=3)}"
            _job.finished_at = time.time()


@app.post("/api/run")
async def api_run(screen: UploadFile, camera: UploadFile, audio: UploadFile | None = None):
    """Accepts multipart file uploads directly — three slots:
    screen = screen-capture-only video (required)
    camera = webcam-only video (required)
    audio  = anything with an audio track: a standalone mic recording, OR a
             single combined "full recording" (screen + webcam + audio baked
             together) — only its audio track is used, the video is ignored.
    """
    if _config is None:
        raise HTTPException(500, "config/settings.yaml could not be loaded")

    with _job_lock:
        if _job.status == "running":
            raise HTTPException(409, "A pipeline run is already in progress")

    # Fresh slate: drop the previous run's uploaded inputs and rendered
    # outputs before saving this run's uploads, so runs never mix files.
    _clear_dir(_INPUT_DIR)
    _clear_dir(_OUTPUT_DIR)
    with _last_run_lock:
        _last_run_context.clear()

    screen_path = _save_upload(screen, "screen")
    camera_path = _save_upload(camera, "camera")
    audio_path = _save_upload(audio, "audio") if audio is not None and audio.filename else None

    with _job_lock:
        _job.__init__()  # reset to fresh idle state
        _job.status = "running"
        _job.started_at = time.time()
        _job.message = "Starting..."

    thread = threading.Thread(target=_run_job, args=(screen_path, camera_path, audio_path), daemon=True)
    thread.start()
    return {"status": "started"}


@app.get("/api/status")
def api_status():
    with _job_lock:
        return _job.to_dict()


@app.get("/api/clips")
def api_clips():
    path = _OUTPUT_DIR / "clips.json"
    if not path.exists():
        raise HTTPException(404, "clips.json not found — run the pipeline first")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/download/{filename}")
def download(filename: str):
    path = _OUTPUT_DIR / filename
    if not path.is_file() or path.suffix.lower() != ".mp4":
        raise HTTPException(404, "file not found")
    return FileResponse(str(path), media_type="video/mp4", filename=filename)


def _get_run_clip(index: int) -> tuple[dict, object]:
    ctx = _last_run_context
    if not ctx:
        raise HTTPException(404, "No completed run available to edit captions for")
    clips = ctx["clips"]
    if index < 1 or index > len(clips):
        raise HTTPException(404, f"No clip #{index} in the last run")
    return ctx, clips[index - 1]


def _words_for_clip(transcript, clip) -> list:
    """Words across every segment of `clip`, in segment order — matches the
    order generate_caption_cues() re-derives them in, so a positional
    correction list lines up correctly regardless of segment count.
    """
    words = []
    for seg in clip.segments:
        words.extend(transcript.words_in_range(seg.start_time, seg.end_time))
    return words


@app.get("/api/clips/{index}/words")
def api_clip_words(index: int):
    with _last_run_lock:
        ctx, clip = _get_run_clip(index)
        words = _words_for_clip(ctx["transcript"], clip)
        return {"words": [w.text for w in words], "segment_count": len(clip.segments)}


class CaptionCorrectionRequest(BaseModel):
    words: list[str]


@app.post("/api/clips/{index}/captions")
def api_clip_captions(index: int, body: CaptionCorrectionRequest):
    """Re-renders a single already-generated Short with corrected caption
    text. Word count must stay the same — timings come from the original
    transcription, so this only fixes what a word *says*, not when it's said.
    """
    with _last_run_lock:
        ctx, clip = _get_run_clip(index)
        transcript = ctx["transcript"]
        words = _words_for_clip(transcript, clip)

        if len(body.words) != len(words):
            raise HTTPException(
                400,
                f"Expected {len(words)} word(s) to match the original timing, got {len(body.words)}. "
                "Edit words in place — don't add or remove any.",
            )

        for text, word in zip(body.words, words):
            cleaned = text.strip()
            if cleaned:
                word.text = cleaned

        config = ctx["config"]
        temp_dir = Path(ctx["temp_dir"])
        output_path = ctx["output_paths"][index - 1]
        cues = generate_caption_cues(clip, transcript, config, temp_dir, clip_index=index)

    try:
        render_clip(
            config=config,
            clip_index=index,
            clip=clip,
            screen_path=ctx["screen_path"],
            camera_path=ctx["camera_path"],
            audio_path=ctx["resolved_audio_path"],
            camera_offset_seconds=ctx["camera_offset_seconds"],
            audio_offset_seconds=ctx["audio_offset_seconds"],
            cues=cues,
            output_path=output_path,
            temp_dir=temp_dir,
        )
    except ShortsGeneratorError as exc:
        raise HTTPException(500, f"Re-render failed: {exc}") from exc

    return {"status": "ok", "output_filename": Path(output_path).name, "cache_bust": int(time.time())}


# ---------------------------------------------------------------------------
# Chapter Generator service — independent job state/lock from the Shorts job
# above, so a (usually fast) chapter run can proceed while a Shorts render is
# mid-flight.
# ---------------------------------------------------------------------------

def _run_chapter_job(youtube_url: str) -> None:
    def on_progress(stage: str, data: dict) -> None:
        with _chapter_job_lock:
            _chapter_job.stage = stage
            _chapter_job.message = data.get("message", stage)

    try:
        config = load_settings()
        result = run_chapter_pipeline(config=config, youtube_url=youtube_url, on_progress=on_progress)
        with _chapter_job_lock:
            _chapter_job.status = "done"
            _chapter_job.video_id = result.video_id
            _chapter_job.video_title = result.video_title
            _chapter_job.chapters = result.chapters_json
            _chapter_job.formatted_text = result.formatted_text
            _chapter_job.finished_at = time.time()
            _chapter_job.message = f"Generated {len(result.chapters)} chapter(s)"
    except ShortsGeneratorError as exc:
        logger.error("Chapter pipeline failed: %s", exc)
        with _chapter_job_lock:
            _chapter_job.status = "error"
            _chapter_job.error = str(exc)
            _chapter_job.finished_at = time.time()
    except Exception as exc:  # noqa: BLE001 - surface unexpected errors to the UI too
        logger.exception("Unexpected chapter pipeline failure")
        with _chapter_job_lock:
            _chapter_job.status = "error"
            _chapter_job.error = f"Unexpected error: {exc}\n{traceback.format_exc(limit=3)}"
            _chapter_job.finished_at = time.time()


@app.post("/api/chapters/run")
def api_chapters_run(body: ChapterRunRequest):
    if _config is None:
        raise HTTPException(500, "config/settings.yaml could not be loaded")

    if not body.youtube_url or not body.youtube_url.strip():
        raise HTTPException(400, "youtube_url is required")

    with _chapter_job_lock:
        if _chapter_job.status == "running":
            raise HTTPException(409, "A chapter generation run is already in progress")
        _chapter_job.__init__()  # reset to fresh idle state
        _chapter_job.status = "running"
        _chapter_job.started_at = time.time()
        _chapter_job.message = "Starting..."

    thread = threading.Thread(target=_run_chapter_job, args=(body.youtube_url.strip(),), daemon=True)
    thread.start()
    return {"status": "started"}


@app.get("/api/chapters/status")
def api_chapters_status():
    with _chapter_job_lock:
        return _chapter_job.to_dict()


# ---------------------------------------------------------------------------
# Subtitle Studio service — burns a styled, draggable-position subtitle track
# into any standalone uploaded video. Independent job state/lock, same as
# Chapter Generator above.
# ---------------------------------------------------------------------------

_SUBTITLE_INPUT_DIR = Path("input_subtitles")
_SUBTITLE_INPUT_DIR.mkdir(parents=True, exist_ok=True)
(_SUBTITLE_INPUT_DIR / ".gitkeep").touch(exist_ok=True)
app.mount("/subtitle-source", StaticFiles(directory=str(_SUBTITLE_INPUT_DIR)), name="subtitle_source")


@dataclass
class SubtitleJobState:
    status: str = "idle"  # idle | transcribing | ready | rendering | done | error
    stage: str = ""
    message: str = ""
    video_url: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    words: list = field(default_factory=list)
    default_style: dict = field(default_factory=dict)
    last_style: dict = field(default_factory=dict)
    output_url: str = ""
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


_subtitle_job = SubtitleJobState()
_subtitle_job_lock = threading.Lock()

# Render context from the most recent transcribed video — kept so style/text
# corrections can be re-rendered without re-transcribing. Cleared on every
# new upload (its source file gets replaced on disk at that point).
_subtitle_context: dict = {}
_subtitle_context_lock = threading.Lock()


def _run_subtitle_transcribe(video_path: str) -> None:
    try:
        config = load_settings()
        result = transcribe_video(config, video_path)
        words = [{"text": w.text, "start": w.start, "end": w.end} for w in result.transcript.words()]
        with _subtitle_job_lock:
            _subtitle_job.status = "ready"
            _subtitle_job.stage = "ready"
            _subtitle_job.message = f"Transcribed {len(words)} word(s) — style it and render"
            _subtitle_job.duration = result.media.duration
            _subtitle_job.width = result.media.width
            _subtitle_job.height = result.media.height
            _subtitle_job.words = words
            _subtitle_job.default_style = dict(DEFAULT_STYLE)
            _subtitle_job.last_style = dict(DEFAULT_STYLE)
            _subtitle_job.finished_at = time.time()
        with _subtitle_context_lock:
            _subtitle_context.clear()
            _subtitle_context.update({
                "config": config,
                "video_path": video_path,
                "transcript": result.transcript,
                "temp_dir": Path(config.pipeline.temp_dir),
                "width": result.media.width,
                "height": result.media.height,
            })
    except ShortsGeneratorError as exc:
        logger.error("Subtitle transcription failed: %s", exc)
        with _subtitle_job_lock:
            _subtitle_job.status = "error"
            _subtitle_job.error = str(exc)
            _subtitle_job.finished_at = time.time()
    except Exception as exc:  # noqa: BLE001 - surface unexpected errors to the UI too
        logger.exception("Unexpected subtitle transcription failure")
        with _subtitle_job_lock:
            _subtitle_job.status = "error"
            _subtitle_job.error = f"Unexpected error: {exc}\n{traceback.format_exc(limit=3)}"
            _subtitle_job.finished_at = time.time()


@app.post("/api/subtitles/upload")
async def api_subtitles_upload(video: UploadFile):
    if _config is None:
        raise HTTPException(500, "config/settings.yaml could not be loaded")

    with _subtitle_job_lock:
        if _subtitle_job.status in ("transcribing", "rendering"):
            raise HTTPException(409, "A subtitle job is already in progress")

    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in SUBTITLE_VIDEO_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix or video.filename}' — upload a video file")

    _clear_dir(_SUBTITLE_INPUT_DIR)
    with _subtitle_context_lock:
        _subtitle_context.clear()

    dest = _SUBTITLE_INPUT_DIR / (video.filename or f"video{suffix}")
    with dest.open("wb") as f:
        shutil.copyfileobj(video.file, f)
    video.file.close()
    logger.info("Saved subtitle-studio upload -> %s", dest)

    with _subtitle_job_lock:
        _subtitle_job.__init__()  # reset to fresh idle state
        _subtitle_job.status = "transcribing"
        _subtitle_job.stage = "transcribing"
        _subtitle_job.message = "Transcribing video (this can take a few minutes)…"
        _subtitle_job.video_url = f"/subtitle-source/{dest.name}"
        _subtitle_job.started_at = time.time()

    thread = threading.Thread(target=_run_subtitle_transcribe, args=(str(dest),), daemon=True)
    thread.start()
    return {"status": "started"}


@app.get("/api/subtitles/status")
def api_subtitles_status():
    with _subtitle_job_lock:
        return _subtitle_job.to_dict()


class SubtitleStyleModel(BaseModel):
    background_color: str | None = None
    background_opacity: float | None = None
    background_box: bool | None = None
    font_color: str | None = None
    font_size: int | None = None
    max_width_pct: float | None = None
    max_chars_per_line: int | None = None
    x_pct: float | None = None
    y_pct: float | None = None


class SubtitleRenderRequest(BaseModel):
    words: list[str]
    style: SubtitleStyleModel = SubtitleStyleModel()


def _run_subtitle_render(words: list[str], style_overrides: dict) -> None:
    with _subtitle_context_lock:
        ctx = dict(_subtitle_context)

    if not ctx:
        with _subtitle_job_lock:
            _subtitle_job.status = "error"
            _subtitle_job.error = "No transcribed video available — upload one first"
            _subtitle_job.finished_at = time.time()
        return

    transcript = ctx["transcript"]
    all_words = transcript.words()
    if len(words) != len(all_words):
        with _subtitle_job_lock:
            _subtitle_job.status = "error"
            _subtitle_job.error = (
                f"Expected {len(all_words)} word(s) to match the original timing, got {len(words)}. "
                "Edit words in place — don't add or remove any."
            )
            _subtitle_job.finished_at = time.time()
        return

    for text, word in zip(words, all_words):
        cleaned = text.strip()
        if cleaned:
            word.text = cleaned

    try:
        video_path = ctx["video_path"]
        output_path = str(_OUTPUT_DIR / f"subtitled_{Path(video_path).stem}.mp4")
        _output_path, style = render_subtitled_video(
            config=ctx["config"],
            video_path=video_path,
            transcript=transcript,
            video_width=ctx["width"],
            video_height=ctx["height"],
            style_overrides=style_overrides,
            temp_dir=Path(ctx["temp_dir"]),
            output_path=output_path,
        )
        with _subtitle_job_lock:
            _subtitle_job.status = "done"
            _subtitle_job.stage = "done"
            _subtitle_job.message = "Subtitled video ready"
            _subtitle_job.last_style = style
            _subtitle_job.output_url = f"/outputs/{Path(output_path).name}?t={int(time.time())}"
            _subtitle_job.finished_at = time.time()
    except ShortsGeneratorError as exc:
        logger.error("Subtitle render failed: %s", exc)
        with _subtitle_job_lock:
            _subtitle_job.status = "error"
            _subtitle_job.error = str(exc)
            _subtitle_job.finished_at = time.time()
    except Exception as exc:  # noqa: BLE001 - surface unexpected errors to the UI too
        logger.exception("Unexpected subtitle render failure")
        with _subtitle_job_lock:
            _subtitle_job.status = "error"
            _subtitle_job.error = f"Unexpected error: {exc}\n{traceback.format_exc(limit=3)}"
            _subtitle_job.finished_at = time.time()


@app.post("/api/subtitles/render")
def api_subtitles_render(body: SubtitleRenderRequest):
    with _subtitle_job_lock:
        if _subtitle_job.status in ("transcribing", "rendering"):
            raise HTTPException(409, "A subtitle job is already in progress")
        if _subtitle_job.status not in ("ready", "done", "error"):
            raise HTTPException(409, "Upload and transcribe a video first")
        _subtitle_job.status = "rendering"
        _subtitle_job.stage = "rendering"
        _subtitle_job.message = "Rendering subtitled video (this can take a while for longer videos)…"
        _subtitle_job.error = None

    style_overrides = {k: v for k, v in body.style.model_dump().items() if v is not None}
    thread = threading.Thread(target=_run_subtitle_render, args=(body.words, style_overrides), daemon=True)
    thread.start()
    return {"status": "started"}
