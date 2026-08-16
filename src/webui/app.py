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

from src.chapters_controller import run_chapter_pipeline
from src.config import load_settings
from src.controller import run_pipeline
from src.exceptions import ShortsGeneratorError
from src.logging_setup import get_logger, setup_logging

logger = get_logger("webui")

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".wav", ".m4a", ".aac", ".mp3"}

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
    for asset in ("style.css", "app.js", "chapters.js", "nav.js"):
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
            _job.output_paths = result.output_paths
            _job.failed_clips = result.failed_clips
            _job.clips_json_path = result.clips_json_path
            _job.finished_at = time.time()
            _job.message = f"Generated {len(result.output_paths)} Short(s)"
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
