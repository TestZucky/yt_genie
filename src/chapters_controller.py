"""Chapter Generator controller — orchestrates transcript acquisition + LLM
chapter generation, the single entry point used by the web UI. Parallel to
src/controller.py (the Shorts pipeline's controller) but much lighter: no
media sync/rendering, just YouTube URL -> transcript -> chapter markers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from src.chapter_generation import format_chapters_youtube, generate_chapters
from src.config import Config
from src.models import ChapterCandidate
from src.youtube_transcript import fetch_transcript

ProgressCallback = Callable[[str, dict], None]


@dataclass
class ChapterPipelineResult:
    video_id: str
    video_title: str
    chapters: list[ChapterCandidate]
    formatted_text: str
    source_duration: float = 0.0
    chapters_json: list = field(default_factory=list)


def _noop_progress(_stage: str, _data: dict) -> None:
    return None


def run_chapter_pipeline(
    config: Config,
    youtube_url: str,
    on_progress: ProgressCallback = _noop_progress,
) -> ChapterPipelineResult:
    on_progress("validating", {"message": "Validating URL"})

    temp_dir = Path(config.pipeline.temp_dir)
    video_id, transcript, metadata = fetch_transcript(config, youtube_url, temp_dir, on_progress=on_progress)

    on_progress("generating_chapters", {"message": "Asking the LLM to generate chapter markers"})
    chapters = generate_chapters(config, transcript, source_duration=metadata["duration"])
    formatted = format_chapters_youtube(chapters)

    chapters_json = [{"start_time": c.start_time, "title": c.title} for c in chapters]
    on_progress(
        "done",
        {
            "message": f"Generated {len(chapters)} chapter(s)",
            "chapters": chapters_json,
            "formatted_text": formatted,
            "video_title": metadata.get("title", ""),
        },
    )

    return ChapterPipelineResult(
        video_id=video_id,
        video_title=metadata.get("title", ""),
        chapters=chapters,
        formatted_text=formatted,
        source_duration=metadata["duration"],
        chapters_json=chapters_json,
    )
