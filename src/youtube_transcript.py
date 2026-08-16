"""Transcript acquisition for a remote YouTube video: captions-first, with a
local-Whisper fallback when captions are unavailable.

Sibling to src/transcription.py (which transcribes local audio files) — this
module is only responsible for turning a YouTube URL into a Transcript, by
whichever means is available:

  1. YouTube's own captions/auto-captions, via youtube-transcript-api — free,
     instant, no download.
  2. If captions are disabled/missing: download audio with yt-dlp and hand it
     to the *same* FasterWhisperProvider the Shorts pipeline uses.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from src.config import Config
from src.exceptions import AudioDownloadError, InvalidYouTubeURLError, TranscriptFetchError
from src.logging_setup import get_logger
from src.models import Transcript, TranscriptSegment
from src.transcription import get_provider
from src.utils.ffmpeg_utils import require_binaries

logger = get_logger("youtube_transcript")

ProgressCallback = Callable[[str, dict], None]

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

_URL_PATTERNS = [
    re.compile(r"(?:youtube\.com/watch\?(?:.*&)?v=)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtu\.be/)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtube\.com/shorts/)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtube\.com/embed/)([A-Za-z0-9_-]{11})"),
]


def _noop_progress(_stage: str, _data: dict) -> None:
    return None


def extract_video_id(url_or_id: str) -> str:
    candidate = (url_or_id or "").strip()
    if not candidate:
        raise InvalidYouTubeURLError("No YouTube URL/ID provided.")

    if _VIDEO_ID_RE.match(candidate):
        return candidate

    for pattern in _URL_PATTERNS:
        match = pattern.search(candidate)
        if match:
            return match.group(1)

    raise InvalidYouTubeURLError(
        f"Could not extract a video ID from '{url_or_id}'. "
        "Paste a full YouTube URL (youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...)."
    )


def fetch_video_metadata(video_id: str) -> dict:
    import yt_dlp  # noqa: PLC0415

    url = f"https://www.youtube.com/watch?v={video_id}"
    opts = {"skip_download": True, "quiet": True, "no_warnings": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise TranscriptFetchError(f"Failed to fetch video metadata for '{video_id}': {exc}") from exc

    return {
        "duration": float(info.get("duration") or 0.0),
        "title": info.get("title") or "",
    }


def fetch_captions(video_id: str, languages: list[str]) -> Transcript | None:
    from youtube_transcript_api import YouTubeTranscriptApi  # noqa: PLC0415
    from youtube_transcript_api._errors import (  # noqa: PLC0415
        CouldNotRetrieveTranscript,
        NoTranscriptFound,
        TranscriptsDisabled,
    )

    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=languages)
    except (TranscriptsDisabled, NoTranscriptFound, CouldNotRetrieveTranscript) as exc:
        logger.info("No usable YouTube captions for %s (%s) — will fall back to Whisper", video_id, type(exc).__name__)
        return None
    except Exception as exc:
        raise TranscriptFetchError(f"Fetching captions for '{video_id}' failed: {exc}") from exc

    segments = [
        TranscriptSegment(text=cue.text.strip(), start=cue.start, end=cue.start + cue.duration, words=[])
        for cue in fetched
        if cue.text.strip()
    ]
    if not segments:
        return None

    duration = max(seg.end for seg in segments)
    return Transcript(segments=segments, language=fetched.language_code or languages[0], duration=duration)


def download_audio(video_id: str, dest_dir: Path) -> Path:
    import yt_dlp  # noqa: PLC0415

    dest_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={video_id}"
    outtmpl = str(dest_dir / f"{video_id}_audio.%(ext)s")
    opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            audio_path = Path(ydl.prepare_filename(info))
    except Exception as exc:
        raise AudioDownloadError(f"Failed to download audio for '{video_id}': {exc}") from exc

    if not audio_path.is_file():
        raise AudioDownloadError(f"yt-dlp reported success but no audio file found at {audio_path}")
    return audio_path


def fetch_transcript(
    config: Config,
    youtube_url: str,
    temp_dir: Path,
    on_progress: ProgressCallback = _noop_progress,
) -> tuple[str, Transcript, dict]:
    video_id = extract_video_id(youtube_url)

    on_progress("validating", {"message": "Looking up video metadata"})
    metadata = fetch_video_metadata(video_id)

    ccfg = config.chapters
    languages = list(ccfg.get("caption_languages", ["en"]) or ["en"])

    on_progress("fetching_captions", {"message": "Checking for YouTube captions"})
    transcript = fetch_captions(video_id, languages)
    if transcript is not None:
        return video_id, transcript, metadata

    if not bool(ccfg.get("whisper_fallback_enabled", True)):
        raise TranscriptFetchError(
            f"No captions available for '{video_id}' and Whisper fallback is disabled "
            "(chapters.whisper_fallback_enabled: false)."
        )

    require_binaries()

    on_progress("downloading_audio", {"message": "No captions found — downloading audio"})
    audio_path = download_audio(video_id, temp_dir)

    try:
        on_progress("transcribing", {"message": "Transcribing audio locally (this can take a few minutes)"})
        provider = get_provider(config)
        transcript = provider.transcribe(audio_path)
    finally:
        audio_path.unlink(missing_ok=True)

    return video_id, transcript, metadata
