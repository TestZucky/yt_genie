"""Subtitle Studio: burn a word-level, timestamp-synced subtitle track into
any standalone uploaded video — independent of the Shorts screen+camera
pipeline (src/video_renderer.py) and its config-driven layout.

Reuses captions.py's cue-image rendering (text wrapping, background box,
font/outline drawing) since it already takes a `.get()`-style config object
for styling — a plain `Config(style_dict)` wrapper satisfies that without
duplicating the drawing code. Positioning, however, comes entirely from a
user-editable `style` dict (draggable x_pct/y_pct anchor, as a fraction of
the source video's own resolution) rather than the Shorts layout's fixed
top/below_camera/bottom anchors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.captions import _chunk_words, _render_cue_image, resolve_font  # reuse cue-image rendering
from src.config import Config
from src.exceptions import CaptionGenerationError
from src.logging_setup import get_logger
from src.models import Transcript, TranscriptSegment
from src.utils.ffmpeg_utils import run_ffmpeg
from src.word_alignment import align_word_corrections

logger = get_logger("subtitle_studio")

DEFAULT_STYLE = {
    "font_size": 54,
    "font_color": "#FFFFFF",
    "background_color": "#000000",
    "background_opacity": 0.65,
    "background_box": True,
    "outline_width": 0,
    "outline_color": "#000000",
    "max_chars_per_line": 26,
    "max_width_pct": 0.86,   # cue box width, as a fraction of the video's own width
    "x_pct": 0.5,            # cue box center-x, as a fraction of the video's own width
    "y_pct": 0.82,           # cue box center-y, as a fraction of the video's own height
}


@dataclass
class SubtitleCue:
    start: float  # seconds, relative to the video's own start
    end: float
    image_path: str
    x: int
    y: int


def normalize_style(overrides: dict | None) -> dict:
    """Merges `overrides` (e.g. from a web request) onto DEFAULT_STYLE and
    clamps every value to a sane range — the request body is unvalidated
    client input, so this is the boundary that keeps a bad value (negative
    opacity, an off-canvas position) from reaching Pillow/ffmpeg.
    """
    style = dict(DEFAULT_STYLE)
    if overrides:
        for key in DEFAULT_STYLE:
            if key in overrides and overrides[key] is not None:
                style[key] = overrides[key]

    style["font_size"] = max(20, min(120, int(style["font_size"])))
    style["background_opacity"] = max(0.0, min(1.0, float(style["background_opacity"])))
    style["background_box"] = bool(style["background_box"])
    style["max_width_pct"] = max(0.2, min(1.0, float(style["max_width_pct"])))
    style["max_chars_per_line"] = max(8, min(60, int(style["max_chars_per_line"])))
    style["x_pct"] = max(0.0, min(1.0, float(style["x_pct"])))
    style["y_pct"] = max(0.0, min(1.0, float(style["y_pct"])))
    return style


def apply_word_corrections(transcript: Transcript, edited_words: list[str]) -> Transcript:
    """Builds a new transcript whose text is `edited_words` but whose timings
    come from `transcript` — diff-aligned, so the counts need not match (see
    word_alignment.py). `transcript` itself is not mutated, so repeated
    corrections always re-align against the pristine transcription.
    """
    out = align_word_corrections(transcript.words(), edited_words)
    segment = TranscriptSegment(
        text=" ".join(w.text for w in out), start=out[0].start, end=out[-1].end, words=out
    )
    return Transcript(segments=[segment], language=transcript.language, duration=transcript.duration)


def generate_cues(transcript: Transcript, style: dict, video_width: int, video_height: int, temp_dir: Path) -> list[SubtitleCue]:
    """Chunks the transcript's words into readable cues (same wrapping logic
    as the Shorts pipeline) and anchors each cue image at (x_pct, y_pct) of
    the video's own resolution — clamped so it never renders off-canvas.
    """
    ccfg = Config(style)
    font = resolve_font(None, int(style["font_size"]))
    max_width_px = max(40, int(style["max_width_pct"] * video_width))

    cue_dir = temp_dir / "subtitle_studio_cues"
    cue_dir.mkdir(parents=True, exist_ok=True)

    words = [w for w in transcript.words() if w.text.strip()]
    chunks = _chunk_words(words, int(style["max_chars_per_line"]))

    cues: list[SubtitleCue] = []
    for i, chunk in enumerate(chunks):
        text = " ".join(w.text.strip() for w in chunk)
        try:
            img = _render_cue_image(text, ccfg, font, max_width_px)
        except Exception as exc:
            raise CaptionGenerationError(f"Failed to render subtitle cue {i} ('{text}'): {exc}") from exc

        image_path = cue_dir / f"cue_{i:04d}.png"
        img.save(image_path)

        x = int(style["x_pct"] * video_width - img.width / 2)
        y = int(style["y_pct"] * video_height - img.height / 2)
        x = max(0, min(x, max(0, video_width - img.width)))
        y = max(0, min(y, max(0, video_height - img.height)))

        cues.append(SubtitleCue(start=chunk[0].start, end=chunk[-1].end, image_path=str(image_path), x=x, y=y))

    logger.info("Generated %d subtitle cue(s) for a %dx%d video", len(cues), video_width, video_height)
    return cues


def render_subtitled_video(
    video_path: str, cues: list[SubtitleCue], output_path: str, encoding: Config, duration: float, source_fps: float = 0.0
) -> str:
    """Overlays each cue PNG onto the source video, timed via `enable=between(t,...)`
    — the same overlay-per-cue approach video_renderer.py uses, minus the
    canvas/screen/camera compositing (there's only one video stream here).

    `duration` must be passed as an explicit `-t` output bound: each cue PNG
    is a `-loop 1` (infinite) image input, and once the real video input hits
    EOF, ffmpeg's overlay filter just keeps repeating its last frame against
    the still-live image inputs — without `-t`, encoding never terminates.

    `source_fps` preserves the uploaded video's own frame rate instead of
    forcing it to config.encoding.fps (a Shorts-pipeline default tuned for
    30fps output) — otherwise e.g. a 60fps upload would silently get
    downsampled to 30fps, dropping half its frames.
    """
    args: list[str] = ["-thread_queue_size", "1024", "-i", video_path]
    for cue in cues:
        args += ["-thread_queue_size", "1024", "-loop", "1", "-i", cue.image_path]

    filters: list[str] = []
    current = "0:v"
    for i, cue in enumerate(cues):
        input_idx = i + 1
        next_label = f"vc{i}"
        filters.append(
            f"[{current}][{input_idx}:v]overlay={cue.x}:{cue.y}:"
            f"enable='between(t,{cue.start:.3f},{cue.end:.3f})'[{next_label}]"
        )
        current = next_label

    fps = source_fps if source_fps > 0 else float(encoding.get("fps", 30))
    pixfmt = encoding.get("pixel_format", "yuv420p")
    filters.append(f"[{current}]fps={fps:.3f},format={pixfmt}[vout]")

    args += [
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-map", "0:a?",
        "-c:v", encoding.get("video_codec", "libx264"),
        "-preset", encoding.get("preset", "medium"),
        "-crf", str(encoding.get("crf", 18)),
        "-c:a", encoding.get("audio_codec", "aac"),
        "-b:a", encoding.get("audio_bitrate", "192k"),
        "-r", f"{fps:.3f}",
        "-pix_fmt", pixfmt,
        "-movflags", "+faststart",
        "-t", f"{duration:.3f}",
        output_path,
    ]

    logger.info("Rendering subtitled video -> %s (%d cues)", output_path, len(cues))
    run_ffmpeg(args, description="render subtitled video", timeout=1800)
    logger.info("Subtitled video rendered successfully")
    return output_path
