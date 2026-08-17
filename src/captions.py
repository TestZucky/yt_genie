"""Caption generation: word-level transcript -> transparent PNG overlays.

Deliberately does NOT use ffmpeg's `drawtext`/`subtitles` filters — this
machine's ffmpeg build has no libass/freetype support (common on the plain
Homebrew `ffmpeg` formula; `ffmpeg-full` has it, this project doesn't require
it). Instead we render each caption "cue" as a transparent PNG with Pillow
(bundles its own font rasterizer) and let video_renderer composite them with
a plain `overlay` filter, timed via `enable='between(t,start,end)'`. This
also gives full control over styling without depending on ASS subtitle
formatting at all.

No flashy per-letter/word animation by default (clean, readable captions per
the project brief) — `highlight_current_word` opts into karaoke-style
per-word highlighting if desired.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.config import Config
from src.exceptions import CaptionGenerationError
from src.logging_setup import get_logger
from src.models import ClipCandidate, Transcript, Word

logger = get_logger("captions")

_FALLBACK_FONT_CANDIDATES = {
    "Darwin": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ],
    "Windows": [
        "C:\\Windows\\Fonts\\arialbd.ttf",
        "C:\\Windows\\Fonts\\segoeuib.ttf",
    ],
    "Linux": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
}


@dataclass
class CaptionCue:
    start: float  # seconds, relative to the clip (0 == clip start)
    end: float
    image_path: str
    x: int
    y: int


def resolve_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont:
    candidates = [font_path] if font_path else []
    candidates.append(str(Path("assets/fonts/CustomBold.ttf")))
    candidates.extend(_FALLBACK_FONT_CANDIDATES.get(platform.system(), []))

    for candidate in candidates:
        if candidate and Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue

    logger.warning(
        "No bold TrueType font found (checked %s). Falling back to a small bitmap font — "
        "captions will look poor. Set layout.captions.font_path in config/settings.yaml, "
        "or drop a .ttf into assets/fonts/.",
        candidates,
    )
    return ImageFont.load_default()


def hex_to_rgba(hex_color: str, opacity: float = 1.0) -> tuple[int, int, int, int]:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return (r, g, b, int(255 * opacity))


def _chunk_words(words: list[Word], max_chars_per_line: int, max_lines: int = 2) -> list[list[Word]]:
    """Greedily group words into caption cues that actually wrap to
    <= max_lines lines at max_chars_per_line (checked via the same wrapper
    used at render time, not just a flat character budget — a char-count
    heuristic alone under-packs and lets cues spill onto an extra line).
    """
    chunks: list[list[Word]] = []
    current: list[Word] = []
    current_texts: list[str] = []
    for word in words:
        text = word.text.strip()
        if not text:
            continue
        # Start a new chunk on a hard pause (>0.6s gap) so captions don't
        # bridge across dead air.
        gap = word.start - current[-1].end if current else 0.0
        candidate_texts = [*current_texts, text]
        fits = len(_wrap_words(candidate_texts, max_chars_per_line)) <= max_lines
        if current and (not fits or gap > 0.6):
            chunks.append(current)
            current, current_texts = [word], [text]
        else:
            current.append(word)
            current_texts.append(text)
    if current:
        chunks.append(current)
    return chunks


def _wrap_words(words: list[str], max_chars_per_line: int) -> list[list[str]]:
    lines: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        added_len = len(word) + (1 if current else 0)
        if current and current_len + added_len > max_chars_per_line:
            lines.append(current)
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added_len
    if current:
        lines.append(current)
    return lines


def _render_cue_image(
    text: str,
    ccfg: Config,
    font: ImageFont.FreeTypeFont,
    max_width_px: int,
    highlight_index: int | None = None,
) -> Image.Image:
    """Renders `text`. If highlight_index is not None, it's a 0-based index
    into the whitespace-split words of `text` that gets drawn in
    layout.captions.highlight_color instead of the normal font color
    (karaoke-style — off by default via highlight_current_word: false).
    """
    words = text.split()
    lines = _wrap_words(words, int(ccfg.get("max_chars_per_line", 26)))

    dummy = Image.new("RGBA", (10, 10))
    draw = ImageDraw.Draw(dummy)
    outline_width = int(ccfg.get("outline_width", 6))
    space_width = draw.textlength(" ", font=font)

    line_metrics = []  # (total_width, height, [(word, word_width), ...])
    for line_words in lines:
        word_widths = [draw.textlength(w, font=font) for w in line_words]
        total_width = sum(word_widths) + space_width * (len(line_words) - 1)
        bbox = draw.textbbox((0, 0), " ".join(line_words) or " ", font=font, stroke_width=outline_width)
        line_metrics.append((total_width, bbox[3] - bbox[1], list(zip(line_words, word_widths))))

    line_height = max((h for _, h, _ in line_metrics), default=font.size) + 14
    text_width = max((w for w, _, _ in line_metrics), default=0)

    pad_x, pad_y = 28, 18
    img_width = int(min(max(text_width + pad_x * 2, 40), max_width_px + pad_x * 2))
    img_height = int(line_height * len(lines) + pad_y * 2)

    img = Image.new("RGBA", (img_width, img_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if ccfg.get("background_box", True):
        bg_color = hex_to_rgba(ccfg.get("background_color", "#000000"), float(ccfg.get("background_opacity", 0.55)))
        draw.rounded_rectangle([0, 0, img_width, img_height], radius=14, fill=bg_color)

    font_color = hex_to_rgba(ccfg.get("font_color", "#FFFFFF"))
    outline_color = hex_to_rgba(ccfg.get("outline_color", "#000000"))
    highlight_color = hex_to_rgba(ccfg.get("highlight_color", "#FFD54A"))

    word_cursor = 0
    y = pad_y
    for total_width, _h, word_pairs in line_metrics:
        x = (img_width - total_width) / 2
        for word, width in word_pairs:
            color = highlight_color if word_cursor == highlight_index else font_color
            draw.text((x, y), word, font=font, fill=color, stroke_width=outline_width, stroke_fill=outline_color)
            x += width + space_width
            word_cursor += 1
        y += line_height

    return img


def _compute_anchor(config: Config, image_width: int, image_height: int) -> tuple[int, int]:
    layout = config.layout
    ccfg = layout.captions
    canvas_w = int(layout.output_width)
    canvas_h = int(layout.output_height)
    position = ccfg.get("position", "top")
    margin = 24

    if position == "top":
        y = int(ccfg.get("top_offset", 70))
    elif position == "below_camera":
        cam = layout.camera
        y = int(cam.box_y) + int(cam.box_height) + margin
    elif position == "overlay_camera_bottom":
        cam = layout.camera
        y = int(cam.box_y) + int(cam.box_height) - image_height - margin
    else:
        y = int(ccfg.get("y_offset", canvas_h - image_height - margin))

    y = max(0, min(y, canvas_h - image_height - margin))
    x = (canvas_w - image_width) // 2
    return x, y


def generate_caption_cues(
    clip: ClipCandidate,
    transcript: Transcript,
    config: Config,
    temp_dir: Path,
    clip_index: int,
) -> list[CaptionCue]:
    """Builds caption cues for every segment of `clip`, timed onto the
    stitched OUTPUT timeline the renderer will produce — segment 0 occupies
    [0, seg0.duration), segment 1 occupies [seg0.duration, seg0.duration +
    seg1.duration), and so on. Words are looked up per-segment (via
    `transcript.words_in_range`) so a chunk never bridges across a hard cut
    between segments.
    """
    ccfg = config.layout.captions
    font = resolve_font(ccfg.get("font_path"), int(ccfg.get("font_size", 54)))
    max_width_px = int(ccfg.get("max_width_px", 980))

    caption_dir = temp_dir / f"captions_{clip_index}"
    caption_dir.mkdir(parents=True, exist_ok=True)

    highlight_mode = bool(ccfg.get("highlight_current_word", False))
    cues: list[CaptionCue] = []
    cue_counter = 0
    output_offset = 0.0

    for seg_idx, seg in enumerate(clip.segments):
        words = transcript.words_in_range(seg.start_time, seg.end_time)
        if not words:
            logger.warning(
                "No words found in clip %d segment %d [%.1f, %.1f] — no captions for this segment",
                clip_index, seg_idx, seg.start_time, seg.end_time,
            )
            output_offset += seg.duration
            continue

        chunks = _chunk_words(words, int(ccfg.get("max_chars_per_line", 26)))

        for chunk in chunks:
            chunk_words = [w for w in chunk if w.text.strip()]
            if not chunk_words:
                continue
            text = " ".join(w.text.strip() for w in chunk_words)

            # highlight_index values to render: [None] for a single plain cue per
            # chunk, or one per-word index when karaoke-style highlighting is on.
            highlight_indices: list[int | None] = list(range(len(chunk_words))) if highlight_mode else [None]

            for highlight_index in highlight_indices:
                try:
                    img = _render_cue_image(text, ccfg, font, max_width_px, highlight_index=highlight_index)
                except Exception as exc:
                    raise CaptionGenerationError(f"Failed to render caption cue {cue_counter} ('{text}'): {exc}") from exc

                image_path = caption_dir / f"cue_{cue_counter:03d}.png"
                img.save(image_path)
                x, y = _compute_anchor(config, img.width, img.height)

                if highlight_index is None:
                    cue_src_start = chunk_words[0].start
                    cue_src_end = chunk_words[-1].end
                else:
                    cue_src_start = chunk_words[highlight_index].start
                    cue_src_end = chunk_words[highlight_index].end

                start = output_offset + max(0.0, cue_src_start - seg.start_time)
                end = output_offset + max(0.0, min(cue_src_end - seg.start_time, seg.duration))
                end = max(end, start + 0.05)
                cues.append(CaptionCue(start=start, end=end, image_path=str(image_path), x=x, y=y))
                cue_counter += 1

        output_offset += seg.duration

    logger.info("Generated %d caption cue(s) for clip %d across %d segment(s)", len(cues), clip_index, len(clip.segments))
    return cues
