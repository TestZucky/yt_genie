"""Rendering stage: trims each source to the clip's segment(s), composites
screen + camera + captions + outro CTA into a 1080x1920 canvas, and muxes the
correctly synchronized audio track — all via a single ffmpeg invocation per
Short. A clip with more than one segment (non-contiguous source ranges
stitched together — see ClipCandidate) has each segment independently
trimmed/composited, then concatenated into one continuous output with a hard
cut and a quick audio fade at each seam.

Layout (see config/settings.yaml `layout`):

    +--------------------------+
    |        [captions]        |   <- sits in the screen recording's own
    |          SCREEN          |      letterboxed black area by default
    |                          |
    +===========================+  <- border (top edge only reads as a divider;
    |                           |     left/right/bottom are flush with the canvas)
    |          WEBCAM          |   <- fixed position/size, fit_mode "cover" fills
    |                           |      the box edge-to-edge, no gaps on any side
    |     [like & subscribe]    |   <- overlaid near the bottom, last few seconds only
    +---------------------------+

Screen honors `layout.screen.fit_mode` (contain/cover/crop). The webcam honors
`layout.camera.fit_mode` (default "cover" — fills the box completely with a
small center-crop, no letterboxed gap on any side). Either way this is a
fixed-position, fixed-crop composite — never AI face detection or dynamic
reframing.
"""

from __future__ import annotations

from pathlib import Path

from src.captions import CaptionCue, hex_to_rgba  # noqa: PLC0414 - reuse color helper
from src.config import Config
from src.exceptions import RenderError
from src.logging_setup import get_logger
from src.models import ClipCandidate
from src.utils.ffmpeg_utils import run_ffmpeg

logger = get_logger("video_renderer")

_CHIME_ASSET_PATH = Path("assets/sounds/chime.wav")


def _to_ffmpeg_color(hex_color: str) -> str:
    return "0x" + hex_color.lstrip("#")


def _fit_filter(box_w: int, box_h: int, bg_color: str, mode: str, crop: tuple[int, int, int, int] | None) -> str:
    bg = _to_ffmpeg_color(bg_color)
    if mode == "cover":
        return f"scale={box_w}:{box_h}:force_original_aspect_ratio=increase,crop={box_w}:{box_h}"
    if mode == "crop" and crop:
        cx, cy, cw, ch = crop
        return (
            f"crop={cw}:{ch}:{cx}:{cy},"
            f"scale={box_w}:{box_h}:force_original_aspect_ratio=decrease,"
            f"pad={box_w}:{box_h}:(ow-iw)/2:(oh-ih)/2:color={bg}"
        )
    # "contain" (default for screen; camera opts into it via layout.camera.fit_mode)
    return (
        f"scale={box_w}:{box_h}:force_original_aspect_ratio=decrease,"
        f"pad={box_w}:{box_h}:(ow-iw)/2:(oh-ih)/2:color={bg}"
    )


def _render_branding_image(config: Config, temp_dir: Path) -> str | None:
    branding = config.layout.branding
    if not branding.get("enabled", False):
        return None

    from PIL import Image, ImageDraw  # noqa: PLC0415
    from src.captions import resolve_font  # noqa: PLC0415

    text = str(branding.get("text", "")).strip()
    if not text:
        return None

    font_size = int(branding.get("font_size", 32))
    font = resolve_font(None, font_size)
    opacity = float(branding.get("opacity", 0.85))

    dummy = Image.new("RGBA", (10, 10))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=3)
    w, h = bbox[2] - bbox[0] + 24, bbox[3] - bbox[1] + 20

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((12, 8), text, font=font, fill=hex_to_rgba("#FFFFFF", opacity), stroke_width=3, stroke_fill=hex_to_rgba("#000000", opacity))

    path = temp_dir / "branding.png"
    img.save(path)
    return str(path)


def _branding_position(config: Config, image_w: int, image_h: int) -> tuple[int, int]:
    layout = config.layout
    canvas_w, canvas_h = int(layout.output_width), int(layout.output_height)
    margin = 32
    position = layout.branding.get("position", "top_right")
    if position == "top_left":
        return margin, margin
    if position == "bottom_left":
        return margin, canvas_h - image_h - margin
    if position == "bottom_right":
        return canvas_w - image_w - margin, canvas_h - image_h - margin
    return canvas_w - image_w - margin, margin  # top_right default


def _render_camera_frame(config: Config, temp_dir: Path) -> str | None:
    """A rounded-rect stroke, transparent center, sized exactly to the camera
    box — drawn as its own overlay so it works regardless of fit_mode.
    """
    cam = config.layout.camera
    border_width = int(cam.get("border_width", 0))
    if border_width <= 0:
        return None

    from PIL import Image, ImageDraw  # noqa: PLC0415

    w, h = int(cam.box_width), int(cam.box_height)
    radius = int(cam.get("border_radius", 0))
    color = hex_to_rgba(cam.get("border_color", "#FFFFFF"), 1.0)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    inset = border_width / 2
    draw.rounded_rectangle(
        [inset, inset, w - 1 - inset, h - 1 - inset],
        radius=max(0, radius - inset),
        outline=color,
        width=border_width,
    )

    path = temp_dir / "camera_frame.png"
    img.save(path)
    return str(path)


def _render_outro_image(config: Config, temp_dir: Path) -> tuple[str, int, int] | None:
    """The 'Like, Share & Subscribe' CTA text, tightly cropped to its own
    bounding box (no panel/background) — a stroked outline keeps it legible
    over arbitrary video content since there's no solid color behind it.
    """
    outro = config.layout.outro
    text = str(outro.get("text", "")).strip()
    if not text:
        return None

    from PIL import Image, ImageDraw  # noqa: PLC0415
    from src.captions import resolve_font  # noqa: PLC0415

    canvas_w = int(config.layout.output_width)
    icon = str(outro.get("icon", "")).strip()
    label = f"{icon}  {text}" if icon else text
    stroke_width = int(outro.get("outline_width", 6))

    # Shrink the font until the label fits within the canvas width, so custom/
    # longer text (a different `text` config value) doesn't overflow.
    font_size = int(outro.get("font_size", 64))
    max_text_w = canvas_w - 120
    dummy = Image.new("RGBA", (10, 10))
    draw = ImageDraw.Draw(dummy)
    while font_size > 20:
        font = resolve_font(None, font_size)
        bbox = draw.textbbox((0, 0), label, font=font, stroke_width=stroke_width)
        if bbox[2] - bbox[0] <= max_text_w:
            break
        font_size -= 4
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad = 20
    w, h = text_w + pad * 2, text_h + pad * 2
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text(
        (pad - bbox[0], pad - bbox[1]),
        label,
        font=font,
        fill=hex_to_rgba(outro.get("text_color", "#FFFFFF")),
        stroke_width=stroke_width,
        stroke_fill=hex_to_rgba(outro.get("outline_color", "#000000")),
    )

    path = temp_dir / "outro.png"
    img.save(path)
    return str(path), w, h


def _ensure_chime_asset() -> str:
    """Synthesizes a short two-tone chime the first time it's needed, then
    reuses the cached file — no external audio asset required.
    """
    if _CHIME_ASSET_PATH.exists():
        return str(_CHIME_ASSET_PATH)

    _CHIME_ASSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-f", "lavfi", "-i", "sine=frequency=784:duration=0.12",
        "-f", "lavfi", "-i", "sine=frequency=1046:duration=0.16",
        "-filter_complex",
        "[0]afade=t=out:st=0.07:d=0.05[a0];"
        "[1]afade=t=in:st=0:d=0.02,afade=t=out:st=0.11:d=0.05[a1];"
        "[a0][a1]concat=n=2:v=0:a=1,volume=0.7[out]",
        "-map", "[out]",
        str(_CHIME_ASSET_PATH),
    ]
    run_ffmpeg(args, description="synthesize outro chime")
    logger.info("Generated outro chime asset at %s", _CHIME_ASSET_PATH)
    return str(_CHIME_ASSET_PATH)


_SEGMENT_AUDIO_FADE_SECONDS = 0.06  # quick fade in/out per segment so hard cuts don't pop


def render_clip(
    config: Config,
    clip_index: int,
    clip: ClipCandidate,
    screen_path: str,
    camera_path: str,
    audio_path: str | None,
    camera_offset_seconds: float,
    audio_offset_seconds: float,
    cues: list[CaptionCue],
    output_path: str,
    temp_dir: Path,
) -> str:
    layout = config.layout
    encoding = config.encoding

    duration = clip.duration
    if duration <= 0:
        raise RenderError(f"Clip {clip_index} has non-positive duration ({duration:.2f}s)")

    segments = clip.segments
    n_segments = len(segments)

    args: list[str] = []
    next_input = 0

    def add_input(*input_args: str) -> int:
        nonlocal next_input
        args.extend(input_args)
        idx = next_input
        next_input += 1
        return idx

    bg = _to_ffmpeg_color(layout.background_color)
    screen_cfg = layout.screen
    camera_cfg = layout.camera

    crop = None
    if screen_cfg.get("fit_mode") == "crop" and screen_cfg.get("crop_width"):
        crop = (
            int(screen_cfg.crop_x or 0),
            int(screen_cfg.crop_y or 0),
            int(screen_cfg.crop_width),
            int(screen_cfg.crop_height),
        )
    screen_filter = _fit_filter(
        int(screen_cfg.box_width), int(screen_cfg.box_height),
        layout.background_color, screen_cfg.get("fit_mode", "contain"), crop,
    )
    camera_filter = _fit_filter(
        int(camera_cfg.box_width), int(camera_cfg.box_height),
        layout.background_color, camera_cfg.get("fit_mode", "cover"), None,
    )

    # --- per-segment trim + composite: each segment becomes one fixed-length
    # video stream (canvas + screen + camera overlaid), later concatenated
    # into a single continuous output. Audio is trimmed/faded per segment the
    # same way, then concatenated separately. A single-segment clip (the
    # common case) just skips the concat step.
    filters: list[str] = []
    seg_video_labels: list[str] = []
    seg_audio_labels: list[str] = []

    for si, seg in enumerate(segments):
        seg_dur = seg.duration
        screen_seek = max(0.0, seg.start_time)
        camera_seek = max(0.0, seg.start_time - camera_offset_seconds)
        if camera_seek < 0:
            logger.warning("Clip %d segment %d: camera seek clamped to 0 (offset overshoots segment start)", clip_index, si)

        canvas_idx = add_input(
            "-f", "lavfi", "-i", f"color=c={bg}:s={layout.output_width}x{layout.output_height}:d={seg_dur:.3f}"
        )
        # -thread_queue_size: with this many simultaneous demuxed/decoded inputs
        # feeding one complex filter graph, ffmpeg's default packet queue can
        # fill and deadlock the whole graph rather than just backpressure one
        # stream — bumping it is the standard fix for exactly that hang.
        screen_idx = add_input("-thread_queue_size", "1024", "-ss", f"{screen_seek:.3f}", "-t", f"{seg_dur:.3f}", "-i", screen_path)
        camera_idx = add_input("-thread_queue_size", "1024", "-ss", f"{camera_seek:.3f}", "-t", f"{seg_dur:.3f}", "-i", camera_path)

        filters.append(f"[{screen_idx}:v]{screen_filter}[sf{si}]")
        filters.append(f"[{camera_idx}:v]{camera_filter}[cf{si}]")
        filters.append(f"[{canvas_idx}:v][sf{si}]overlay={int(screen_cfg.box_x)}:{int(screen_cfg.box_y)}[cv{si}]")
        filters.append(f"[cv{si}][cf{si}]overlay={int(camera_cfg.box_x)}:{int(camera_cfg.box_y)}[vseg{si}]")
        seg_video_labels.append(f"vseg{si}")

        if audio_path:
            audio_seek = max(0.0, seg.start_time - audio_offset_seconds)
            audio_idx = add_input("-thread_queue_size", "1024", "-ss", f"{audio_seek:.3f}", "-t", f"{seg_dur:.3f}", "-i", audio_path)
            fade_d = min(_SEGMENT_AUDIO_FADE_SECONDS, seg_dur / 4)
            filters.append(
                f"[{audio_idx}:a]afade=t=in:st=0:d={fade_d:.3f},"
                f"afade=t=out:st={max(0.0, seg_dur - fade_d):.3f}:d={fade_d:.3f}[aseg{si}]"
            )
            seg_audio_labels.append(f"aseg{si}")

    if n_segments > 1:
        concat_v_in = "".join(f"[{lbl}]" for lbl in seg_video_labels)
        filters.append(f"{concat_v_in}concat=n={n_segments}:v=1:a=0[vconcat]")
        current_label = "vconcat"
    else:
        current_label = seg_video_labels[0]

    if audio_path:
        if n_segments > 1:
            concat_a_in = "".join(f"[{lbl}]" for lbl in seg_audio_labels)
            filters.append(f"{concat_a_in}concat=n={n_segments}:v=0:a=1[abase]")
        else:
            filters.append(f"[{seg_audio_labels[0]}]anull[abase]")
    else:
        logger.warning("Clip %d: no audio source available — rendering with silence", clip_index)
        silence_idx = add_input("-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000")
        filters.append(f"[{silence_idx}:a]anull[abase]")

    # Caption cue PNGs, looped as static images — timed on the stitched
    # output timeline, so they land correctly regardless of segment count.
    cue_indices = [add_input("-thread_queue_size", "1024", "-loop", "1", "-i", cue.image_path) for cue in cues]

    branding_path = _render_branding_image(config, temp_dir)
    branding_idx = add_input("-thread_queue_size", "1024", "-loop", "1", "-i", branding_path) if branding_path else None

    camera_frame_path = _render_camera_frame(config, temp_dir)
    camera_frame_idx = add_input("-thread_queue_size", "1024", "-loop", "1", "-i", camera_frame_path) if camera_frame_path else None

    # Outro "Like & Subscribe" CTA — only if the clip is long enough that it
    # doesn't dominate the whole thing.
    outro_cfg = layout.outro
    outro_start = None
    outro_idx = None
    if outro_cfg.get("enabled", True) and duration >= float(outro_cfg.get("min_clip_seconds", 12)):
        outro_asset = _render_outro_image(config, temp_dir)
        if outro_asset:
            outro_path, _outro_w, _outro_h = outro_asset
            outro_duration = float(outro_cfg.get("duration_seconds", 5.0))
            outro_start = max(0.0, duration - outro_duration)
            outro_idx = add_input("-thread_queue_size", "1024", "-loop", "1", "-i", outro_path)

    chime_idx = None
    if outro_start is not None and outro_cfg.get("sound_enabled", True):
        chime_idx = add_input("-thread_queue_size", "1024", "-i", _ensure_chime_asset())

    if camera_frame_idx is not None:
        filters.append(
            f"[{current_label}][{camera_frame_idx}:v]overlay={int(camera_cfg.box_x)}:{int(camera_cfg.box_y)}[v2f]"
        )
        current_label = "v2f"

    for i, (cue, input_idx) in enumerate(zip(cues, cue_indices)):
        next_label = f"vc{i}"
        filters.append(
            f"[{current_label}][{input_idx}:v]overlay={cue.x}:{cue.y}:"
            f"enable='between(t,{cue.start:.3f},{cue.end:.3f})'[{next_label}]"
        )
        current_label = next_label

    if branding_idx is not None:
        from PIL import Image  # noqa: PLC0415

        with Image.open(branding_path) as bimg:
            bx, by = _branding_position(config, bimg.width, bimg.height)
        filters.append(f"[{current_label}][{branding_idx}:v]overlay={bx}:{by}[vb]")
        current_label = "vb"

    if outro_idx is not None:
        # No background panel — the text itself pulses (scale) and floats
        # (bobs vertically) while fading in/out, centered within the bottom
        # `height_ratio` portion of the canvas.
        fade_s = float(outro_cfg.get("fade_seconds", 0.4))
        fade_out_start = max(outro_start, duration - fade_s)
        zone_h = int(layout.output_height) * float(outro_cfg.get("height_ratio", 0.667))
        center_y = int(layout.output_height) - zone_h / 2
        pulse_amount, pulse_hz = 0.08, 1.2
        bob_px, bob_hz = 14, 1.5
        filters.append(
            f"[{outro_idx}:v]"
            f"scale=w='iw*(1+{pulse_amount}*sin(2*PI*(t-{outro_start:.3f})*{pulse_hz}))':"
            f"h='ih*(1+{pulse_amount}*sin(2*PI*(t-{outro_start:.3f})*{pulse_hz}))':eval=frame,"
            f"fade=t=in:st={outro_start:.3f}:d={fade_s:.2f}:alpha=1,"
            f"fade=t=out:st={fade_out_start:.3f}:d={fade_s:.2f}:alpha=1"
            f"[outro_anim]"
        )
        filters.append(
            f"[{current_label}][outro_anim]overlay="
            f"x='(main_w-overlay_w)/2':"
            f"y='{center_y:.1f}-overlay_h/2+{bob_px}*sin(2*PI*(t-{outro_start:.3f})*{bob_hz})':"
            f"enable='between(t,{outro_start:.3f},{duration:.3f})'[vo]"
        )
        current_label = "vo"

    fps = int(encoding.get("fps", 30))
    pixfmt = encoding.get("pixel_format", "yuv420p")
    filters.append(f"[{current_label}]fps={fps},format={pixfmt}[vout]")

    # --- audio filter graph ---
    # "abase" is the already-trimmed/faded/concatenated per-segment audio (or
    # silence) built earlier, before the caption/branding/outro video overlays.
    audio_cfg = config.audio_processing
    audio_chain = []
    if audio_cfg.get("denoise_enabled", True):
        audio_chain.append("afftdn")
    gain_db = float(audio_cfg.get("volume_gain_db", 0))
    if gain_db:
        audio_chain.append(f"volume={gain_db}dB")
    if audio_cfg.get("limiter_enabled", True):
        audio_chain.append("alimiter=limit=0.97")

    if audio_chain:
        filters.append(f"[abase]{','.join(audio_chain)}[aproc]")
        audio_map_arg = "[aproc]"
    else:
        audio_map_arg = "[abase]"

    if chime_idx is not None:
        delay_ms = int(outro_start * 1000)
        volume = float(outro_cfg.get("sound_volume", 0.55))
        filters.append(f"[{chime_idx}:a]adelay={delay_ms}|{delay_ms},volume={volume}[chime_a]")
        filters.append(f"{audio_map_arg}[chime_a]amix=inputs=2:duration=first:dropout_transition=0[aout]")
        audio_map_arg = "[aout]"

    filter_complex = ";".join(filters)

    args += [
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", audio_map_arg,
        "-c:v", encoding.get("video_codec", "libx264"),
        "-preset", encoding.get("preset", "medium"),
        "-crf", str(encoding.get("crf", 18)),
        "-c:a", encoding.get("audio_codec", "aac"),
        "-b:a", encoding.get("audio_bitrate", "192k"),
        "-r", str(fps),
        "-pix_fmt", pixfmt,
        "-movflags", "+faststart",
        "-shortest",
        "-t", f"{duration:.3f}",
        output_path,
    ]

    logger.info("Rendering clip %d -> %s (%.1fs)", clip_index, output_path, duration)
    run_ffmpeg(args, description=f"render clip {clip_index}", timeout=1200)
    logger.info("Rendered clip %d successfully", clip_index)
    return output_path
