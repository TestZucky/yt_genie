# YouTube Shorts Generator

A local pipeline that turns your OBS recordings (`screen.mp4` + `camera.mp4` + `audio.wav`) into
3 ready-to-upload YouTube Shorts: transcribe locally, ask an LLM which moments are worth
clipping, then composite + caption + render with ffmpeg. No AI face detection, no auto-reframing —
your webcam is placed in a fixed, configurable position and never cropped or stretched.

```
OBS recordings → local transcription → LLM picks clips → ffmpeg renders 9:16 Shorts
```

Clip selection defaults to the **OpenAI API** (`llm.provider: "openai"` in
`config/settings.yaml`, `OPENAI_API_KEY` in `.env`). Anthropic/Claude is also built in — flip
`llm.provider` to `"anthropic"` and set `ANTHROPIC_API_KEY` instead. See
[Swapping components](#swapping-components).

## Architecture

The app follows an MVC-ish split so any stage can be swapped independently:

| Layer | Where | Responsibility |
|---|---|---|
| **Model** | `src/transcription.py`, `src/clip_selection.py`, `src/captions.py`, `src/video_renderer.py`, `src/synchronization.py`, `src/models.py` | The actual pipeline logic. Each module is provider-agnostic behind a small interface. |
| **Controller** | `src/controller.py` | Orchestrates the stages in order, validates state between them, handles partial failures. Used identically by the CLI and the web UI. |
| **View** | `src/main.py` (CLI, via `rich`) and `src/webui/` (FastAPI + HTML/CSS/JS) | Thin front ends — neither contains pipeline logic. |

**Transcription** uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) running fully
local/offline (no API key, no audio ever leaves your machine), with word-level timestamps and a
technical-vocabulary hint + post-correction pass so `Kafka`, `PostgreSQL`, `FastAPI` etc. come out
right.

**Captions** are rendered as transparent PNGs with Pillow and composited via ffmpeg's `overlay`
filter — not `drawtext`/`subtitles`. Plain Homebrew `ffmpeg` (what `brew install ffmpeg` gives you)
has no `libass`/`freetype` support, so this project deliberately avoids depending on it. This also
gives full styling control (font, outline, background box, optional karaoke-style highlighting)
without touching ASS subtitle files.

**Clip selection** calls an LLM (OpenAI by default, Anthropic optional) with the transcript
only — it never sees or processes video, it returns structured JSON (timestamps + title + hook +
reason + caption) via a tool/function-forced call, which is then independently validated against
the real video duration.

**Rendering** is a single `ffmpeg` invocation per Short: trims each source to the clip window
(applying your configured sync offsets), scales/pads screen and camera into their boxes, overlays
caption PNGs with per-cue timing, and muxes audio — all in one filter graph.

## Installation

```bash
cd youtube-shorts-generator   # or wherever you cloned this
brew install ffmpeg           # if you don't have it already

python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.11–3.14 and ffmpeg 8.x on macOS (Apple Silicon).

### Or just use `make` (recommended)

`make dev` is the standard way to run this project — it creates the venv, installs/updates
dependencies, and launches the web UI, all in one command. Run `make help` to see everything:

```bash
make dev                                      # <- standard entry point: install + launch web UI
make dev PORT=9000                            # use a different port

make run                                      # CLI instead of the UI, uses input/screen.mp4 etc.
make run SCREEN=input/foo.mp4 CAMERA=input/bar.mp4 AUDIO= NUM_SHORTS=5   # override anything

make clean                                    # wipe temp/ and generated output/, keep venv
make distclean                                # clean + remove the venv entirely
```

## `.env` configuration

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=sk-...
```

Get a key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys). Nothing else
in `.env` is required — everything else lives in `config/settings.yaml`.

Prefer Claude instead? Set `llm.provider: "anthropic"` in `config/settings.yaml` and put
`ANTHROPIC_API_KEY=sk-ant-...` in `.env` instead (get a key at
[console.anthropic.com](https://console.anthropic.com/)).

## Running it

### Web UI (`make dev`)

```bash
make dev
```

Opens a local dashboard at `http://127.0.0.1:8420` with three upload slots — click or drag a file
into each:

| Slot | What goes here |
|---|---|
| **Full recording** *(optional)* | A single combined video (screen + webcam + audio baked together), or just a standalone mic recording. Only its **audio track** is used — video content is ignored, so you can safely drop your old-style single-recording setup here. |
| **Screen capture** *(required)* | The clean screen-only recording. |
| **Webcam** *(required)* | The clean webcam-only recording. |

Click **Generate Shorts**, watch the live progress bar move through each pipeline stage, then
preview/download each Short with its title, hook, and caption text shown alongside the video.
Uploaded files are saved into `input/` (so you can also re-run them from the CLI later), and
generated output lands in `output/` as usual.

### CLI (`make run`, or `python -m src.main`)

If you'd rather point at files already on disk without going through the browser:

```bash
python -m src.main \
  --screen input/screen.mp4 \
  --camera input/camera.mp4 \
  --audio input/audio.wav
```

Output:

```
output/
    short_01.mp4
    short_02.mp4
    short_03.mp4
    clips.json      # timestamps, titles, hooks, reasoning for every clip generated
```

`--audio` is optional — if omitted (or the file is missing), the pipeline falls back to the
camera's or screen's embedded audio track and logs a warning. It also doesn't need to be an
audio-only file — point it at a combined screen+webcam+audio recording and only the audio track
gets used, same as the "Full recording" upload slot in the web UI.

Other flags: `--config <path>` (default `config/settings.yaml`), `--output-dir <path>`,
`--num-shorts <N>` (one-off override).

## Configuring the video layout

Everything in `config/settings.yaml` → `layout:` is editable without touching code. Defaults:
1080×1920 canvas, screen letterboxed at the top (captions sit in its black letterbox area),
a bordered webcam "card" lower down filled edge-to-edge, and a "Like & Subscribe" CTA that
fades in for the last few seconds.

```yaml
layout:
  output_width: 1080
  output_height: 1920
  background_color: "#0B0B0F"

  screen:
    fit_mode: "contain"     # contain (never crops) | cover (crops to fill) | crop (manual rect)
    box_x: 0
    box_y: 40
    box_width: 1080
    box_height: 1120

  camera:
    box_x: 90
    box_y: 1190
    box_width: 900
    box_height: 560
    fit_mode: "cover"        # cover (fills the box edge-to-edge, small center-crop, no gaps) |
                              # contain (never crops, may show black bars if aspect doesn't match)
    border_width: 5          # 0 disables the frame around the webcam
    border_color: "#FFFFFF"
    border_radius: 22

  captions:
    position: "top"          # top | below_camera | overlay_camera_bottom | bottom
    font_size: 54
    max_chars_per_line: 26

  outro:
    enabled: true
    duration_seconds: 5.0    # "Like & Subscribe" shows for the final N seconds
    sound_enabled: true       # plays a short synthesized chime (no external asset needed)
```

To zoom into a specific part of your screen recording (e.g. just the editor pane), set
`screen.fit_mode: "crop"` and fill in `crop_x` / `crop_y` / `crop_width` / `crop_height`
(in source-video pixel coordinates).

**On cropping the webcam:** `camera.fit_mode: "cover"` is a fixed, static center-crop applied
identically to every frame — not AI face detection or dynamic reframing, and there's no tracking
or repositioning involved. If you'd rather never crop the webcam even if that leaves a small
letterboxed gap on a mismatched aspect ratio, set it back to `"contain"`.

## Changing the number of Shorts

```yaml
pipeline:
  num_shorts: 3
```

or per-run: `python -m src.main --screen ... --camera ... --num-shorts 5`

## Changing caption styling

All under `layout.captions` in `config/settings.yaml`:

| Key | What it does |
|---|---|
| `font_path` | Path to a `.ttf`/`.ttc`. Leave `null` to auto-detect a bold system font (or drop a font into `assets/fonts/`). |
| `font_size`, `font_color`, `outline_color`, `outline_width` | Basic text styling. |
| `background_box`, `background_color`, `background_opacity` | The rounded box behind the caption text. |
| `max_chars_per_line`, `max_width_px` | Wrapping behavior. |
| `highlight_current_word`, `highlight_color` | Off by default (per the "no flashy animations unless disableable" requirement) — set to `true` for karaoke-style per-word highlighting. |

## The "Like & Subscribe" outro

All under `layout.outro` in `config/settings.yaml`. A rounded CTA banner fades in below the
webcam for the final `duration_seconds` of every Short (skipped entirely on clips shorter than
`min_clip_seconds`, so it never dominates a short clip), with a short two-tone chime synthesized
locally via ffmpeg the first time it's needed (cached at `assets/sounds/chime.wav`, no external
audio file required). Set `enabled: false` to turn the whole thing off, or `sound_enabled: false`
to keep the visual but drop the chime.

## Synchronization

OBS records `screen.mp4`, `camera.mp4`, and `audio.wav` as separate files that may not start at
the exact same instant. Configure the offsets once you've measured the drift (e.g. by clapping on
camera and lining it up in an editor):

```yaml
sync:
  camera_offset_seconds: 0.0   # positive = camera started later than screen
  audio_offset_seconds: 0.0    # positive = audio started later than screen
```

Negative values are supported (that source started earlier).

## Swapping components

Each stage is behind a small interface so you can replace it without touching the rest of the app:

- **Transcription**: implement `TranscriptionProvider` in `src/transcription.py` (e.g. an OpenAI
  Whisper API provider) and register it in `get_provider()`.
- **LLM**: `src/clip_selection.py` already ships two providers (`openai`, `anthropic`) selected via
  `llm.provider` in `config/settings.yaml` — no code changes needed to switch. To add a third
  provider, write a `_request_clips_<name>(config, prompt) -> list[dict]` function and register it
  in `_PROVIDERS`.
- **Captions**: `src/captions.py` returns a list of `CaptionCue` (timing + PNG path); replace the
  renderer internals freely as long as that shape holds.
- **Renderer**: `src/video_renderer.py` is the only module that shells out to ffmpeg.

## Quality / robustness notes

- Missing/empty input files, invalid timestamps, out-of-range clips, and clips longer than the
  source are all caught and either rejected (with a clear error) or skipped with a logged warning.
- LLM API calls retry with exponential backoff on rate limits, connection errors, and 5xx
  responses; malformed JSON responses trigger a regenerate-and-retry. Missing packages (e.g.
  `openai` not installed while `anthropic` is) fail fast with a clear install hint.
- If one clip fails to render, the pipeline continues with the rest and reports the failure in
  `clips.json` and the CLI/UI summary — it doesn't abort the whole batch.
- Different resolutions/frame rates between screen and camera are normalized (scaled into their
  boxes, final output forced to a single fps) rather than assumed to match.
- Temp files (per-clip caption PNGs) are cleaned up automatically after a fully successful run;
  left in place if anything failed, so you can inspect them.

## Troubleshooting

**"Required binaries not found on PATH: ffmpeg, ffprobe"**
Install ffmpeg: `brew install ffmpeg` (macOS), or your distro's package manager on Linux.

**Captions look blocky / use a tiny font**
Your system has no bold TrueType font at the paths this project checks. Set
`layout.captions.font_path` in `config/settings.yaml` to a `.ttf` you have, or drop one into
`assets/fonts/CustomBold.ttf`.

**Emoji show up as a broken box (□) in captions, branding, or the outro CTA**
Text rendering (captions.py) uses a plain bold system font, which has no color-emoji glyphs —
this is why `layout.outro.icon` defaults to empty. Stick to plain text/symbols in any text field
you configure (or Claude/OpenAI's `caption_text`); avoid emoji.

**"OPENAI_API_KEY is not set" (or "ANTHROPIC_API_KEY is not set")**
Copy `.env.example` to `.env` and fill in the key matching `llm.provider` in
`config/settings.yaml` (`openai` → `OPENAI_API_KEY`, `anthropic` → `ANTHROPIC_API_KEY`), or
`export` it in your shell.

**Transcription is slow**
`transcription.model_size` defaults to `small.en` for a reasonable local speed/accuracy trade-off
on CPU. Drop to `base.en`/`tiny.en` for speed, or go up to `medium.en`/`large-v3` for accuracy if
you have the CPU time (or a CUDA GPU — `transcription.device: cuda`).

**Captions or clips out of sync with the video**
Almost always a `sync.camera_offset_seconds` / `sync.audio_offset_seconds` calibration issue —
see the Synchronization section above.

**"No clip candidates survived validation"**
The LLM's suggested timestamps didn't line up with the actual video duration — this usually means
the transcript it was given was much shorter/longer than expected. Check that transcription
actually produced segments (not just silence) for the full video.

**A specific Short failed but others rendered fine**
Check the per-clip error in `output/clips.json` under `failed_clips`, or the CLI's failure summary
— the pipeline intentionally keeps going rather than aborting the whole batch.
