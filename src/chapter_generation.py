"""Chapter generation stage: transcript -> YouTube chapter markers, via an LLM.

Structurally parallel to src/clip_selection.py (same forced tool-call +
retry-with-backoff + post-hoc validation shape) but produces YouTube chapter
markers instead of Shorts clip candidates. Reuses config.llm for
provider/model/retries — chapter-specific rules (count, spacing) live in
config.chapters.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.config import Config, get_api_key
from src.exceptions import ChapterGenerationError, ChapterValidationError, MalformedChapterResponseError
from src.logging_setup import get_logger
from src.models import ChapterCandidate, Transcript

logger = get_logger("chapter_generation")

_TOOL_DESCRIPTION = "Return the generated YouTube chapter markers for the video."

_FIRST_CHAPTER_SNAP_SECONDS = 2.0


def _chapters_array_schema(min_chapters: int) -> dict:
    return {
        "type": "array",
        "minItems": min_chapters,
        "items": {
            "type": "object",
            "properties": {
                "start_time": {"type": "number", "description": "Chapter start, in seconds from video start."},
                "title": {"type": "string", "description": "Short, concise chapter title (no timestamp in the text)."},
            },
            "required": ["start_time", "title"],
            "additionalProperties": False,
        },
    }


def _load_prompt_template(prompt_path: str) -> str:
    path = Path(prompt_path)
    if not path.exists():
        raise ChapterGenerationError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def _render_prompt(
    template: str, transcript: Transcript, min_chapters: int, max_chapters: int, min_chapter_seconds: int
) -> str:
    return template.format(
        min_chapters=min_chapters,
        max_chapters=max_chapters,
        min_chapter_seconds=min_chapter_seconds,
        duration_seconds=transcript.duration,
        duration_minutes=transcript.duration / 60.0,
        transcript=transcript.as_timestamped_text(),
    )


# --------------------------------------------------------------------------
# Provider: OpenAI (default)
# --------------------------------------------------------------------------

def _request_chapters_openai(config: Config, prompt: str, min_chapters: int) -> list[dict]:
    import openai  # noqa: PLC0415 - only required if this provider is selected

    llmcfg = config.llm
    client = openai.OpenAI(api_key=get_api_key("openai"))

    tool = {
        "type": "function",
        "function": {
            "name": "generate_chapters",
            "description": _TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {"chapters": _chapters_array_schema(min_chapters)},
                "required": ["chapters"],
                "additionalProperties": False,
            },
        },
    }

    response = client.chat.completions.create(
        model=llmcfg.model,
        max_tokens=int(llmcfg.get("max_tokens", 8000)),
        messages=[{"role": "user", "content": prompt}],
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "generate_chapters"}},
    )

    message = response.choices[0].message
    tool_calls = message.tool_calls or []
    for call in tool_calls:
        if call.function.name != "generate_chapters":
            continue
        try:
            args = json.loads(call.function.arguments)
        except json.JSONDecodeError as exc:
            raise MalformedChapterResponseError(f"OpenAI returned invalid JSON for generate_chapters: {exc}") from exc
        chapters = args.get("chapters")
        if not isinstance(chapters, list) or not chapters:
            raise MalformedChapterResponseError("OpenAI returned an empty or malformed 'chapters' array.")
        return chapters

    raise MalformedChapterResponseError("OpenAI response did not include a generate_chapters tool call.")


# --------------------------------------------------------------------------
# Provider: Anthropic (Claude)
# --------------------------------------------------------------------------

def _request_chapters_anthropic(config: Config, prompt: str, min_chapters: int) -> list[dict]:
    import anthropic  # noqa: PLC0415 - only required if this provider is selected

    llmcfg = config.llm
    client = anthropic.Anthropic(api_key=get_api_key("anthropic"))

    tool_schema = {
        "name": "generate_chapters",
        "description": _TOOL_DESCRIPTION,
        "input_schema": {
            "type": "object",
            "properties": {"chapters": _chapters_array_schema(min_chapters)},
            "required": ["chapters"],
            "additionalProperties": False,
        },
    }

    message = client.messages.create(
        model=llmcfg.model,
        max_tokens=int(llmcfg.get("max_tokens", 8000)),
        tools=[tool_schema],
        tool_choice={"type": "tool", "name": "generate_chapters"},
        messages=[{"role": "user", "content": prompt}],
    )

    for block in message.content:
        if block.type == "tool_use" and block.name == "generate_chapters":
            chapters = block.input.get("chapters")
            if not isinstance(chapters, list) or not chapters:
                raise MalformedChapterResponseError("Claude returned an empty or malformed 'chapters' array.")
            return chapters
    raise MalformedChapterResponseError("Claude response did not include a generate_chapters tool call.")


_PROVIDERS = {
    "openai": _request_chapters_openai,
    "anthropic": _request_chapters_anthropic,
}


def _is_retryable(exc: Exception) -> bool:
    type_name = type(exc).__name__
    if type_name in ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"):
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and status_code >= 500


def validate_and_build_chapters(
    raw_chapters: list[dict],
    source_duration: float,
    min_chapters: int,
    max_chapters: int,
    min_chapter_seconds: float,
) -> list[ChapterCandidate]:
    candidates: list[ChapterCandidate] = []
    for i, raw in enumerate(raw_chapters):
        try:
            start = float(raw["start_time"])
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Skipping chapter %d: invalid start_time (%s)", i, exc)
            continue

        title = str(raw.get("title", "")).strip()
        if not title:
            logger.warning("Skipping chapter %d: empty title", i)
            continue

        if start < 0 or start > source_duration:
            logger.warning("Skipping chapter %d: start_time %.1f outside source duration (%.1fs)", i, start, source_duration)
            continue

        candidates.append(ChapterCandidate(start_time=round(start, 2), title=title[:100]))

    if not candidates:
        raise ChapterValidationError("No chapter candidates survived validation.")

    candidates.sort(key=lambda c: c.start_time)

    # YouTube hard-requires the first chapter to start at 0:00 — snap a
    # near-zero first chapter rather than failing on an off-by-a-second start.
    if candidates[0].start_time > _FIRST_CHAPTER_SNAP_SECONDS:
        raise ChapterValidationError(
            f"First chapter starts at {candidates[0].start_time:.1f}s, not 0:00 "
            "(YouTube requires the first chapter to start at the very beginning)."
        )
    candidates[0] = ChapterCandidate(start_time=0.0, title=candidates[0].title)

    deduped: list[ChapterCandidate] = [candidates[0]]
    for c in candidates[1:]:
        if c.start_time - deduped[-1].start_time < min_chapter_seconds:
            logger.warning("Dropping chapter '%s' — too close to the previous chapter", c.title)
            continue
        deduped.append(c)

    deduped = deduped[:max_chapters]

    if len(deduped) < min_chapters:
        raise ChapterValidationError(
            f"Only {len(deduped)} chapter(s) survived validation, need at least {min_chapters} "
            "(YouTube won't render chapters below that threshold)."
        )

    return deduped


def format_chapters_youtube(chapters: list[ChapterCandidate]) -> str:
    lines = []
    for c in chapters:
        total_seconds = int(round(c.start_time))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        timestamp = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
        lines.append(f"{timestamp} {c.title}")
    return "\n".join(lines)


def generate_chapters(config: Config, transcript: Transcript, source_duration: float) -> list[ChapterCandidate]:
    llmcfg = config.llm
    ccfg = config.chapters

    provider_name = llmcfg.get("provider", "openai")
    request_fn = _PROVIDERS.get(provider_name)
    if request_fn is None:
        raise ChapterGenerationError(
            f"Unknown llm.provider '{provider_name}' in config/settings.yaml. Supported: {', '.join(_PROVIDERS)}"
        )

    min_chapters = int(ccfg.get("min_chapters", 3))
    max_chapters = int(ccfg.get("max_chapters", 12))
    min_chapter_seconds = float(ccfg.get("min_chapter_seconds", 10))

    template = _load_prompt_template(ccfg.get("prompt_path", "prompts/chapter_generation.txt"))
    prompt = _render_prompt(template, transcript, min_chapters, max_chapters, min_chapter_seconds)

    max_retries = int(llmcfg.get("max_retries", 4))
    base_delay = float(llmcfg.get("retry_base_delay_seconds", 2.0))

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw_chapters = request_fn(config, prompt, min_chapters)
            chapters = validate_and_build_chapters(
                raw_chapters,
                source_duration=source_duration,
                min_chapters=min_chapters,
                max_chapters=max_chapters,
                min_chapter_seconds=min_chapter_seconds,
            )
            logger.info("%s generated %d valid chapter(s) on attempt %d", provider_name, len(chapters), attempt)
            return chapters

        except ImportError as exc:
            pip_name = "openai" if provider_name == "openai" else "anthropic"
            raise ChapterGenerationError(
                f"The '{pip_name}' package is not installed. Run: pip install -r requirements.txt"
            ) from exc
        except (MalformedChapterResponseError, ChapterValidationError) as exc:
            last_error = exc
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning("Invalid chapter response (attempt %d/%d): %s — retrying", attempt, max_retries, exc)
            time.sleep(delay)
        except Exception as exc:
            last_error = exc
            if not _is_retryable(exc):
                raise ChapterGenerationError(f"{provider_name} API rejected the request: {exc}") from exc
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "%s API error (attempt %d/%d): %s — retrying in %.1fs", provider_name, attempt, max_retries, exc, delay
            )
            time.sleep(delay)

    raise ChapterGenerationError(f"Chapter generation failed after {max_retries} attempts. Last error: {last_error}") from last_error
