"""Clip selection stage: transcript -> N candidate Shorts, via an LLM.

The LLM never touches the actual video — it only reads the transcript and
returns structured timestamps + metadata. Output is enforced via a
tool/function-forced structured call (so we always get valid JSON shape
back), then independently validated against the source video's actual
duration.

Two providers are supported out of the box (config.llm.provider):
  - "openai"    (default — uses OPENAI_API_KEY, Chat Completions tool calling)
  - "anthropic" (uses ANTHROPIC_API_KEY, Messages API tool calling)

Both funnel through the same retry loop and the same validate_and_build_clips()
— to add a third provider, write a `_request_clips_<name>(config, prompt)`
function that returns the raw `clips` list and register it in `_PROVIDERS`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.config import Config, get_api_key
from src.exceptions import ClipSelectionError, ClipValidationError, MalformedLLMResponseError
from src.logging_setup import get_logger
from src.models import ClipCandidate, Transcript

logger = get_logger("clip_selection")

_CLIPS_ARRAY_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "properties": {
            "start_time": {"type": "number", "description": "Clip start, in seconds from video start."},
            "end_time": {"type": "number", "description": "Clip end, in seconds from video start."},
            "title": {"type": "string"},
            "hook": {"type": "string"},
            "reason": {"type": "string"},
            "caption_text": {"type": "string"},
        },
        "required": ["start_time", "end_time", "title", "hook", "reason", "caption_text"],
        "additionalProperties": False,
    },
}

_TOOL_DESCRIPTION = "Return the selected Shorts-worthy clips from the transcript."


def _load_prompt_template(prompt_path: str) -> str:
    path = Path(prompt_path)
    if not path.exists():
        raise ClipSelectionError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def _render_prompt(template: str, transcript: Transcript, num_shorts: int, min_seconds: int, max_seconds: int) -> str:
    return template.format(
        num_shorts=num_shorts,
        duration_seconds=transcript.duration,
        duration_minutes=transcript.duration / 60.0,
        transcript=transcript.as_timestamped_text(),
        min_seconds=min_seconds,
        max_seconds=max_seconds,
    )


# --------------------------------------------------------------------------
# Provider: OpenAI (default)
# --------------------------------------------------------------------------

def _request_clips_openai(config: Config, prompt: str) -> list[dict]:
    import openai  # noqa: PLC0415 - only required if this provider is selected

    llmcfg = config.llm
    client = openai.OpenAI(api_key=get_api_key("openai"))

    tool = {
        "type": "function",
        "function": {
            "name": "select_clips",
            "description": _TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {"clips": _CLIPS_ARRAY_SCHEMA},
                "required": ["clips"],
                "additionalProperties": False,
            },
        },
    }

    response = client.chat.completions.create(
        model=llmcfg.model,
        max_tokens=int(llmcfg.get("max_tokens", 8000)),
        messages=[{"role": "user", "content": prompt}],
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "select_clips"}},
    )

    message = response.choices[0].message
    tool_calls = message.tool_calls or []
    for call in tool_calls:
        if call.function.name != "select_clips":
            continue
        try:
            args = json.loads(call.function.arguments)
        except json.JSONDecodeError as exc:
            raise MalformedLLMResponseError(f"OpenAI returned invalid JSON for select_clips: {exc}") from exc
        clips = args.get("clips")
        if not isinstance(clips, list) or not clips:
            raise MalformedLLMResponseError("OpenAI returned an empty or malformed 'clips' array.")
        return clips

    raise MalformedLLMResponseError("OpenAI response did not include a select_clips tool call.")


# --------------------------------------------------------------------------
# Provider: Anthropic (Claude)
# --------------------------------------------------------------------------

def _request_clips_anthropic(config: Config, prompt: str) -> list[dict]:
    import anthropic  # noqa: PLC0415 - only required if this provider is selected

    llmcfg = config.llm
    client = anthropic.Anthropic(api_key=get_api_key("anthropic"))

    tool_schema = {
        "name": "select_clips",
        "description": _TOOL_DESCRIPTION,
        "input_schema": {
            "type": "object",
            "properties": {"clips": _CLIPS_ARRAY_SCHEMA},
            "required": ["clips"],
            "additionalProperties": False,
        },
    }

    message = client.messages.create(
        model=llmcfg.model,
        max_tokens=int(llmcfg.get("max_tokens", 8000)),
        tools=[tool_schema],
        tool_choice={"type": "tool", "name": "select_clips"},
        messages=[{"role": "user", "content": prompt}],
    )

    for block in message.content:
        if block.type == "tool_use" and block.name == "select_clips":
            clips = block.input.get("clips")
            if not isinstance(clips, list) or not clips:
                raise MalformedLLMResponseError("Claude returned an empty or malformed 'clips' array.")
            return clips
    raise MalformedLLMResponseError("Claude response did not include a select_clips tool call.")


_PROVIDERS = {
    "openai": _request_clips_openai,
    "anthropic": _request_clips_anthropic,
}


def _is_retryable(exc: Exception) -> bool:
    """Works across both the openai and anthropic SDKs without importing
    either at module load time: both expose a RateLimitError, an
    APIConnectionError, and status-coded errors with a `.status_code`.
    """
    type_name = type(exc).__name__
    if type_name in ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"):
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and status_code >= 500


def validate_and_build_clips(
    raw_clips: list[dict],
    source_duration: float,
    min_seconds: float,
    max_seconds: float,
    max_clips: int,
) -> list[ClipCandidate]:
    candidates: list[ClipCandidate] = []
    for i, raw in enumerate(raw_clips):
        try:
            start = float(raw["start_time"])
            end = float(raw["end_time"])
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Skipping clip %d: invalid timestamps (%s)", i, exc)
            continue

        if end <= start:
            logger.warning("Skipping clip %d: end_time (%.1f) <= start_time (%.1f)", i, end, start)
            continue
        if start < 0 or end > source_duration:
            logger.warning(
                "Skipping clip %d: [%.1f, %.1f] falls outside source duration (%.1fs)",
                i, start, end, source_duration,
            )
            continue

        duration = end - start
        if duration < min_seconds * 0.6:
            # Hard floor well below the target minimum — anything this short is
            # almost certainly a bad cut rather than a stylistic choice.
            logger.warning("Skipping clip %d: too short (%.1fs)", i, duration)
            continue
        if duration > max_seconds * 1.5:
            logger.warning("Skipping clip %d: too long (%.1fs)", i, duration)
            continue

        title = str(raw.get("title", "")).strip() or f"Clip {i + 1}"
        hook = str(raw.get("hook", "")).strip()
        reason = str(raw.get("reason", "")).strip()
        caption_text = str(raw.get("caption_text", "")).strip() or title

        candidates.append(
            ClipCandidate(
                start_time=round(start, 2),
                end_time=round(end, 2),
                title=title,
                hook=hook,
                reason=reason,
                caption_text=caption_text,
            )
        )

    if not candidates:
        raise ClipValidationError(
            "No clip candidates survived validation. The LLM's suggested timestamps may not "
            "correspond to the actual source video."
        )

    # Drop overlapping clips (keep the first/earlier one), then cap to max_clips.
    candidates.sort(key=lambda c: c.start_time)
    deduped: list[ClipCandidate] = []
    for c in candidates:
        if deduped and c.start_time < deduped[-1].end_time:
            logger.warning("Dropping clip '%s' — overlaps previous clip", c.title)
            continue
        deduped.append(c)

    return deduped[:max_clips]


def select_clips(config: Config, transcript: Transcript, source_duration: float) -> list[ClipCandidate]:
    llmcfg = config.llm
    pcfg = config.pipeline

    provider_name = llmcfg.get("provider", "openai")
    request_fn = _PROVIDERS.get(provider_name)
    if request_fn is None:
        raise ClipSelectionError(
            f"Unknown llm.provider '{provider_name}' in config/settings.yaml. "
            f"Supported: {', '.join(_PROVIDERS)}"
        )

    template = _load_prompt_template(llmcfg.get("prompt_path", "prompts/clip_selection.txt"))
    prompt = _render_prompt(
        template,
        transcript,
        num_shorts=pcfg.num_shorts,
        min_seconds=pcfg.min_clip_seconds,
        max_seconds=pcfg.max_clip_seconds,
    )

    max_retries = int(llmcfg.get("max_retries", 4))
    base_delay = float(llmcfg.get("retry_base_delay_seconds", 2.0))

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw_clips = request_fn(config, prompt)
            clips = validate_and_build_clips(
                raw_clips,
                source_duration=source_duration,
                min_seconds=pcfg.min_clip_seconds,
                max_seconds=pcfg.max_clip_seconds,
                max_clips=pcfg.num_shorts,
            )
            logger.info("%s selected %d valid clip(s) on attempt %d", provider_name, len(clips), attempt)
            return clips

        except ImportError as exc:
            pip_name = "openai" if provider_name == "openai" else "anthropic"
            raise ClipSelectionError(
                f"The '{pip_name}' package is not installed. Run: pip install -r requirements.txt"
            ) from exc
        except (MalformedLLMResponseError, ClipValidationError) as exc:
            last_error = exc
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning("Invalid clip selection response (attempt %d/%d): %s — retrying", attempt, max_retries, exc)
            time.sleep(delay)
        except Exception as exc:
            last_error = exc
            if not _is_retryable(exc):
                raise ClipSelectionError(f"{provider_name} API rejected the request: {exc}") from exc
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "%s API error (attempt %d/%d): %s — retrying in %.1fs",
                provider_name, attempt, max_retries, exc, delay,
            )
            time.sleep(delay)

    raise ClipSelectionError(
        f"Clip selection failed after {max_retries} attempts. Last error: {last_error}"
    ) from last_error
