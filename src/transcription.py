"""Transcription stage: audio -> word-level timestamped Transcript.

Default provider is faster-whisper, running fully local/offline (no API key
needed). The provider is behind a small ABC so it can be swapped (e.g. for an
OpenAI Whisper API provider) without touching the rest of the pipeline —
callers only depend on `TranscriptionProvider.transcribe()`.

Technical-term accuracy strategy (per the project brief — do not blindly
trust transcription):
  1. An `initial_prompt` built from config.transcription.vocabulary biases
     Whisper's decoding toward known technical terms up front.
  2. A post-hoc find/replace pass (config.transcription.corrections) fixes
     terms Whisper still reliably mangles, applied both to segment text (for
     the LLM prompt) and to word-level timing (for captions, redistributing
     timestamps evenly across the corrected span when token counts change).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

from src.config import Config
from src.exceptions import TranscriptionError
from src.logging_setup import get_logger
from src.models import Transcript, TranscriptSegment, Word

logger = get_logger("transcription")


class TranscriptionProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str | Path) -> Transcript:
        raise NotImplementedError


def _resolve_device_and_compute_type(device_cfg: str, compute_type_cfg: str) -> tuple[str, str]:
    device = device_cfg
    if device == "auto":
        device = "cpu"
        try:
            import ctranslate2  # noqa: PLC0415

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
        except Exception:  # pragma: no cover - best-effort GPU detection
            device = "cpu"

    compute_type = compute_type_cfg
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    return device, compute_type


def _build_initial_prompt(vocabulary: list[str]) -> str | None:
    if not vocabulary:
        return None
    return "Technical terms used in this video: " + ", ".join(vocabulary) + "."


def _apply_corrections_to_text(text: str, corrections: dict[str, str]) -> str:
    for wrong, right in corrections.items():
        text = re.sub(re.escape(wrong), right, text, flags=re.IGNORECASE)
    return text


def _apply_corrections_to_words(words: list[Word], corrections: dict[str, str]) -> list[Word]:
    if not corrections or not words:
        return words

    original_text = " ".join(w.text.strip() for w in words)
    corrected_text = _apply_corrections_to_text(original_text, corrections)
    if corrected_text == original_text:
        return words

    new_tokens = corrected_text.split()
    if len(new_tokens) == len(words):
        return [
            Word(text=t, start=w.start, end=w.end, probability=w.probability)
            for t, w in zip(new_tokens, words)
        ]

    # Token count changed (e.g. "post grey s" -> "PostgreSQL"): redistribute
    # timestamps evenly across the original span. Approximate, but keeps
    # captions synchronized closely enough to be unnoticeable.
    start, end = words[0].start, words[-1].end
    span = max(end - start, 0.05)
    n = len(new_tokens)
    return [
        Word(
            text=t,
            start=start + span * i / n,
            end=start + span * (i + 1) / n,
            probability=0.9,
        )
        for i, t in enumerate(new_tokens)
    ]


class FasterWhisperProvider(TranscriptionProvider):
    def __init__(self, config: Config):
        self._config = config
        self._model = None  # lazy-loaded — avoids paying model-load cost on --help etc.

    def _get_model(self):
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel  # noqa: PLC0415
        except ImportError as exc:
            raise TranscriptionError(
                "faster-whisper is not installed. Run: pip install -r requirements.txt"
            ) from exc

        tcfg = self._config.transcription
        device, compute_type = _resolve_device_and_compute_type(tcfg.device, tcfg.compute_type)
        logger.info(
            "Loading faster-whisper model '%s' (device=%s, compute_type=%s)...",
            tcfg.model_size, device, compute_type,
        )
        try:
            self._model = WhisperModel(tcfg.model_size, device=device, compute_type=compute_type)
        except Exception as exc:
            raise TranscriptionError(f"Failed to load Whisper model '{tcfg.model_size}': {exc}") from exc
        return self._model

    def transcribe(self, audio_path: str | Path) -> Transcript:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        model = self._get_model()
        tcfg = self._config.transcription
        initial_prompt = _build_initial_prompt(list(tcfg.get("vocabulary", []) or []))
        corrections = dict(tcfg.get("corrections", {}) or {})

        logger.info("Transcribing %s...", audio_path.name)
        try:
            segments_iter, info = model.transcribe(
                str(audio_path),
                language=tcfg.get("language", "en"),
                word_timestamps=bool(tcfg.get("word_timestamps", True)),
                initial_prompt=initial_prompt,
                vad_filter=True,
            )
        except Exception as exc:
            raise TranscriptionError(f"faster-whisper transcription failed: {exc}") from exc

        segments: list[TranscriptSegment] = []
        total_duration = 0.0
        for seg in segments_iter:
            words = [
                Word(text=w.word.strip(), start=w.start, end=w.end, probability=w.probability)
                for w in (seg.words or [])
            ]
            words = _apply_corrections_to_words(words, corrections)
            text = _apply_corrections_to_text(seg.text.strip(), corrections)
            segments.append(TranscriptSegment(text=text, start=seg.start, end=seg.end, words=words))
            total_duration = max(total_duration, seg.end)

        if not segments:
            raise TranscriptionError(
                "Transcription produced zero segments — the audio may be silent, "
                "corrupted, or in an unsupported format."
            )

        logger.info(
            "Transcribed %d segments (%.1fs, language=%s)",
            len(segments), total_duration, info.language,
        )
        return Transcript(segments=segments, language=info.language, duration=total_duration)


def get_provider(config: Config) -> TranscriptionProvider:
    provider_name = config.transcription.get("provider", "faster_whisper")
    if provider_name == "faster_whisper":
        return FasterWhisperProvider(config)
    raise TranscriptionError(f"Unknown transcription provider: {provider_name}")
