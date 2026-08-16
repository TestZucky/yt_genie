"""Custom exception hierarchy for the Shorts generator pipeline."""


class ShortsGeneratorError(Exception):
    """Base class for all pipeline errors."""


class InputValidationError(ShortsGeneratorError):
    """Raised when input files are missing, unreadable, or malformed."""


class MediaProbeError(ShortsGeneratorError):
    """Raised when ffprobe fails to read a media file."""


class TranscriptionError(ShortsGeneratorError):
    """Raised when transcription fails or produces unusable output."""


class ClipSelectionError(ShortsGeneratorError):
    """Raised when the LLM clip-selection step fails after retries."""


class MalformedLLMResponseError(ClipSelectionError):
    """Raised when the LLM response cannot be parsed into valid clip candidates."""


class ClipValidationError(ShortsGeneratorError):
    """Raised when a selected clip's timestamps are invalid for the source media."""


class CaptionGenerationError(ShortsGeneratorError):
    """Raised when caption image rendering fails."""


class RenderError(ShortsGeneratorError):
    """Raised when ffmpeg rendering fails."""


class FFmpegNotFoundError(ShortsGeneratorError):
    """Raised when ffmpeg/ffprobe binaries are not available on PATH."""
