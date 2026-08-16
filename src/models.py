"""Shared data models used across the pipeline. Kept dependency-light (dataclasses)
so any stage (transcription, clip selection, captions, rendering) can be swapped
out without touching these shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class TranscriptSegment:
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    segments: list[TranscriptSegment]
    language: str
    duration: float

    def words(self) -> list[Word]:
        out: list[Word] = []
        for seg in self.segments:
            out.extend(seg.words)
        return out

    def as_timestamped_text(self) -> str:
        lines = []
        for seg in self.segments:
            lines.append(f"[{seg.start:.1f} -> {seg.end:.1f}] {seg.text.strip()}")
        return "\n".join(lines)

    def words_in_range(self, start: float, end: float) -> list[Word]:
        return [w for w in self.words() if w.end > start and w.start < end]


@dataclass
class ClipCandidate:
    start_time: float
    end_time: float
    title: str
    hook: str
    reason: str
    caption_text: str

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class ChapterCandidate:
    start_time: float
    title: str


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool


@dataclass
class RenderedShort:
    index: int
    clip: ClipCandidate
    output_path: str
