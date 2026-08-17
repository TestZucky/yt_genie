"""Shared data models used across the pipeline. Kept dependency-light (dataclasses)
so any stage (transcription, clip selection, captions, rendering) can be swapped
out without touching these shapes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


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
class ClipSegment:
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class ClipCandidate:
    """One Short. Usually a single continuous window, but may stitch together
    up to a few non-contiguous `segments` from the source (e.g. a hook early
    in the video + its payoff much later) so a Short can tell a complete
    story instead of being locked to one unbroken take.
    """

    segments: list[ClipSegment]
    title: str
    hook: str
    reason: str
    caption_text: str

    @property
    def start_time(self) -> float:
        return self.segments[0].start_time

    @property
    def end_time(self) -> float:
        return self.segments[-1].end_time

    @property
    def duration(self) -> float:
        return sum(seg.duration for seg in self.segments)

    def to_dict(self) -> dict:
        """dataclasses.asdict() only covers `segments` (its actual field) —
        this adds the derived start_time/end_time/duration too, since callers
        that serialize a clip for the UI or clips.json want those directly.
        """
        return {
            **asdict(self),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
        }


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
