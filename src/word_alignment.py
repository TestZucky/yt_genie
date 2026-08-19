"""Diff-based alignment of user-corrected caption text onto transcribed word
timings, so a correction may add or remove words instead of only editing 1:1.

Unchanged words keep their exact timings, a run of changed words shares out
the replaced run's time span, removed words free their slot, and inserted
words take the silence between their neighbours (borrowing a sliver from the
neighbours themselves when the audio has no gap there).

Used by both Subtitle Studio (whole-video corrections) and the Shorts
caption editor (per-clip corrections persisted back into the run's shared
transcript).
"""

from __future__ import annotations

import difflib
import re

from src.exceptions import InputValidationError
from src.models import Transcript, Word

MIN_INSERTED_WORD_DURATION = 0.12  # seconds granted to a word with no gap to occupy


def _match_key(text: str) -> str:
    """Case/punctuation-insensitive form used only for aligning edited words
    to transcribed ones — 'Hello,' still matches a correction of 'hello'.
    """
    return re.sub(r"[^\w']+", "", text.lower())


def align_word_corrections(originals: list[Word], edited_words: list[str]) -> list[Word]:
    """Returns a new word list whose text is `edited_words` but whose timings
    come from `originals` — without requiring the counts to match.

    `originals` is not mutated, so repeated corrections always re-align
    against the pristine transcription rather than compounding.
    """
    originals = [w for w in originals if w.text.strip()]
    edited = [t for t in (t.strip() for t in edited_words) if t]
    if not originals:
        raise InputValidationError("The transcription contains no words to correct.")
    if not edited:
        raise InputValidationError("The corrected caption text is empty.")

    matcher = difflib.SequenceMatcher(
        a=[_match_key(w.text) for w in originals],
        b=[_match_key(t) for t in edited],
        autojunk=False,
    )

    out: list[Word] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                orig = originals[i1 + k]
                out.append(Word(text=edited[j1 + k], start=orig.start, end=orig.end, probability=orig.probability))
        elif tag == "delete":
            continue
        else:  # "replace" or "insert"
            count = j2 - j1
            if i2 > i1:
                span_start, span_end = originals[i1].start, originals[i2 - 1].end
            else:
                # Pure insertion: occupy the gap between the neighbouring
                # original words (or a nominal span at either edge).
                span_start = originals[i1 - 1].end if i1 > 0 else max(0.0, originals[0].start - MIN_INSERTED_WORD_DURATION * count)
                span_end = originals[i1].start if i1 < len(originals) else originals[-1].end + MIN_INSERTED_WORD_DURATION * count
                span_end = max(span_end, span_start + MIN_INSERTED_WORD_DURATION * count)
            step = (span_end - span_start) / count
            for k in range(count):
                out.append(Word(text=edited[j1 + k], start=span_start + k * step, end=span_start + (k + 1) * step))

    # An insertion into gapless audio can spill past the next word's start —
    # settle any overlap at the midpoint so words stay in order.
    for prev, cur in zip(out, out[1:]):
        if cur.start < prev.end:
            mid = max(prev.start, min(cur.end, (prev.end + cur.start) / 2))
            prev.end = mid
            cur.start = mid

    return out


def _snap_into_ranges(word: Word, ranges: list[tuple[float, float]]) -> None:
    """Nudges `word` to intersect its nearest range if it fell outside all of
    them (an insertion at a range edge can) — `words_in_range` lookups would
    otherwise never see it.
    """
    for lo, hi in ranges:
        if word.end > lo and word.start < hi:
            return
    lo, hi = min(ranges, key=lambda r: min(abs(word.start - r[1]), abs(word.end - r[0])))
    duration = min(max(word.end - word.start, MIN_INSERTED_WORD_DURATION), hi - lo)
    if word.start >= hi:
        word.start, word.end = hi - duration, hi
    else:
        word.start, word.end = lo, lo + duration


def apply_clip_word_corrections(
    transcript: Transcript, ranges: list[tuple[float, float]], edited_words: list[str]
) -> None:
    """Replaces the words inside `ranges` (a clip's segment time spans, in
    stitch order) with `edited_words`, diff-aligned onto their original
    timings. Mutates `transcript` in place so the correction persists for
    later re-renders and editor loads, matching the pre-alignment behaviour.
    """
    originals: list[Word] = []
    for lo, hi in ranges:
        originals.extend(transcript.words_in_range(lo, hi))
    aligned = align_word_corrections(originals, edited_words)
    for word in aligned:
        _snap_into_ranges(word, ranges)

    old_ids = {id(w) for w in originals}
    for seg in transcript.segments:
        seg.words = [w for w in seg.words if id(w) not in old_ids]

    for word in aligned:
        _insert_word(transcript, word)


def _insert_word(transcript: Transcript, word: Word) -> None:
    """Inserts `word` into the transcript segment containing (or nearest to)
    its start time, keeping that segment's words sorted by start.
    """
    def distance(seg) -> float:
        if seg.start <= word.start <= seg.end:
            return 0.0
        return min(abs(word.start - seg.start), abs(word.start - seg.end))

    seg = min(transcript.segments, key=distance)
    idx = 0
    while idx < len(seg.words) and seg.words[idx].start <= word.start:
        idx += 1
    seg.words.insert(idx, word)
