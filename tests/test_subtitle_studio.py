import pytest

from src.exceptions import InputValidationError
from src.models import Transcript, TranscriptSegment, Word
from src.subtitle_studio import apply_word_corrections


def make_transcript(words):
    ws = [Word(text=t, start=s, end=e) for t, s, e in words]
    seg = TranscriptSegment(text=" ".join(w.text for w in ws), start=ws[0].start, end=ws[-1].end, words=ws)
    return Transcript(segments=[seg], language="en", duration=ws[-1].end)


def texts(transcript):
    return [w.text for w in transcript.words()]


def test_same_count_keeps_all_timings():
    t = make_transcript([("helo", 0.0, 0.4), ("world", 0.5, 0.9)])
    fixed = apply_word_corrections(t, ["hello", "world"])
    assert texts(fixed) == ["hello", "world"]
    ws = fixed.words()
    # "world" matched, so it keeps its exact timing; "helo"->"hello" is a
    # single-word replace, so it keeps its own span too.
    assert (ws[0].start, ws[0].end) == (0.0, 0.4)
    assert (ws[1].start, ws[1].end) == (0.5, 0.9)


def test_added_word_takes_the_gap_and_neighbors_keep_timings():
    t = make_transcript([("we", 0.0, 0.3), ("going", 1.0, 1.4), ("now", 1.5, 1.9)])
    fixed = apply_word_corrections(t, ["we", "are", "going", "now"])
    assert texts(fixed) == ["we", "are", "going", "now"]
    ws = fixed.words()
    assert (ws[0].start, ws[0].end) == (0.0, 0.3)
    assert (ws[2].start, ws[2].end) == (1.0, 1.4)
    assert (ws[3].start, ws[3].end) == (1.5, 1.9)
    # inserted word lives in the silence between its neighbors
    assert 0.3 <= ws[1].start < ws[1].end <= 1.0


def test_removed_word_frees_its_slot():
    t = make_transcript([("uh", 0.0, 0.2), ("hello", 0.3, 0.7), ("there", 0.8, 1.2)])
    fixed = apply_word_corrections(t, ["hello", "there"])
    assert texts(fixed) == ["hello", "there"]
    ws = fixed.words()
    assert (ws[0].start, ws[0].end) == (0.3, 0.7)
    assert (ws[1].start, ws[1].end) == (0.8, 1.2)


def test_one_word_replaced_by_two_shares_its_span():
    t = make_transcript([("gonna", 0.0, 0.6), ("leave", 0.7, 1.1)])
    fixed = apply_word_corrections(t, ["going", "to", "leave"])
    assert texts(fixed) == ["going", "to", "leave"]
    ws = fixed.words()
    assert ws[0].start == pytest.approx(0.0)
    assert ws[0].end == pytest.approx(0.3)
    assert ws[1].start == pytest.approx(0.3)
    assert ws[1].end == pytest.approx(0.6)
    assert (ws[2].start, ws[2].end) == (0.7, 1.1)


def test_insert_with_no_gap_stays_ordered():
    t = make_transcript([("a", 0.0, 0.5), ("c", 0.5, 1.0)])
    fixed = apply_word_corrections(t, ["a", "b", "c"])
    ws = fixed.words()
    assert texts(fixed) == ["a", "b", "c"]
    for prev, cur in zip(ws, ws[1:]):
        assert cur.start >= prev.end
        assert prev.end > prev.start


def test_matching_ignores_case_and_punctuation():
    t = make_transcript([("Hello,", 0.0, 0.4), ("world!", 0.5, 0.9)])
    fixed = apply_word_corrections(t, ["hello", "World"])
    ws = fixed.words()
    assert texts(fixed) == ["hello", "World"]
    assert (ws[0].start, ws[0].end) == (0.0, 0.4)
    assert (ws[1].start, ws[1].end) == (0.5, 0.9)


def test_original_transcript_is_not_mutated():
    t = make_transcript([("helo", 0.0, 0.4), ("world", 0.5, 0.9)])
    apply_word_corrections(t, ["hello", "big", "world"])
    assert texts(t) == ["helo", "world"]


def test_empty_correction_raises():
    t = make_transcript([("hello", 0.0, 0.4)])
    with pytest.raises(InputValidationError):
        apply_word_corrections(t, ["  ", ""])
