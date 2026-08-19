from src.models import Transcript, TranscriptSegment, Word
from src.word_alignment import apply_clip_word_corrections


def make_transcript(segments):
    """segments: list of (seg_start, seg_end, [(text, start, end), ...])"""
    segs = []
    for start, end, words in segments:
        ws = [Word(text=t, start=s, end=e) for t, s, e in words]
        segs.append(TranscriptSegment(text=" ".join(w.text for w in ws), start=start, end=end, words=ws))
    return Transcript(segments=segs, language="en", duration=segs[-1].end)


def range_texts(transcript, ranges):
    out = []
    for lo, hi in ranges:
        out.extend(w.text for w in transcript.words_in_range(lo, hi))
    return out


def test_correction_with_added_word_persists_in_transcript():
    t = make_transcript([(0.0, 5.0, [("we", 0.0, 0.3), ("going", 1.0, 1.4), ("now", 1.5, 1.9)])])
    ranges = [(0.0, 5.0)]
    apply_clip_word_corrections(t, ranges, ["we", "are", "going", "now"])
    assert range_texts(t, ranges) == ["we", "are", "going", "now"]


def test_correction_with_removed_word_persists_in_transcript():
    t = make_transcript([(0.0, 5.0, [("uh", 0.0, 0.2), ("hello", 0.3, 0.7), ("there", 0.8, 1.2)])])
    ranges = [(0.0, 5.0)]
    apply_clip_word_corrections(t, ranges, ["hello", "there"])
    assert range_texts(t, ranges) == ["hello", "there"]


def test_words_outside_clip_ranges_are_untouched():
    t = make_transcript([
        (0.0, 5.0, [("before", 0.0, 0.4), ("helo", 2.0, 2.4), ("world", 2.5, 2.9), ("after", 4.0, 4.4)]),
    ])
    apply_clip_word_corrections(t, [(1.5, 3.5)], ["hello", "big", "world"])
    all_words = [w.text for w in t.words()]
    assert all_words == ["before", "hello", "big", "world", "after"]
    # untouched words keep their exact timings
    ws = t.words()
    assert (ws[0].start, ws[0].end) == (0.0, 0.4)
    assert (ws[-1].start, ws[-1].end) == (4.0, 4.4)


def test_word_appended_at_clip_end_stays_visible_in_range():
    # An insertion at the very end of a clip range gets a nominal span past
    # the last word — it must be snapped back so words_in_range still sees it.
    t = make_transcript([(0.0, 2.0, [("hello", 0.5, 1.0), ("there", 1.2, 2.0)])])
    ranges = [(0.0, 2.0)]
    apply_clip_word_corrections(t, ranges, ["hello", "there", "friend"])
    assert range_texts(t, ranges) == ["hello", "there", "friend"]


def test_multi_segment_clip_keeps_words_in_their_segments():
    t = make_transcript([
        (0.0, 3.0, [("one", 0.5, 1.0), ("too", 1.2, 1.6)]),
        (10.0, 13.0, [("three", 10.5, 11.0), ("four", 11.2, 11.6)]),
    ])
    ranges = [(0.0, 3.0), (10.0, 13.0)]
    apply_clip_word_corrections(t, ranges, ["one", "two", "three", "four"])
    assert range_texts(t, ranges) == ["one", "two", "three", "four"]
    # each segment still holds only its own words
    assert [w.text for w in t.segments[0].words] == ["one", "two"]
    assert [w.text for w in t.segments[1].words] == ["three", "four"]


def test_repeat_corrections_do_not_duplicate_words():
    t = make_transcript([(0.0, 5.0, [("helo", 0.0, 0.4), ("world", 0.5, 0.9)])])
    ranges = [(0.0, 5.0)]
    apply_clip_word_corrections(t, ranges, ["hello", "world"])
    apply_clip_word_corrections(t, ranges, ["hello", "there", "world"])
    assert range_texts(t, ranges) == ["hello", "there", "world"]
    assert len(t.words()) == 3
