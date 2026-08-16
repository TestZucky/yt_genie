import pytest

from src.chapter_generation import format_chapters_youtube, validate_and_build_chapters
from src.exceptions import ChapterValidationError
from src.models import ChapterCandidate


def test_no_chapters_survive_raises():
    with pytest.raises(ChapterValidationError):
        validate_and_build_chapters([], source_duration=600, min_chapters=3, max_chapters=12, min_chapter_seconds=10)


def test_all_entries_invalid_raises():
    raw = [{"start_time": "not-a-number", "title": "x"}, {"start_time": 10}]  # missing title
    with pytest.raises(ChapterValidationError):
        validate_and_build_chapters(raw, source_duration=600, min_chapters=3, max_chapters=12, min_chapter_seconds=10)


def test_first_chapter_not_near_zero_raises():
    raw = [
        {"start_time": 30, "title": "A"},
        {"start_time": 100, "title": "B"},
        {"start_time": 200, "title": "C"},
    ]
    with pytest.raises(ChapterValidationError):
        validate_and_build_chapters(raw, source_duration=600, min_chapters=3, max_chapters=12, min_chapter_seconds=10)


def test_first_chapter_near_zero_is_snapped():
    raw = [
        {"start_time": 1.4, "title": "Intro"},
        {"start_time": 100, "title": "B"},
        {"start_time": 200, "title": "C"},
    ]
    chapters = validate_and_build_chapters(raw, source_duration=600, min_chapters=3, max_chapters=12, min_chapter_seconds=10)
    assert chapters[0].start_time == 0.0
    assert chapters[0].title == "Intro"


def test_chapters_too_close_together_are_dropped():
    raw = [
        {"start_time": 0, "title": "Intro"},
        {"start_time": 100, "title": "B"},
        {"start_time": 105, "title": "too close to B"},
        {"start_time": 200, "title": "C"},
    ]
    chapters = validate_and_build_chapters(raw, source_duration=600, min_chapters=3, max_chapters=12, min_chapter_seconds=10)
    assert [c.start_time for c in chapters] == [0.0, 100.0, 200.0]


def test_chapters_beyond_source_duration_are_dropped():
    raw = [
        {"start_time": 0, "title": "Intro"},
        {"start_time": 100, "title": "B"},
        {"start_time": 200, "title": "C"},
        {"start_time": 9999, "title": "way past the end"},
    ]
    chapters = validate_and_build_chapters(raw, source_duration=600, min_chapters=3, max_chapters=12, min_chapter_seconds=10)
    assert all(c.start_time <= 600 for c in chapters)
    assert len(chapters) == 3


def test_fewer_than_min_chapters_survive_raises():
    raw = [
        {"start_time": 0, "title": "Intro"},
        {"start_time": 5, "title": "too close, gets dropped"},
    ]
    with pytest.raises(ChapterValidationError):
        validate_and_build_chapters(raw, source_duration=600, min_chapters=3, max_chapters=12, min_chapter_seconds=10)


def test_capped_to_max_chapters():
    raw = [{"start_time": i * 20, "title": f"Chapter {i}"} for i in range(20)]
    chapters = validate_and_build_chapters(raw, source_duration=1000, min_chapters=3, max_chapters=5, min_chapter_seconds=10)
    assert len(chapters) == 5


def test_format_chapters_youtube_under_an_hour():
    chapters = [
        ChapterCandidate(start_time=0.0, title="Intro"),
        ChapterCandidate(start_time=65.0, title="Setup"),
        ChapterCandidate(start_time=605.0, title="Deep dive"),
    ]
    assert format_chapters_youtube(chapters) == "0:00 Intro\n1:05 Setup\n10:05 Deep dive"


def test_format_chapters_youtube_over_an_hour():
    chapters = [
        ChapterCandidate(start_time=0.0, title="Intro"),
        ChapterCandidate(start_time=3725.0, title="Later section"),
    ]
    assert format_chapters_youtube(chapters) == "0:00 Intro\n1:02:05 Later section"
