from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.exceptions import AudioDownloadError, InvalidYouTubeURLError, TranscriptFetchError
from src.models import Transcript, TranscriptSegment
from src.youtube_transcript import extract_video_id, fetch_captions, fetch_transcript


class DummyConfig(dict):
    """Minimal stand-in for src.config.Config — enough attribute/dict access
    for fetch_transcript's config.chapters.get(...) calls."""

    def __getattr__(self, name):
        return self[name]


@pytest.mark.parametrize(
    "url,expected_id",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=abc", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=xyz", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id_valid(url, expected_id):
    assert extract_video_id(url) == expected_id


@pytest.mark.parametrize("bad_input", ["", "not a url", "https://example.com/video", "short"])
def test_extract_video_id_invalid(bad_input):
    with pytest.raises(InvalidYouTubeURLError):
        extract_video_id(bad_input)


def test_fetch_captions_disabled_returns_none():
    from youtube_transcript_api._errors import TranscriptsDisabled

    with patch("youtube_transcript_api.YouTubeTranscriptApi") as MockApi:
        MockApi.return_value.fetch.side_effect = TranscriptsDisabled("some-video-id")
        result = fetch_captions("some-video-id", ["en"])

    assert result is None


def test_fetch_captions_unexpected_error_propagates():
    with patch("youtube_transcript_api.YouTubeTranscriptApi") as MockApi:
        MockApi.return_value.fetch.side_effect = RuntimeError("boom")
        with pytest.raises(TranscriptFetchError):
            fetch_captions("some-video-id", ["en"])


def test_fetch_transcript_falls_back_to_whisper_when_captions_disabled(tmp_path):
    config = DummyConfig(
        chapters=DummyConfig(caption_languages=["en"], whisper_fallback_enabled=True),
    )

    fake_audio_path = tmp_path / "vid_audio.webm"
    fake_audio_path.write_bytes(b"fake-audio")

    fake_transcript = Transcript(
        segments=[TranscriptSegment(text="hello", start=0.0, end=1.0, words=[])],
        language="en",
        duration=600.0,
    )
    fake_provider = MagicMock()
    fake_provider.transcribe.return_value = fake_transcript

    with (
        patch("src.youtube_transcript.fetch_video_metadata", return_value={"duration": 600.0, "title": "Some Video"}),
        patch("src.youtube_transcript.fetch_captions", return_value=None) as mock_fetch_captions,
        patch("src.youtube_transcript.require_binaries") as mock_require_binaries,
        patch("src.youtube_transcript.download_audio", return_value=fake_audio_path) as mock_download_audio,
        patch("src.youtube_transcript.get_provider", return_value=fake_provider) as mock_get_provider,
    ):
        video_id, transcript, metadata = fetch_transcript(
            config, "https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path
        )

    assert video_id == "dQw4w9WgXcQ"
    assert transcript is fake_transcript
    assert metadata["duration"] == 600.0

    mock_fetch_captions.assert_called_once()
    mock_require_binaries.assert_called_once()
    mock_download_audio.assert_called_once()
    mock_get_provider.assert_called_once_with(config)
    fake_provider.transcribe.assert_called_once_with(fake_audio_path)
    # the downloaded scratch audio file must be cleaned up after transcription
    assert not fake_audio_path.exists()


def test_fetch_transcript_skips_whisper_when_disabled(tmp_path):
    config = DummyConfig(
        chapters=DummyConfig(caption_languages=["en"], whisper_fallback_enabled=False),
    )

    with (
        patch("src.youtube_transcript.fetch_video_metadata", return_value={"duration": 600.0, "title": "Some Video"}),
        patch("src.youtube_transcript.fetch_captions", return_value=None),
        patch("src.youtube_transcript.download_audio") as mock_download_audio,
    ):
        with pytest.raises(TranscriptFetchError):
            fetch_transcript(config, "https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path)

    mock_download_audio.assert_not_called()


def test_fetch_transcript_uses_captions_when_available(tmp_path):
    config = DummyConfig(
        chapters=DummyConfig(caption_languages=["en"], whisper_fallback_enabled=True),
    )
    fake_transcript = Transcript(
        segments=[TranscriptSegment(text="hi", start=0.0, end=1.0, words=[])], language="en", duration=600.0
    )

    with (
        patch("src.youtube_transcript.fetch_video_metadata", return_value={"duration": 600.0, "title": "Some Video"}),
        patch("src.youtube_transcript.fetch_captions", return_value=fake_transcript),
        patch("src.youtube_transcript.download_audio") as mock_download_audio,
        patch("src.youtube_transcript.get_provider") as mock_get_provider,
    ):
        video_id, transcript, metadata = fetch_transcript(
            config, "https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path
        )

    assert transcript is fake_transcript
    mock_download_audio.assert_not_called()
    mock_get_provider.assert_not_called()
