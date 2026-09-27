import subprocess
from pathlib import Path

import pytest

from tribe_engine.media import (
    COST_PER_VIDEO_SECOND_USD,
    estimate_cost,
    find_videos,
    probe_duration,
    reel_id_from_path,
    trim_command,
)


def test_reel_id_is_filesystem_and_url_safe():
    assert reel_id_from_path(Path("My Reel #3 (final).MP4")) == "my-reel-3-final"


def test_reel_id_rejects_names_without_usable_characters():
    with pytest.raises(ValueError, match="reel id"):
        reel_id_from_path(Path("###.mp4"))


def test_find_videos_accepts_single_file_or_directory(tmp_path):
    # Arrange
    (tmp_path / "b.mov").touch()
    (tmp_path / "a.mp4").touch()
    (tmp_path / "notes.txt").touch()

    # Act / Assert
    assert [p.name for p in find_videos(tmp_path)] == ["a.mp4", "b.mov"]
    assert find_videos(tmp_path / "a.mp4") == [tmp_path / "a.mp4"]


def test_find_videos_rejects_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_videos(tmp_path / "missing")


def test_probe_duration_parses_ffprobe_output():
    def runner(cmd, **kwargs):
        assert cmd[0] == "ffprobe"
        return subprocess.CompletedProcess(cmd, 0, stdout="31.466\n", stderr="")

    assert probe_duration(Path("x.mp4"), runner=runner) == pytest.approx(31.466)


def test_probe_duration_raises_on_ffprobe_failure():
    def runner(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad file")

    with pytest.raises(RuntimeError, match="bad file"):
        probe_duration(Path("x.mp4"), runner=runner)


def test_estimate_cost_scales_with_total_video_seconds():
    # Act
    estimate = estimate_cost([30.0, 30.0])

    # Assert
    assert estimate.total_seconds == 60.0
    assert estimate.expected_usd == pytest.approx(60 * COST_PER_VIDEO_SECOND_USD)
    assert estimate.pessimistic_usd > estimate.expected_usd
    assert estimate.reels_per_credit_expected == pytest.approx(
        30.0 / (30 * COST_PER_VIDEO_SECOND_USD), rel=1e-6
    )


def test_estimate_cost_rejects_empty_batch():
    with pytest.raises(ValueError, match="no videos"):
        estimate_cost([])


def test_trim_command_reencodes_for_frame_accurate_cut():
    cmd = trim_command(Path("in.mov"), Path("out/x.mp4"), max_seconds=20)
    assert cmd[:2] == ["ffmpeg", "-y"]
    assert ["-t", "20"] == cmd[cmd.index("-t") : cmd.index("-t") + 2]
    assert "libx264" in cmd
    assert cmd[-1] == "out/x.mp4"


def test_trim_command_without_limit_keeps_full_length():
    assert "-t" not in trim_command(Path("in.mov"), Path("x.mp4"), max_seconds=None)
