import subprocess
import sys

import pytest

from tribe_engine import cli


def test_estimate_prints_cost_per_reel_and_monthly_capacity(tmp_path, monkeypatch, capsys):
    # Arrange
    (tmp_path / "a.mp4").touch()
    (tmp_path / "b.mp4").touch()
    monkeypatch.setattr(cli, "probe_duration", lambda path: 30.0)

    # Act
    code = cli.main(["estimate", str(tmp_path)])

    # Assert
    out = capsys.readouterr().out
    assert code == 0
    assert "a.mp4" in out and "b.mp4" in out
    assert "Reels per $30" in out


def test_errors_are_reported_without_traceback(tmp_path, capsys):
    code = cli.main(["estimate", str(tmp_path / "missing")])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_scan_runs_modal_app_with_reels_and_output_dir(tmp_path, monkeypatch):
    # Arrange
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    # Act
    code = cli.main(["scan", str(tmp_path), "--outputs", "out"])

    # Assert
    assert code == 0
    cmd = calls[0]
    # --detach keeps GPU work alive if the Mac's connection drops mid-scan
    assert cmd[:5] == [sys.executable, "-m", "modal", "run", "--detach"]
    assert cmd[5].endswith("modal_app/tribe_scan.py")
    assert cmd[cmd.index("--reels") + 1] == str(tmp_path)
    assert cmd[cmd.index("--out") + 1] == "out"


def test_prep_writes_one_mp4_per_video(tmp_path, monkeypatch):
    # Arrange
    src = tmp_path / "in"
    src.mkdir()
    (src / "My Clip.mov").touch()
    calls = []
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0),
    )

    # Act
    code = cli.main(["prep", str(src), "--out", str(tmp_path / "reels"), "--max-seconds", "20"])

    # Assert
    assert code == 0
    assert calls[0][-1] == str(tmp_path / "reels" / "my-clip.mp4")


def test_prep_surfaces_ffmpeg_errors(tmp_path, monkeypatch, capsys):
    (tmp_path / "x.mp4").touch()
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stderr="codec boom"),
    )

    assert cli.main(["prep", str(tmp_path), "--out", str(tmp_path / "o")]) == 1
    assert "codec boom" in capsys.readouterr().err


def test_report_writes_markdown_from_local_model(tmp_path, monkeypatch, capsys):
    # Arrange
    monkeypatch.setattr(cli, "report_inputs", lambda outputs, reel_id: ([], "A"))
    monkeypatch.setattr(
        cli, "generate_report", lambda messages, client, model, appendix: "# ok" + appendix
    )

    # Act
    code = cli.main(["report", "reel-a", "--outputs", str(tmp_path)])

    # Assert
    assert code == 0
    assert (tmp_path / "reel-a" / "report.md").read_text() == "# okA"
    assert "# ok" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["analyze", "calibrate", "view"])
def test_subcommands_are_registered(command):
    parser = cli.build_parser()
    assert command in parser._subparsers._group_actions[0].choices


def test_prep_refuses_two_videos_with_the_same_reel_id(tmp_path, capsys):
    (tmp_path / "clip.mp4").touch()
    (tmp_path / "clip.mov").touch()

    assert cli.main(["prep", str(tmp_path), "--out", str(tmp_path / "o")]) == 1
    assert "same reel id" in capsys.readouterr().err


def test_view_serves_outputs_and_videos_on_the_chosen_port(tmp_path, monkeypatch):
    # Arrange
    calls = {}
    monkeypatch.setattr(cli, "load_vertex_groups", lambda: {"visual": "groups"})
    monkeypatch.setattr(cli.viewer, "serve", lambda *args: calls.setdefault("args", args))

    # Act
    code = cli.main([
        "view", "--outputs", str(tmp_path / "out"), "--videos", str(tmp_path / "vids"),
        "--port", "9001", "--no-open",
    ])

    # Assert
    assert code == 0
    assert calls["args"] == (tmp_path / "out", tmp_path / "vids", {"visual": "groups"}, 9001, False)
