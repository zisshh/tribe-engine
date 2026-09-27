"""`tribe` command: estimate -> prep -> scan (Modal) -> analyze -> report -> calibrate, plus view."""

import argparse
import subprocess
import sys
from pathlib import Path

import httpx

from tribe_engine import viewer
from tribe_engine.media import (
    MONTHLY_CREDIT_USD,
    COST_PER_VIDEO_SECOND_USD,
    estimate_cost,
    find_videos,
    probe_duration,
    reel_id_from_path,
    trim_command,
)
from tribe_engine.pipeline import (
    REPORT_FILE,
    analyze_outputs,
    report_inputs,
    run_calibration,
)
from tribe_engine.regions import load_vertex_groups
from tribe_engine.report import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, generate_report

MODAL_APP = Path(__file__).resolve().parents[2] / "modal_app" / "tribe_scan.py"
DEFAULT_OUTPUTS = Path("outputs")
DEFAULT_VIDEOS = Path("reels")
TOP_CALIBRATION_ROWS = 10
STDERR_TAIL_CHARS = 800


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tribe", description=__doc__)
    commands = parser.add_subparsers(required=True)

    estimate = commands.add_parser("estimate", help="Modal cost for a batch of reels")
    estimate.add_argument("path", type=Path)
    estimate.set_defaults(handler=_estimate)

    prep = commands.add_parser("prep", help="re-encode (and optionally trim) reels")
    prep.add_argument("path", type=Path)
    prep.add_argument("--out", type=Path, default=Path("reels"))
    prep.add_argument("--max-seconds", type=float, default=None)
    prep.set_defaults(handler=_prep)

    scan = commands.add_parser("scan", help="run TRIBE v2 on Modal")
    scan.add_argument("path", type=Path)
    scan.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    scan.set_defaults(handler=_scan)

    analyze = commands.add_parser("analyze", help="brain areas -> features.csv")
    analyze.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    analyze.set_defaults(handler=_analyze)

    report = commands.add_parser("report", help="plain-English report via Qwen")
    report.add_argument("reel_id")
    report.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    report.add_argument("--model", default=DEFAULT_MODEL)
    report.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    report.set_defaults(handler=_report)

    calibrate = commands.add_parser("calibrate", help="features vs real metrics")
    calibrate.add_argument("metrics", type=Path)
    calibrate.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    calibrate.set_defaults(handler=_calibrate)

    view = commands.add_parser("view", help="live brain activity next to each reel")
    view.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    view.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS)
    view.add_argument("--port", type=int, default=viewer.DEFAULT_PORT)
    view.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    view.set_defaults(handler=_view)
    return parser


def _estimate(args: argparse.Namespace) -> int:
    videos = find_videos(args.path)
    durations = [probe_duration(video) for video in videos]
    for video, seconds in zip(videos, durations):
        print(f"{video.name:<40} {seconds:6.1f}s  ~${seconds * COST_PER_VIDEO_SECOND_USD:.2f}")
    est = estimate_cost(durations)
    print(
        f"\n{est.n_reels} reels, {est.total_seconds:.0f}s total: "
        f"~${est.expected_usd:.2f} expected, up to ~${est.pessimistic_usd:.2f}"
    )
    print(
        f"Reels per ${MONTHLY_CREDIT_USD:.0f} at this average length: "
        f"~{est.reels_per_credit_expected:.0f} expected, "
        f"~{est.reels_per_credit_pessimistic:.0f} pessimistic"
    )
    return 0


def _prep(args: argparse.Namespace) -> int:
    videos = find_videos(args.path)
    ids = [reel_id_from_path(video) for video in videos]
    duplicates = sorted({reel_id for reel_id in ids if ids.count(reel_id) > 1})
    if duplicates:
        raise ValueError(f"Several videos share the same reel id {duplicates}; rename them")
    args.out.mkdir(parents=True, exist_ok=True)
    for video, reel_id in zip(videos, ids):
        dst = args.out / f"{reel_id}.mp4"
        result = subprocess.run(
            trim_command(video, dst, args.max_seconds),
            capture_output=True, text=True, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed on {video}: {result.stderr[-STDERR_TAIL_CHARS:]}"
            )
        print(f"{video.name} -> {dst}")
    return 0


def _scan(args: argparse.Namespace) -> int:
    # --detach: a dropped connection no longer stops reels already on the GPU.
    cmd = [
        sys.executable, "-m", "modal", "run", "--detach", str(MODAL_APP),
        "--reels", str(args.path), "--out", str(args.outputs),
    ]
    code = subprocess.run(cmd, check=False).returncode
    if code != 0:
        print(
            "Scan did not finish locally. Reels that completed on Modal are kept; fetch one with\n"
            f"  uv run modal volume get tribe-io /outputs/<reel-id> {args.outputs}/",
            file=sys.stderr,
        )
    return code


def _analyze(args: argparse.Namespace) -> int:
    features, skipped = analyze_outputs(args.outputs, load_vertex_groups())
    for reel_id, reason in skipped.items():
        print(f"skipped {reel_id}: {reason}", file=sys.stderr)
    print(f"Analysed {len(features)} reels -> {args.outputs / 'features.csv'}")
    return 0


def _report(args: argparse.Namespace) -> int:
    messages, appendix = report_inputs(args.outputs, args.reel_id)
    with httpx.Client(base_url=args.ollama_url) as client:
        text = generate_report(messages, client, args.model, appendix)
    path = args.outputs / args.reel_id / REPORT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(text)
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    result, text = run_calibration(args.outputs, args.metrics)
    print(text)
    if not result.empty:
        print(result.head(TOP_CALIBRATION_ROWS).to_string(index=False))
    return 0


def _view(args: argparse.Namespace) -> int:
    viewer.serve(args.outputs, args.videos, load_vertex_groups(), args.port, not args.no_open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
