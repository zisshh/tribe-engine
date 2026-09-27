"""Local video helpers: find reels, probe length, trim, and estimate Modal cost."""

import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})

# Measured 2026-09-25 on an A10G: ~16 GPU-seconds per second of video
# ($0.0049/s GPU) plus CPU/RAM. The guide's all-in $0.0067/s matches.
COST_PER_VIDEO_SECOND_USD = 0.0067
# Headroom for slower runs (the cold first run was ~20 GPU-s per video second).
PESSIMISTIC_MULTIPLIER = 1.5
MONTHLY_CREDIT_USD = 30.0

Runner = Callable[..., subprocess.CompletedProcess]


@dataclass(frozen=True)
class CostEstimate:
    n_reels: int
    total_seconds: float
    expected_usd: float
    pessimistic_usd: float
    reels_per_credit_expected: float
    reels_per_credit_pessimistic: float


def reel_id_from_path(path: Path) -> str:
    """Lowercase, dash-separated id that is safe for volumes and filenames."""
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    if not slug:
        raise ValueError(f"Cannot derive a reel id from {path.name!r}; rename the file")
    return slug


def find_videos(path: Path) -> list[Path]:
    """A single video file, or every video directly inside a directory."""
    if not path.exists():
        raise FileNotFoundError(f"No such file or directory: {path}")
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)


def probe_duration(path: Path, runner: Runner = subprocess.run) -> float:
    """Video length in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    result = runner(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {result.stderr.strip()}")
    return float(result.stdout.strip())


def estimate_cost(durations: Sequence[float]) -> CostEstimate:
    """Expected and pessimistic Modal cost for a batch of reels."""
    if not durations:
        raise ValueError("There are no videos to estimate")
    total = float(sum(durations))
    per_reel = total / len(durations) * COST_PER_VIDEO_SECOND_USD
    return CostEstimate(
        n_reels=len(durations),
        total_seconds=total,
        expected_usd=total * COST_PER_VIDEO_SECOND_USD,
        pessimistic_usd=total * COST_PER_VIDEO_SECOND_USD * PESSIMISTIC_MULTIPLIER,
        reels_per_credit_expected=MONTHLY_CREDIT_USD / per_reel,
        reels_per_credit_pessimistic=MONTHLY_CREDIT_USD
        / (per_reel * PESSIMISTIC_MULTIPLIER),
    )


def trim_command(src: Path, dst: Path, max_seconds: float | None) -> list[str]:
    """ffmpeg args to re-encode (frame-accurate) and optionally cap length."""
    limit = ["-t", f"{max_seconds:g}"] if max_seconds else []
    return [
        "ffmpeg", "-y", "-i", str(src), *limit,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst),
    ]
