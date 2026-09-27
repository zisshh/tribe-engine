"""Local web viewer: a reel's video next to its live predicted brain activity.

`tribe view` serves a single page on 127.0.0.1. The page draws the inflated
fsaverage5 cortex with WebGL and colours every vertex from TRIBE's per-second
predictions, interpolated as the video plays.
"""

import base64
import json
import re
import threading
import webbrowser
from collections.abc import Mapping
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np

from tribe_engine.features import group_timeseries, load_prediction
from tribe_engine.media import find_videos, reel_id_from_path
from tribe_engine.pipeline import PREDS_FILE, REPORT_FILE, read_words

STATIC_DIR = Path(__file__).parent / "viewer_static"
STATIC_FILES = frozenset({"index.html", "viewer.css", "app.js", "brain.js", "charts.js"})
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}
DEFAULT_PORT = 8080
HOST = "127.0.0.1"
INT8_MAX = 127
DISPLAY_PERCENTILE = 99.0
DEFAULT_WORD_SECONDS = 0.3
STREAM_CHUNK_BYTES = 256 * 1024
BROWSER_OPEN_DELAY_S = 0.5
REEL_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_RANGE_PATTERN = re.compile(r"^bytes=(\d*)-(\d*)$")

# At most 8 categorical series per chart; valuation is left to the report
# because its fMRI signal is the least reliable.
CHART_GROUPS = (
    "visual",
    "faces_objects",
    "auditory",
    "language",
    "narrative_social",
    "attention",
    "salience",
    "motor_body",
)
GROUP_LABELS = {
    "visual": "Visual",
    "faces_objects": "Faces & objects",
    "auditory": "Auditory",
    "language": "Language",
    "narrative_social": "Story & social",
    "attention": "Attention",
    "salience": "Salience",
    "motor_body": "Motor & body",
}


def quantize(preds: np.ndarray) -> tuple[str, float]:
    """Base64 int8 predictions plus the scale that maps 127 back to a value."""
    scale = float(np.abs(preds).max()) or 1.0
    quantized = np.round(preds / scale * INT8_MAX).astype(np.int8)
    return _b64(quantized), scale


@lru_cache(maxsize=1)
def mesh_payload() -> dict:
    """Inflated fsaverage5 hemispheres with sulcal depth for shading."""
    from nilearn import datasets, surface

    fsaverage = datasets.fetch_surf_fsaverage("fsaverage5")
    payload = {}
    for hemi in ("left", "right"):
        mesh = surface.load_surf_mesh(fsaverage[f"infl_{hemi}"])
        sulc = surface.load_surf_data(fsaverage[f"sulc_{hemi}"])
        payload[hemi] = {
            "coords": _b64(np.asarray(mesh.coordinates, dtype="<f4")),
            "faces": _b64(np.asarray(mesh.faces, dtype="<u4")),
            "sulc": _b64(np.asarray(sulc, dtype="<f4")),
        }
    return payload


def list_reels(outputs: Path) -> list[str]:
    return sorted(path.parent.name for path in outputs.glob(f"*/{PREDS_FILE}"))


def find_video(videos: Path | None, reel_id: str) -> Path | None:
    """The video in `videos` whose normalised name is `reel_id`, if any."""
    if videos is None or not videos.is_dir():
        return None
    for video in find_videos(videos):
        if reel_id_from_path(video) == reel_id:
            return video
    return None


def reel_payload(
    outputs: Path, reel_id: str, groups: Mapping[str, np.ndarray]
) -> dict:
    """Everything the page needs to draw one reel."""
    reel_dir = outputs / reel_id
    preds, starts = load_prediction(reel_dir / PREDS_FILE)
    encoded, scale = quantize(preds)
    chart_groups = {name: groups[name] for name in CHART_GROUPS}
    timeseries = group_timeseries(preds, chart_groups, starts)
    report_path = reel_dir / REPORT_FILE
    return {
        "id": reel_id,
        "n_seconds": int(preds.shape[0]),
        "n_vertices": int(preds.shape[1]),
        "starts": [float(s) for s in starts],
        "preds": encoded,
        "scale": scale,
        "display_max": float(np.percentile(np.abs(preds), DISPLAY_PERCENTILE)),
        "overall": {
            "mean": preds.mean(axis=1).round(5).tolist(),
            "std": preds.std(axis=1).round(5).tolist(),
        },
        "groups": [
            {"id": name, "label": GROUP_LABELS[name],
             "values": timeseries[name].round(5).tolist()}
            for name in CHART_GROUPS
        ],
        "words": _words(reel_dir),
        "stats": {
            "timesteps": int(preds.shape[0]),
            "mean": float(preds.mean()),
            "max": float(preds.max()),
            "std": float(preds.std()),
        },
        "report": report_path.read_text() if report_path.exists() else None,
    }


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Single byte range from a Range header; None means serve the whole file."""
    match = _RANGE_PATTERN.match(header or "")
    if not match or match.groups() == ("", ""):
        return None
    first, last = match.groups()
    if first == "":
        return max(size - int(last), 0), size - 1
    start = int(first)
    if start >= size:
        raise ValueError(f"Range start {start} is past the end ({size} bytes)")
    end = min(int(last), size - 1) if last else size - 1
    return start, end


def make_handler(
    outputs: Path, videos: Path | None, groups: Mapping[str, np.ndarray]
) -> type[BaseHTTPRequestHandler]:
    """Request handler bound to one outputs folder and one videos folder."""

    class ViewerHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = unquote(urlparse(self.path).path)
            try:
                self._route(path)
            except LookupError:
                self.send_error(HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser cancelled a video range request

        def log_message(self, format: str, *args: object) -> None:
            pass  # keep the terminal quiet

        def _route(self, path: str) -> None:
            if path in ("/", "/index.html"):
                self._static("index.html")
            elif path.startswith("/static/"):
                self._static(path.removeprefix("/static/"))
            elif path == "/api/reels":
                reels = [
                    {"id": reel_id, "has_video": find_video(videos, reel_id) is not None}
                    for reel_id in list_reels(outputs)
                ]
                self._json(reels)
            elif path == "/api/mesh":
                self._json(mesh_payload())
            elif path.startswith("/api/reel/"):
                reel_id = self._reel_id(path.removeprefix("/api/reel/"))
                self._json(reel_payload(outputs, reel_id, groups))
            elif path.startswith("/video/"):
                self._video(self._reel_id(path.removeprefix("/video/")))
            else:
                raise LookupError(path)

        def _reel_id(self, candidate: str) -> str:
            if not REEL_ID_PATTERN.match(candidate) or candidate not in list_reels(outputs):
                raise LookupError(candidate)
            return candidate

        def _static(self, name: str) -> None:
            if name not in STATIC_FILES:
                raise LookupError(name)
            body = (STATIC_DIR / name).read_bytes()
            self._send(HTTPStatus.OK, body, CONTENT_TYPES[Path(name).suffix])

        def _json(self, data: object) -> None:
            self._send(HTTPStatus.OK, json.dumps(data).encode(), "application/json")

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _video(self, reel_id: str) -> None:
            video = find_video(videos, reel_id)
            if video is None:
                raise LookupError(reel_id)
            size = video.stat().st_size
            try:
                byte_range = parse_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            start, end = byte_range or (0, size - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT if byte_range else HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if byte_range:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self._stream(video, start, end)

        def _stream(self, video: Path, start: int, end: int) -> None:
            remaining = end - start + 1
            with video.open("rb") as handle:
                handle.seek(start)
                while remaining > 0:
                    chunk = handle.read(min(STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    return ViewerHandler


def serve(
    outputs: Path,
    videos: Path | None,
    groups: Mapping[str, np.ndarray],
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
) -> None:
    """Run the viewer until Ctrl+C."""
    if not list_reels(outputs):
        raise FileNotFoundError(f"No scan results in {outputs}. Run `tribe scan` first.")
    mesh_payload()  # fetch the brain surface before the first page load
    try:
        server = ThreadingHTTPServer((HOST, port), make_handler(outputs, videos, groups))
    except OSError as exc:
        raise RuntimeError(f"Port {port} is busy; try --port {port + 1}") from exc
    url = f"http://{HOST}:{port}/"
    print(f"Brain viewer running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(BROWSER_OPEN_DELAY_S, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped.")
    finally:
        server.server_close()


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _words(reel_dir: Path) -> list[dict]:
    words = read_words(reel_dir).dropna(subset=["text", "start"])
    durations = (
        words["duration"].fillna(DEFAULT_WORD_SECONDS)
        if "duration" in words.columns
        else [DEFAULT_WORD_SECONDS] * len(words)
    )
    return [
        {"text": str(text).strip(), "start": round(float(start), 3),
         "end": round(float(start) + float(duration), 3)}
        for text, start, duration in zip(words["text"], words["start"], durations)
    ]
