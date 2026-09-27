import base64
import threading
from http.server import ThreadingHTTPServer

import httpx
import numpy as np
import pandas as pd
import pytest

from tribe_engine.regions import GROUP_MEANINGS, N_VERTICES
from tribe_engine.viewer import (
    CHART_GROUPS,
    STATIC_FILES,
    find_video,
    list_reels,
    make_handler,
    mesh_payload,
    parse_range,
    quantize,
    reel_payload,
)

GROUPS = {name: np.arange(i * 10, i * 10 + 10) for i, name in enumerate(GROUP_MEANINGS)}


def _write_scan(outputs, reel_id: str, n_seconds: int = 6) -> np.ndarray:
    reel_dir = outputs / reel_id
    reel_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    preds = rng.normal(0, 0.2, (n_seconds, N_VERTICES)).astype(np.float32)
    np.savez_compressed(
        reel_dir / "preds.npz", preds=preds, starts=np.arange(float(n_seconds))
    )
    pd.DataFrame(
        {"text": ["Stop", "scrolling"], "start": [0.2, 0.6], "duration": [0.3, 0.4]}
    ).to_csv(reel_dir / "words.csv", index=False)
    (reel_dir / "report.md").write_text("## Summary\nok")
    return preds


def test_quantize_round_trips_within_one_step():
    # Arrange
    preds = np.array([[0.5, -1.0, 0.25], [0.0, 1.0, -0.3]], dtype=np.float32)

    # Act
    encoded, scale = quantize(preds)

    # Assert
    decoded = np.frombuffer(base64.b64decode(encoded), dtype=np.int8) * scale / 127
    np.testing.assert_allclose(decoded, preds.ravel(), atol=scale / 127)


def test_quantize_handles_all_zero_predictions():
    encoded, scale = quantize(np.zeros((2, 3), dtype=np.float32))
    assert scale == 1.0
    assert set(base64.b64decode(encoded)) == {0}


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("bytes=0-", (0, 999)),
        ("bytes=100-199", (100, 199)),
        ("bytes=-100", (900, 999)),
        ("bytes=900-5000", (900, 999)),
        (None, None),
        ("bytes=0-1,5-6", None),
        ("items=0-1", None),
    ],
)
def test_parse_range(header, expected):
    assert parse_range(header, 1000) == expected


def test_parse_range_rejects_start_past_end_of_file():
    with pytest.raises(ValueError):
        parse_range("bytes=1000-", 1000)


def test_find_video_matches_by_reel_id(tmp_path):
    (tmp_path / "Speech Test.MP4").touch()
    assert find_video(tmp_path, "speech-test") == tmp_path / "Speech Test.MP4"
    assert find_video(tmp_path, "other") is None


def test_find_video_tolerates_missing_directory(tmp_path):
    assert find_video(tmp_path / "nope", "x") is None
    assert find_video(None, "x") is None


def test_list_reels_only_returns_scanned_reels(tmp_path):
    _write_scan(tmp_path, "b-reel")
    _write_scan(tmp_path, "a-reel")
    (tmp_path / "not-a-reel").mkdir()
    assert list_reels(tmp_path) == ["a-reel", "b-reel"]


def test_reel_payload_carries_everything_the_page_draws(tmp_path):
    # Arrange
    preds = _write_scan(tmp_path, "reel-a")

    # Act
    payload = reel_payload(tmp_path, "reel-a", GROUPS)

    # Assert
    assert payload["n_seconds"] == 6
    assert payload["starts"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert len(base64.b64decode(payload["preds"])) == 6 * N_VERTICES
    assert [g["id"] for g in payload["groups"]] == list(CHART_GROUPS)
    assert len(payload["overall"]["mean"]) == 6
    assert payload["stats"]["max"] == pytest.approx(float(preds.max()))
    assert payload["words"][1] == {"text": "scrolling", "start": 0.6, "end": 1.0}
    assert payload["report"].startswith("## Summary")
    assert 0 < payload["display_max"] <= payload["scale"]


def test_chart_groups_respect_eight_series_limit():
    assert len(CHART_GROUPS) <= 8
    assert "valuation" not in CHART_GROUPS


@pytest.mark.atlas
def test_mesh_payload_has_both_inflated_hemispheres():
    mesh = mesh_payload()
    for hemi in ("left", "right"):
        coords = np.frombuffer(base64.b64decode(mesh[hemi]["coords"]), dtype="<f4")
        faces = np.frombuffer(base64.b64decode(mesh[hemi]["faces"]), dtype="<u4")
        assert coords.size == 10242 * 3
        assert faces.max() < 10242


@pytest.fixture
def server(tmp_path):
    outputs, videos = tmp_path / "outputs", tmp_path / "videos"
    _write_scan(outputs, "reel-a")
    videos.mkdir()
    (videos / "reel-a.mp4").write_bytes(bytes(range(256)) * 4)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(outputs, videos, GROUPS))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    with httpx.Client(base_url=f"http://127.0.0.1:{httpd.server_port}") as client:
        yield client
    httpd.shutdown()
    httpd.server_close()


def test_server_lists_reels_with_video_availability(server):
    assert server.get("/api/reels").json() == [{"id": "reel-a", "has_video": True}]


def test_server_returns_reel_payload(server):
    body = server.get("/api/reel/reel-a").json()
    assert body["id"] == "reel-a"


def test_server_streams_video_byte_ranges_for_seeking(server):
    response = server.get("/video/reel-a", headers={"Range": "bytes=10-19"})
    assert response.status_code == 206
    assert response.content == bytes(range(10, 20))
    assert response.headers["Content-Range"] == "bytes 10-19/1024"


def test_server_rejects_unsatisfiable_ranges(server):
    assert server.get("/video/reel-a", headers={"Range": "bytes=5000-"}).status_code == 416


@pytest.mark.parametrize(
    "path",
    ["/api/reel/unknown", "/api/reel/..%2F..%2Fetc", "/video/nope", "/static/../viewer.py", "/nothing"],
)
def test_server_returns_404_for_unknown_or_unsafe_paths(server, path):
    assert server.get(path).status_code == 404


@pytest.mark.parametrize("name", sorted(STATIC_FILES))
def test_server_serves_every_static_file(server, name):
    response = server.get("/" if name == "index.html" else f"/static/{name}")
    assert response.status_code == 200
    assert response.content
