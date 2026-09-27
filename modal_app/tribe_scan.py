"""Run Meta's TRIBE v2 on a Modal GPU for a batch of reels.

    uv run modal run modal_app/tribe_scan.py --reels reels/ --out outputs

Reels in a batch run one after another in a single A10G container. TRIBE
reloads its feature extractors for every reel, so batching saves little
(measured: ~16 GPU-seconds per second of video either way).
Outputs per reel: preds.npz (seconds x 20,484 vertices + segment starts),
words.csv (whisperx word timings) and meta.json (timings for cost tracking).
"""

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "tribe-scan"
TRIBE_REPO = "https://github.com/facebookresearch/tribev2.git"
TRIBE_COMMIT = "af58661791a351a448a489042a28f6c37e1c14b7"
# tribev2 leaves transformers unpinned; uv then picks huggingface-hub 2.x and
# backtracks transformers to 4.12.2 (needs a Rust build). 5.3.0 matches the
# March 2026 stack that the pinned neuralset==0.0.2 was released against.
TRANSFORMERS_VERSION = "5.3.0"
GPU = os.environ.get("TRIBE_GPU", "A10G")
# Modal list prices (USD/second), only used to print the batch cost.
GPU_PRICE_PER_SECOND = {
    "A10G": 0.000306,
    "L4": 0.000222,
    "A100-40GB": 0.000583,
    "A100-80GB": 0.000694,
}
TIMEOUT_S = 60 * 60
SCALEDOWN_S = 120
# Modal's base image already has /cache, and volumes need an empty mount path.
CACHE_DIR = "/vol/cache"
IO_DIR = "/vol/io"
SHIM_DIR = "/opt/shims"
WHISPERX_BIN = "/root/.local/bin/whisperx"  # where `uv tool install` puts it

cache_volume = modal.Volume.from_name("tribe-cache", create_if_missing=True)
io_volume = modal.Volume.from_name("tribe-io", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git")
    .pip_install("uv")
    # TRIBE shells out to `uvx whisperx`; installing the tool here bakes it into
    # the image instead of re-resolving it on every scan.
    .run_commands("uv tool install whisperx")
    .uv_pip_install(
        f"tribev2 @ git+{TRIBE_REPO}@{TRIBE_COMMIT}",
        f"transformers=={TRANSFORMERS_VERSION}",
    )
    .add_local_file(Path(__file__).parent / "uvx_shim.sh", f"{SHIM_DIR}/uvx", copy=True)
    .run_commands(f"chmod +x {SHIM_DIR}/uvx", f"test -x {WHISPERX_BIN}")
)

# Model caches live on the cache volume. They are set at container start, not
# as image env vars: Modal's image builder writes into $XDG_CACHE_HOME, which
# would leave the mount path non-empty and the volume would refuse to mount.
CACHE_ENV = {
    "HF_HOME": f"{CACHE_DIR}/hf",
    "TORCH_HOME": f"{CACHE_DIR}/torch",
}

app = modal.App(APP_NAME, image=image)


@app.cls(
    gpu=GPU,
    volumes={CACHE_DIR: cache_volume, IO_DIR: io_volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=TIMEOUT_S,
    max_containers=1,
    scaledown_window=SCALEDOWN_S,
)
class TribeScanner:
    @modal.enter()
    def load(self) -> None:
        os.environ.update(CACHE_ENV)  # before any Hugging Face / torch import
        os.environ["PATH"] = f"{SHIM_DIR}:{os.environ['PATH']}"  # uvx -> shim
        from tribev2 import TribeModel

        started = time.monotonic()
        self.model = TribeModel.from_pretrained(
            "facebook/tribev2", cache_folder=f"{CACHE_DIR}/features"
        )
        self.load_seconds = time.monotonic() - started
        cache_volume.commit()

    @modal.method()
    def scan(self, video_name: str) -> dict:
        import numpy as np

        io_volume.reload()
        reel_id = Path(video_name).stem
        video = Path(IO_DIR) / "reels" / video_name
        started = time.monotonic()

        events = self.model.get_events_dataframe(video_path=str(video))
        preds, segments = self.model.predict(events=events, verbose=False)

        out_dir = Path(IO_DIR) / "outputs" / reel_id
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "preds.npz",
            preds=preds.astype(np.float32),
            starts=np.array([segment.start for segment in segments], dtype=float),
        )
        words = events.loc[events["type"] == "Word", ["text", "start", "duration"]]
        words.to_csv(out_dir / "words.csv", index=False)
        meta = {
            "reel_id": reel_id,
            "n_seconds": int(preds.shape[0]),
            "n_vertices": int(preds.shape[1]),
            "n_words": int(len(words)),
            "scan_seconds": round(time.monotonic() - started, 1),
            "load_seconds": round(self.load_seconds, 1),
            "gpu": GPU,
            "tribe_commit": TRIBE_COMMIT,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        io_volume.commit()
        cache_volume.commit()
        return meta


@app.local_entrypoint()
def main(reels: str, out: str = "outputs") -> None:
    from tribe_engine.media import find_videos, reel_id_from_path

    videos = find_videos(Path(reels))
    if not videos:
        raise SystemExit(f"No videos found in {reels}")
    names = [f"{reel_id_from_path(video)}{video.suffix.lower()}" for video in videos]
    ids = [Path(name).stem for name in names]
    if len(set(ids)) != len(ids):
        raise SystemExit("Two videos map to the same reel id; rename one of them")

    with io_volume.batch_upload(force=True) as batch:
        for video, name in zip(videos, names):
            batch.put_file(str(video), f"/reels/{name}")
    print(f"Uploaded {len(names)} reels. Scanning on {GPU}; first run downloads models.")

    results = list(TribeScanner().scan.map(names, return_exceptions=True))
    scan_seconds, load_seconds = 0.0, 0.0
    for name, result in zip(names, results):
        if isinstance(result, Exception):
            print(f"FAILED {name}: {result!r}")
            continue
        _download(result["reel_id"], Path(out))
        scan_seconds += result["scan_seconds"]
        load_seconds = max(load_seconds, result["load_seconds"])
        print(f"ok {result['reel_id']}: {result['n_seconds']}s predicted, "
              f"{result['scan_seconds']:.0f}s on GPU")
    _print_cost(scan_seconds, load_seconds)


def _download(reel_id: str, out_root: Path) -> None:
    target = out_root / reel_id
    target.mkdir(parents=True, exist_ok=True)
    for entry in io_volume.listdir(f"/outputs/{reel_id}"):
        with open(target / Path(entry.path).name, "wb") as handle:
            for chunk in io_volume.read_file(entry.path):
                handle.write(chunk)


def _print_cost(scan_seconds: float, load_seconds: float) -> None:
    total = scan_seconds + load_seconds
    price = GPU_PRICE_PER_SECOND.get(GPU)
    cost = f" = ~${total * price:.2f} GPU (+ small CPU/RAM charge)" if price else ""
    print(f"GPU time ~{total:.0f}s (load {load_seconds:.0f}s + scans "
          f"{scan_seconds:.0f}s){cost}. Exact bill: modal.com/usage")
