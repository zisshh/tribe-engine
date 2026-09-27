import importlib.util
import re
from pathlib import Path

MODAL_APP = Path(__file__).resolve().parents[1] / "modal_app" / "tribe_scan.py"
MIN_TIMEOUT_S = 30 * 60


def _load_modal_app():
    spec = importlib.util.spec_from_file_location("tribe_scan", MODAL_APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_modal_app_imports_without_gpu_or_network():
    module = _load_modal_app()
    assert module.app.name == "tribe-scan"


def test_modal_app_pins_tribe_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", _load_modal_app().TRIBE_COMMIT)


def test_default_gpu_has_a_price_for_cost_printout():
    module = _load_modal_app()
    assert module.GPU in module.GPU_PRICE_PER_SECOND


def test_timeout_allows_full_length_reels():
    assert _load_modal_app().TIMEOUT_S >= MIN_TIMEOUT_S


def test_transformers_is_pinned_so_resolver_cannot_fall_back_to_2021_release():
    # Unpinned, uv picks huggingface-hub 2.x and backtracks transformers to
    # 4.12.2, whose tokenizers needs a Rust compiler (first-scan failure).
    module = _load_modal_app()
    assert re.fullmatch(r"5\.\d+\.\d+", module.TRANSFORMERS_VERSION)


def test_volumes_mount_on_paths_the_base_image_does_not_use():
    # Modal's base image already has /cache; mounting a volume there fails with
    # "cannot mount volume on non-empty path".
    module = _load_modal_app()
    for path in (module.CACHE_DIR, module.IO_DIR):
        assert path.startswith("/vol/")


def test_cache_env_points_into_cache_volume_and_is_set_at_runtime_not_in_image():
    # Image-level env vars pointing into a mount path make Modal's builder write
    # there, and the volume then refuses to mount on the non-empty directory.
    module = _load_modal_app()
    assert module.CACHE_ENV
    for value in module.CACHE_ENV.values():
        assert value.startswith(module.CACHE_DIR + "/")
    assert ".env(" not in MODAL_APP.read_text()


SHIM = MODAL_APP.parent / "uvx_shim.sh"


def _fake_binary(path: Path, label: str) -> None:
    path.write_text(f'#!/bin/sh\necho "{label} $*"\n')
    path.chmod(0o755)


def _run_shim(tmp_path: Path, *args: str) -> str:
    import subprocess

    _fake_binary(tmp_path / "whisperx", "WHISPERX")
    _fake_binary(tmp_path / "uvx", "UVX")
    env = {
        "PATH": "/usr/bin:/bin",
        "WHISPERX_BIN": str(tmp_path / "whisperx"),
        "REAL_UVX": str(tmp_path / "uvx"),
    }
    result = subprocess.run(
        ["sh", str(SHIM), *args], env=env, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def test_uvx_shim_runs_baked_whisperx_instead_of_resolving_it(tmp_path):
    out = _run_shim(tmp_path, "whisperx", "a.wav", "--model", "large-v3")
    assert out == "WHISPERX a.wav --model large-v3"


def test_uvx_shim_passes_other_tools_to_real_uvx(tmp_path):
    assert _run_shim(tmp_path, "ruff", "check") == "UVX ruff check"


def test_uv_cache_is_not_redirected_onto_the_volume():
    # uv cannot write its cache on a Modal volume ("Operation not permitted").
    assert "XDG_CACHE_HOME" not in _load_modal_app().CACHE_ENV
