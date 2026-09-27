#!/bin/sh
# TRIBE v2 transcribes with `uvx whisperx ...`. The uv in Modal's base image
# re-resolves whisperx at scan time and fails writing its cache, so route that
# call to the whisperx baked into the image; pass anything else to real uvx.
WHISPERX_BIN="${WHISPERX_BIN:-/root/.local/bin/whisperx}"
REAL_UVX="${REAL_UVX:-/usr/local/bin/uvx}"

if [ "$1" = "whisperx" ]; then
    shift
    exec "$WHISPERX_BIN" "$@"
fi
exec "$REAL_UVX" "$@"
