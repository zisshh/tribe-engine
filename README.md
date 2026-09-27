# tribe-engine

Predict how an average viewer's brain responds to a reel with Meta's
[TRIBE v2](https://github.com/facebookresearch/tribev2) (run on a Modal GPU),
then explain it in plain English with a local Qwen model (Ollama).

```
raw reels ─► tribe prep ─► tribe scan (Modal A10G) ─► tribe analyze ─► tribe report (Qwen)
                                                            └────────► tribe calibrate (vs Instagram metrics)
```

> **Read first.** TRIBE v2 predicts cortical fMRI for an average lab viewer
> passively watching. It is not validated against social media reach. Use
> `tribe calibrate` on your own posted reels before letting brain scores
> influence what you post. TRIBE v2 is licensed **CC-BY-NC-4.0**:
> non-commercial use only, unless you get a license from Meta.

## One-time setup (about 15 minutes, plus the wait for LLaMA approval)

1. **LLaMA access.** On Hugging Face, open
   <https://huggingface.co/meta-llama/Llama-3.2-3B> and accept the license
   (approval takes 1–4 hours). Then create a *read* token at
   <https://huggingface.co/settings/tokens>.
2. **Modal account.** Sign up at <https://modal.com> (the Starter plan
   includes $30/month of credit), then run:
   ```bash
   uv run modal setup            # opens the browser once
   ```
3. **Give Modal your HF token.** Run this in your own terminal so the token
   stays out of logs:
   ```bash
   uv run modal secret create huggingface HF_TOKEN=hf_xxx
   ```
4. **Local report model.** Ollama must be running with
   `qwen3:30b-a3b-instruct-2507-q4_K_M` (already installed on this Mac).

## Everyday workflow

```bash
uv run tribe estimate raw/                      # cost before spending anything
uv run tribe prep raw/ --out reels/             # re-encode; add --max-seconds 20 for hook A/B
uv run tribe scan reels/                        # Modal GPU; prints real GPU time and cost
uv run tribe analyze                            # brain areas -> outputs/features.csv
uv run tribe report <reel-id>                   # plain-English report -> outputs/<id>/report.md
uv run tribe calibrate data/metrics.csv         # does any of this track your real results?
```

The first `scan` builds the container image (about 2 minutes) and caches the
model weights in a Modal volume. After that, each reel takes about 16 seconds
of GPU time per second of video: a 20 s reel takes about 5–6 minutes. Reels in
a batch run one after another. Batching barely saves time, because TRIBE
reloads its feature models for every reel.

### Hook A/B testing before posting

Export 2–3 versions of the same reel that differ only in the opening, then:

```bash
uv run tribe prep variants/ --out reels/ --max-seconds 20
uv run tribe scan reels/ && uv run tribe analyze
uv run tribe report <variant-id>
```

Compare only variants of the same reel. Clips shorter than about 15 s give
weak, blurry predictions.

## Calibration (do this before trusting any score)

1. Scan 30–50 reels you have already posted, at full length.
2. Copy `data/metrics_template.csv` to `data/metrics.csv` and fill one row per
   reel from Instagram Insights. `reel_id` is the file name as `tribe prep`
   writes it: lowercase, with dashes.
3. Run `uv run tribe calibrate data/metrics.csv`.

| Verdict | Meaning |
|---|---|
| Too few reels | Fewer than 20 reels have metrics. Keep collecting. |
| No reliable signal | Brain features don't track your results. Don't use them to pick reels. |
| Candidate signal | At least one feature passes the false-discovery check (q ≤ 0.10) with a correlation of at least 0.3 in size. Re-test on your next 20 reels. |

If your follower count changed a lot over the period, use reach per follower
rather than raw views.

## Cost

Measured on an A10G on 25 Sep 2026: 16–24 s test reels took 243–397 s of GPU
time, about 16 GPU-seconds per second of video. That is about $0.005 per
second of video for the GPU, plus CPU and RAM, so the table uses $0.0067 per
second all-in:

| Reel length | Per reel | Reels per $30 |
|---|---|---|
| 20 s (hook variant) | ~$0.13 | ~220 |
| 30 s | ~$0.20 | ~150 |
| 60 s | ~$0.40 | ~75 |

`tribe scan` prints the measured GPU time for each batch. The exact bill,
including CPU and RAM, is at <https://modal.com/usage>.

## Known risks

- **GPU memory.** The A10G (24 GB) was verified to work on 25 Sep 2026 with
  16–24 s reels. If a longer reel runs out of memory, switch GPU:
  `TRIBE_GPU=A100-40GB uv run tribe scan reels/`.
- **English only.** TRIBE hard-codes English for whisperx transcription.
  Hindi or Hinglish voiceovers will be transcribed badly, so language features
  for those reels are unreliable.
- **whisperx is unpinned.** It is installed into the image with
  `uv tool install whisperx`. Pin a version there if a future release breaks.
- **Report wording.** The 30B Qwen model sometimes uses interpretive words
  ("engagement", "momentum"). The report flags these with a *Caution* line.
  The "Compared to your other reels" section is written by code, not the
  model, so its directions are always right.

## Live brain viewer

```
uv run tribe view                                  # outputs/ + reels/, opens http://127.0.0.1:8080/
uv run tribe view --outputs test-run/outputs --videos test-run/videos --port 8081 --no-open
```

Each reel gets a panel: the video on the left, and beside it the predicted
cortex (left/right hemisphere, outer and inner views) coloured frame by frame
as the video plays. Red = predicted activity above that brain spot's
baseline, blue = below, grey = under the "Show activity above" threshold. Under
the brain: overall activity (mean ± 1 SD) and eight brain-area lines with a
playhead, hover for exact values, click a chart to jump there. Pick a second
reel in "Compare with" and tick "Sync playback" to watch two hooks side by
side. The Qwen report and a per-second data table sit at the bottom.

Things to keep in mind while watching:

- TRIBE predicts once per second; the viewer blends neighbouring seconds so
  the colours move smoothly, but nothing finer than 1 s is real.
- Predictions are already shifted ~5 s for blood-flow lag, so activity lines up
  with what is on screen, not 5 s later.
- Colours are scaled per reel (99th percentile), so compare the *shape* of two
  reels, not how red each one looks. Use the region lines or `features.csv` for
  numbers.
- The server only listens on 127.0.0.1 (your Mac); nothing is uploaded.

## Layout

```
modal_app/tribe_scan.py     Modal app: TRIBE v2 on GPU, batch scan, cost printout
src/tribe_engine/
  regions.py                Destrieux atlas -> 9 brain-area groups (fsaverage5)
  features.py               per-second group activity, reel summaries, library z-scores
  report.py                 Qwen prompt, banned-word guard, comparison section
  calibrate.py              Spearman + Benjamini-Hochberg vs your metrics
  media.py                  ffprobe/ffmpeg helpers, cost estimate
  pipeline.py, cli.py       `tribe` command
  viewer.py                 `tribe view`: local server (mesh, reel data, video ranges)
  viewer_static/            page: WebGL brain (brain.js), charts, playback (app.js)
tests/                      uv run pytest
```
