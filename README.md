# tribe-engine

See how an average viewer's brain is predicted to respond to a reel, second by
second, before you post it.

[![tribe view playing a split-screen reel next to its predicted brain activity](docs/media/viewer-demo.gif)](docs/media/alfred-vs-siri-brain.mp4)

<sub>`tribe view` on one of our reels. The video plays on the left, and the
predicted cortex lights up beside it: red is above that spot's baseline, blue
is below. Click the GIF for the full 70 s video with sound.</sub>

tribe-engine runs Meta's [TRIBE v2](https://github.com/facebookresearch/tribev2)
on a rented [Modal](https://modal.com) GPU, groups the predicted cortex into
brain areas (visual, faces, hearing, language, attention and more), writes a
plain-English report with a local Qwen model, and plays every reel next to its
predicted brain in a local viewer. A 70 s reel costs about $0.40.

> **Read first.** TRIBE v2 predicts cortical fMRI for an average lab viewer
> passively watching. It is not validated against social media reach. Use
> `tribe calibrate` on your own posted reels before letting brain scores
> influence what you post. TRIBE v2 is licensed **CC-BY-NC-4.0**:
> non-commercial use only, unless you get a license from Meta.

## How it works

```mermaid
flowchart LR
    A["Reel (.mp4)"] --> B["tribe prep<br/>re-encode, optional trim"]
    B --> C["tribe scan<br/>TRIBE v2 on a Modal A10G"]
    C --> D["preds.npz<br/>20,484 cortex points × seconds"]
    D --> E["tribe analyze<br/>9 brain areas, per-reel features"]
    D --> V["tribe view<br/>video + live brain"]
    E --> R["tribe report<br/>plain English via local Qwen"]
    E --> K["tribe calibrate<br/>vs your Instagram metrics"]
```

TRIBE v2 predicts one brain frame per second of video, already shifted for
the ~5 s blood-flow lag, so activity lines up with what is on screen.

## Example: two split-screen reels

Both reels use the same format: another voice assistant on top (Siri in one,
Clicky in the other) and Alfred underneath doing the same tasks.

| 0:12, "Exactly. Open Spotify." | 0:57, "open WhatsApp for me" (third try) |
|---|---|
| ![Predicted activity well above baseline across most of the cortex](docs/media/brain-high.png) | ![Predicted activity below baseline over the hearing and language areas](docs/media/brain-low.png) |

Numbers are the mean predicted activity across the eight charted brain areas
(relative units; 0 is that area's baseline).

| | Siri vs Alfred (70 s) | Clicky vs Alfred (84 s) |
|---|---|---|
| Alfred's first win | about 10 s in | after 33 s of the other assistant |
| Strongest 5 s | 18–22 s, **+0.161** | 15–19 s, +0.086 |
| Quietest 5 s | 55–59 s, −0.075 (repeated "open WhatsApp") | 75–79 s, −0.046 (typing in WhatsApp) |
| First half → second half | +0.086 → −0.028 | +0.046 → −0.001 |
| GPU time and cost | 1,199 s, $0.37 | 1,429 s, $0.44 |

What we took from it: getting to the win early produced the strongest stretch
in either reel (close to double the other one's best), and both reels hit
their low point at the same step, so that step is the first thing to cut.
None of this says how the reels will perform until `tribe calibrate` finds a
signal on real metrics. Also worth knowing: the Qwen report misread the
overall shape of both reels, so check it against the charts.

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
4. **Local report model.** Install [Ollama](https://ollama.com) and pull the
   report model (about 18 GB):
   ```bash
   ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M
   ```

## Everyday workflow

```bash
uv run tribe estimate raw/                      # cost before spending anything
uv run tribe prep raw/ --out reels/             # re-encode; add --max-seconds 20 for hook A/B
uv run tribe scan reels/                        # Modal GPU; prints real GPU time and cost
uv run tribe analyze                            # brain areas -> outputs/features.csv
uv run tribe report <reel-id>                   # plain-English report -> outputs/<id>/report.md
uv run tribe view                               # watch each reel next to its brain
uv run tribe calibrate data/metrics.csv         # does any of this track your real results?
```

The first `scan` builds the container image (about 2 minutes) and caches the
model weights in a Modal volume. After that, each reel takes about 16–17
seconds of GPU time per second of video: a 20 s reel takes about 5–6 minutes,
a 70 s reel about 20. Reels in a batch run one after another. Batching barely
saves time, because TRIBE reloads its feature models for every reel.

`scan` runs detached, so a dropped Wi-Fi connection does not stop reels that
are already on the GPU. If the local command dies, finished reels are still on
the Modal volume:

```bash
uv run modal volume get tribe-io /outputs/<reel-id> outputs/
```

### Hook A/B testing before posting

Export 2–3 versions of the same reel that differ only in the opening, then:

```bash
uv run tribe prep variants/ --out reels/ --max-seconds 20
uv run tribe scan reels/ && uv run tribe analyze
uv run tribe report <variant-id>
```

Compare only variants of the same reel. Clips shorter than about 15 s give
weak, blurry predictions.

## Live brain viewer

```bash
uv run tribe view                                  # outputs/ + reels/, opens http://127.0.0.1:8080/
uv run tribe view --outputs outputs --videos reels --port 8081 --no-open
```

Each reel gets a panel: the video on the left, and beside it the predicted
cortex (left and right hemisphere, outer and inner views) coloured frame by
frame as the video plays. Red means predicted activity above that brain spot's
baseline, blue below, and grey is under the "Show activity above" threshold.
Under the brain: overall activity (mean ± 1 SD) and eight brain-area lines
with a playhead. Hover for exact values, click a chart to jump there. Pick a
second reel in "Compare with" and tick "Sync playback" to watch two hooks side
by side. The Qwen report and a per-second data table sit at the bottom.

Things to keep in mind while watching:

- TRIBE predicts once per second; the viewer blends neighbouring seconds so
  the colours move smoothly, but nothing finer than 1 s is real.
- Colours are scaled per reel (99th percentile), so compare the *shape* of two
  reels, not how red each one looks. Use the region lines or `features.csv` for
  numbers.
- The server only listens on 127.0.0.1; nothing is uploaded.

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

Measured on an A10G in September 2026:

| Reel | GPU time | GPU cost |
|---|---|---|
| 16–24 s test clips | 243–397 s | $0.07–0.12 |
| 70 s (Siri vs Alfred) | 1,199 s | $0.37 |
| 84 s (Clicky vs Alfred) | 1,429 s | $0.44 |

That is about $0.005 per second of video for the GPU. With CPU and RAM,
`tribe estimate` uses $0.0067 per second all-in:

| Reel length | Per reel | Reels per $30 |
|---|---|---|
| 20 s (hook variant) | ~$0.13 | ~220 |
| 30 s | ~$0.20 | ~150 |
| 60 s | ~$0.40 | ~75 |

`tribe scan` prints the measured GPU time for each batch. The exact bill,
including CPU and RAM, is at <https://modal.com/usage>.

## Known risks

- **GPU memory.** The A10G (24 GB) handles reels up to at least 84 s. If a
  longer reel runs out of memory, switch GPU:
  `TRIBE_GPU=A100-40GB uv run tribe scan reels/`.
- **English only.** TRIBE hard-codes English for whisperx transcription.
  Hindi or Hinglish voiceovers will be transcribed badly, so language features
  for those reels are unreliable.
- **whisperx is unpinned.** It is installed into the image with
  `uv tool install whisperx`. Pin a version there if a future release breaks.
- **Report wording.** The 30B Qwen model sometimes uses interpretive words
  ("engagement", "momentum"), and it can misread a reel's overall shape. The
  report flags the words with a *Caution* line. The "Compared to your other
  reels" section is written by code, not the model, so its directions are
  always right. Check the rest against the viewer's charts.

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
docs/media/                 README demo (GIF, full video, brain stills)
tests/                      uv run pytest
```
