"""Turn brain-response numbers into a plain-English editing report via local Qwen."""

import re
from collections.abc import Mapping

import httpx
import numpy as np
import pandas as pd

from tribe_engine.regions import GROUP_MEANINGS

DEFAULT_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
REQUEST_TIMEOUT_S = 600.0
TEMPERATURE = 0.2
MAX_Z_SCORES_SHOWN = 12
MAX_REPORT_WORDS = 350

LIMITATIONS = (
    "\n\n---\n_Limitations: TRIBE v2 predicts an average lab viewer's cortical "
    "fMRI response, not a real person scrolling a feed. Region meanings are "
    "coarse and cannot identify emotions. Nothing here predicts reach unless "
    "`tribe calibrate` has shown a signal on your own reels._"
)

# Interpretive words local models reach for despite instructions; each one
# implies a feeling or outcome that predicted cortical activity cannot show.
BANNED_TERMS = (
    "engagement", "engaging", "engaged", "excitement", "excites", "emotional",
    "emotion", "feelings", "momentum", "underperforms", "climax", "dopamine",
    "viral", "addictive", "retention", "left brain", "right brain",
)
# Library comparisons are worded in code because local models misread z-score
# signs. peak_time is left out: its sign means earlier/later, not more/less.
STAT_LABELS = {
    "mean": "average activity",
    "peak": "peak activity",
    "hook_mean": "activity in the first 5 s",
    "slope": "trend across the reel",
    "late_vs_early": "end compared with start",
}
NOTABLE_Z = 1.0

_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_BANNED_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(term) for term in BANNED_TERMS) + r")\b",
    flags=re.IGNORECASE,
)


def words_by_second(words: pd.DataFrame) -> dict[int, str]:
    """Group transcript words by the whole second they start in."""
    buckets: dict[int, list[str]] = {}
    spoken = words.dropna(subset=["text", "start"])
    for text, start in zip(spoken["text"], spoken["start"]):
        buckets.setdefault(int(np.floor(float(start))), []).append(str(text).strip())
    return {second: " ".join(tokens) for second, tokens in sorted(buckets.items())}


def build_messages(
    reel_id: str,
    timeseries: pd.DataFrame,
    summary: Mapping[str, float],
    z_scores: Mapping[str, float] | None,
    words: pd.DataFrame,
) -> list[dict[str, str]]:
    """Chat messages for the report model: strict system rules + reel data."""
    return [
        {"role": "system", "content": _system_prompt()},
        {
            "role": "user",
            "content": "\n\n".join(
                [
                    f"Reel: {reel_id}",
                    _timeline_table(timeseries, words_by_second(words)),
                    _summary_lines(summary),
                    _z_score_lines(z_scores),
                ]
            ),
        },
    ]


def library_comparison(z_scores: Mapping[str, float] | None) -> str:
    """Deterministic 'Compared to your other reels' markdown section."""
    header = "\n\n## Compared to your other reels\n"
    if not z_scores:
        return header + "Not available yet: analyse at least 5 other reels first."
    lines = _comparison_lines(z_scores)
    if not lines:
        return header + "Every feature is within one standard deviation of your usual reels."
    return header + "\n".join(lines)


def generate_report(
    messages: list[dict[str, str]],
    client: httpx.Client,
    model: str,
    appendix: str = "",
) -> str:
    """Call Ollama's chat API; return model text + appendix + fixed limitations."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": TEMPERATURE},
    }
    try:
        response = client.post("/api/chat", json=payload, timeout=REQUEST_TIMEOUT_S)
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {client.base_url}. Start it with `ollama serve`."
        ) from exc
    except httpx.TimeoutException as exc:
        raise RuntimeError(
            f"Ollama timed out after {REQUEST_TIMEOUT_S:.0f}s; is the model loaded?"
        ) from exc
    if response.status_code != 200:
        raise RuntimeError(f"Ollama returned {response.status_code}: {response.text}")
    try:
        raw = response.json()["message"]["content"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Unexpected response from Ollama: {response.text[:200]}") from exc
    content = _THINK_BLOCK.sub("", raw).strip()
    return content + appendix + _caution(content) + LIMITATIONS


def _caution(content: str) -> str:
    found = sorted({match.lower() for match in _BANNED_PATTERN.findall(content)})
    if not found:
        return ""
    return (
        f"\n\n> Caution: the model used interpretive words ({', '.join(found)}). "
        "Read those lines as 'higher or lower predicted activity' only."
    )


def _system_prompt() -> str:
    meanings = "\n".join(f"- {group}: {text}" for group, text in GROUP_MEANINGS.items())
    return f"""You turn predicted brain-response data for a short video into a \
plain-English editing report for a content creator.

The data comes from Meta's TRIBE v2 model: predicted activity of an average \
viewer, one row per second, averaged over these brain-area groups. Use only \
these meanings:
{meanings}

Timeline values are within-reel z-scores: 0 is that group's average for this \
reel, +1 is clearly above it, -1 clearly below it.

Rules:
- Tie every observation to specific seconds and to the words spoken then.
- Comparison lines against the creator's other reels are already worded \
("higher/lower than usual"); reuse that wording exactly, never flip it.
- Do not claim emotions, feelings, dopamine, addiction or "left/right brain" \
traits. Do not predict views, reach, or whether the reel will go viral.
- Say "predicted activity" and "higher/lower than usual". Never use these \
words: {", ".join(BANNED_TERMS)}.
- Suggest at most 3 concrete edits (hook, pacing, visuals, voiceover, on-screen \
text), each tied to a second range.
- Output markdown with sections: Summary, Timeline, Suggested edits. A \
comparison section is added separately, so do not write one. Stay under \
{MAX_REPORT_WORDS} words."""


def _timeline_table(timeseries: pd.DataFrame, spoken: Mapping[int, str]) -> str:
    std = timeseries.std(ddof=0).replace(0, np.nan)
    z = ((timeseries - timeseries.mean()) / std).fillna(0.0)
    header = "| s | " + " | ".join(z.columns) + " | words |"
    divider = "|" + "---|" * (len(z.columns) + 2)
    rows = [
        f"| {int(second)} | "
        + " | ".join(f"{value:+.1f}" for value in row)
        + f" | {spoken.get(int(second), '')} |"
        for second, row in zip(z.index, z.to_numpy())
    ]
    return "Per-second activity (within-reel z-scores):\n" + "\n".join(
        [header, divider, *rows]
    )


def _summary_lines(summary: Mapping[str, float]) -> str:
    lines = [f"- {key} = {value:.4f}" for key, value in summary.items()]
    return "Whole-reel features (raw):\n" + "\n".join(lines)


def _z_score_lines(z_scores: Mapping[str, float] | None) -> str:
    if not z_scores:
        return "Compared with the creator's other reels: not available yet."
    lines = _comparison_lines(z_scores) or ["- nothing stands out from usual"]
    return "Compared with the creator's other reels:\n" + "\n".join(lines)


def _comparison_lines(z_scores: Mapping[str, float]) -> list[str]:
    notable = []
    for key, value in z_scores.items():
        group, _, stat = key.partition("__")
        if stat not in STAT_LABELS or not np.isfinite(value) or abs(value) < NOTABLE_Z:
            continue
        direction = "higher than usual" if value > 0 else "lower than usual"
        line = f"- {group}: {STAT_LABELS[stat]} {direction} (z {value:+.1f})"
        notable.append((abs(value), line))
    notable.sort(key=lambda item: -item[0])
    return [line for _, line in notable[:MAX_Z_SCORES_SHOWN]]
