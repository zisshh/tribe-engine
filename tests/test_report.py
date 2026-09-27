import json

import httpx
import numpy as np
import pandas as pd
import pytest

from tribe_engine.regions import GROUP_MEANINGS
from tribe_engine.report import (
    BANNED_TERMS,
    LIMITATIONS,
    build_messages,
    generate_report,
    library_comparison,
    words_by_second,
)


@pytest.fixture
def timeseries() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {group: rng.normal(size=6) for group in GROUP_MEANINGS},
        index=np.arange(6.0),
    )


@pytest.fixture
def words() -> pd.DataFrame:
    return pd.DataFrame(
        {"text": ["Stop", "scrolling", "now"], "start": [0.2, 0.7, 2.1]}
    )


def test_words_by_second_buckets_words_by_start_time(words):
    assert words_by_second(words) == {0: "Stop scrolling", 2: "now"}


def test_words_by_second_handles_silent_reels():
    assert words_by_second(pd.DataFrame(columns=["text", "start"])) == {}


def test_messages_include_every_group_meaning_and_transcript(timeseries, words):
    # Act
    messages = build_messages("reel1", timeseries, {"visual__mean": 0.1}, None, words)

    # Assert
    system, user = messages[0]["content"], messages[1]["content"]
    for meaning in GROUP_MEANINGS.values():
        assert meaning in system
    assert "Stop scrolling" in user
    assert "reel1" in user


def test_messages_forbid_emotion_and_virality_claims(timeseries, words):
    system = build_messages("r", timeseries, {}, None, words)[0]["content"]
    assert "Do not claim emotions" in system
    assert "viral" in system


def test_messages_name_the_banned_interpretive_words(timeseries, words):
    system = build_messages("r", timeseries, {}, None, words)[0]["content"]
    for term in BANNED_TERMS:
        assert term in system


def test_comparison_hides_peak_time_because_models_misread_its_sign(timeseries, words):
    z = {"visual__peak_time": -2.7, "visual__mean": 1.0}
    user = build_messages("r", timeseries, {}, z, words)[1]["content"]
    assert "peak_time" not in user.split("Compared with")[1]
    assert "visual: average activity" in user


def test_messages_word_library_comparison_so_signs_cannot_be_misread(
    timeseries, words
):
    z = {"visual__mean": 1.7, "auditory__peak": -1.2}
    user = build_messages("r", timeseries, {}, z, words)[1]["content"]
    assert "visual: average activity higher than usual (z +1.7)" in user
    assert "auditory: peak activity lower than usual (z -1.2)" in user


def test_library_comparison_lists_only_notable_differences():
    text = library_comparison({"visual__mean": 1.5, "language__peak": 0.4})
    assert "## Compared to your other reels" in text
    assert "visual: average activity higher than usual" in text
    assert "language" not in text


def test_library_comparison_explains_when_library_is_too_small():
    assert "at least 5" in library_comparison(None)


def test_library_comparison_says_when_nothing_stands_out():
    assert "within one standard deviation" in library_comparison({"visual__mean": 0.2})


def _client(handler) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://ollama.test"
    )


def test_generate_report_returns_model_text_plus_limitations():
    # Arrange
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "## Report\nok"}})

    # Act
    text = generate_report([{"role": "user", "content": "hi"}], _client(handler), "m")

    # Assert
    assert text.startswith("## Report")
    assert text.endswith(LIMITATIONS)
    assert captured["body"]["model"] == "m"
    assert captured["body"]["stream"] is False


def test_generate_report_flags_banned_words_that_slip_through():
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"message": {"content": "Strong Engagement at s2, emotional peak."}}
        return httpx.Response(200, json=body)

    text = generate_report([], _client(handler), "m")

    assert "Caution" in text
    assert "engagement" in text.split("Caution")[1]
    assert "emotional" in text.split("Caution")[1]


def test_generate_report_inserts_appendix_before_limitations():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "Body"}})

    text = generate_report([], _client(handler), "m", appendix="\n\nAPPENDIX")

    assert text.index("Body") < text.index("APPENDIX") < text.index("Limitations")


def test_generate_report_adds_no_caution_for_clean_text():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "Visual rises at s2."}})

    assert "Caution" not in generate_report([], _client(handler), "m")


def test_generate_report_explains_when_ollama_is_down():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(RuntimeError, match="ollama serve"):
        generate_report([], _client(handler), "m")


def test_generate_report_surfaces_http_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(RuntimeError, match="model not found"):
        generate_report([], _client(handler), "m")


def test_comparison_ignores_missing_values():
    assert "nan" not in library_comparison({"visual__hook_mean": float("nan")})


def test_words_by_second_skips_blank_words():
    words = pd.DataFrame({"text": ["Hi", None], "start": [0.1, 0.5]})
    assert words_by_second(words) == {0: "Hi"}


def test_generate_report_turns_timeouts_into_readable_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(RuntimeError, match="timed out"):
        generate_report([], _client(handler), "m")


def test_generate_report_rejects_malformed_responses():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(RuntimeError, match="Unexpected response"):
        generate_report([], _client(handler), "m")
