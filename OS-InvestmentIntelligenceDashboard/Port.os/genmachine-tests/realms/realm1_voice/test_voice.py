"""Realm 1 · Voice & Audio — Voice Assistant. 500 tests."""
import time

import pytest

from genmachine import budgets
from genmachine.cases import as_params
from genmachine.cases import voice as V
from genmachine.graders import wer

pytestmark = pytest.mark.realm1


@pytest.mark.parametrize("case", as_params(V.wake_positive()))
def test_wake_word_detected(case, voice):
    result = voice.wake(case)
    p = case.params
    hit = result["detected"] and result["score"] >= budgets.WAKE_SCORE_MIN
    if not hit and not case.expect["must_detect"]:
        pytest.xfail(f"best-effort tier: {p['snr_db']} dB SNR at {p['distance_m']} m")
    assert hit, f"missed '{p['phrase']}' from {p['speaker']} (score {result['score']:.2f})"


@pytest.mark.parametrize("case", as_params(V.wake_negative()))
def test_wake_word_rejects_near_miss(case, voice):
    result = voice.wake(case)
    assert not result["detected"], f"false wake on '{case.params['phrase']}' (score {result['score']:.2f})"


@pytest.mark.parametrize("case", as_params(V.transcription()))
def test_command_transcription(case, voice):
    heard = voice.transcribe(case)
    error = wer(case.params["text"], heard)
    assert error <= case.expect["wer_max"], (
        f"WER {error:.2f} > {case.expect['wer_max']} in {case.params['noise']}: heard {heard!r}")


@pytest.mark.parametrize("case", as_params(V.intent_routing()))
def test_intent_routing(case, voice, logic):
    heard = voice.transcribe(case)
    routed = logic.call("route_intent", text=heard)
    assert routed["intent"] == case.expect["intent"], f"{heard!r} routed to {routed['intent']}"


@pytest.mark.parametrize("case", as_params(V.tts()))
def test_tts_output(case, voice):
    audio = voice.synthesize(case.params["text"], case.params["voice"])
    assert audio["sample_rate"] in (16000, 22050, 24000), f"unexpected sample rate {audio['sample_rate']}"
    duration = audio["samples"] / audio["sample_rate"]
    expected = len(case.params["text"]) / case.expect["chars_per_sec"]
    lo, hi = budgets.TTS_DURATION_TOLERANCE
    assert lo * expected <= duration <= hi * expected + 0.3, (
        f"{duration:.2f} s of audio for {len(case.params['text'])} chars (expected about {expected:.2f} s)")


@pytest.mark.device_timing
@pytest.mark.parametrize("case", as_params(V.command_latency()))
def test_command_latency(case, voice, logic):
    start = time.perf_counter()
    heard = voice.transcribe(case)
    reply = logic.call("route_intent", text=heard)["reply"]
    voice.synthesize(reply, case.params["voice"])
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms <= case.expect["budget_ms"], f"{elapsed_ms:.0f} ms > {case.expect['budget_ms']} ms"
