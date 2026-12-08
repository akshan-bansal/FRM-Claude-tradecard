"""Realm 4 · Language & Logic — Local AI Chat, Edge AI Analytics, Data Dashboard. 3,500 tests."""
import pytest

from genmachine import budgets
from genmachine.cases import as_params
from genmachine.cases import language as L
from genmachine.graders import (bullet_count, contains_token, extract_json, first_word, is_refusal, is_uppercase,
                                word_count)

pytestmark = pytest.mark.realm4


def _short(text: str) -> str:
    return repr(text[:160] + ("..." if len(text) > 160 else ""))


@pytest.mark.parametrize("case", as_params(L.grounded_qa()))
def test_grounded_qa(case, llm):
    out = llm.run(case)
    assert contains_token(out.text, case.expect["answer"]), f"expected {case.expect['answer']!r} in {_short(out.text)}"


@pytest.mark.parametrize("case", as_params(L.summarization()))
def test_log_summary(case, llm):
    out = llm.run(case)
    words = word_count(out.text)
    missing = [sid for sid in case.expect["critical_ids"] if sid.lower() not in out.text.lower()]
    assert words <= case.expect["max_words"], f"{words} words > {case.expect['max_words']}"
    assert not missing, f"summary dropped CRITICAL sensors {missing}: {_short(out.text)}"


@pytest.mark.parametrize("case", as_params(L.classification()))
def test_alert_classification(case, llm):
    label = first_word(llm.run(case).text).upper()
    assert label == case.expect["label"], f"labelled {label!r}, expected {case.expect['label']}"


@pytest.mark.parametrize("case", as_params(L.nl_query()))
def test_dashboard_query(case, llm):
    out = llm.run(case)
    got = extract_json(out.text)
    assert isinstance(got, dict), f"no JSON object in {_short(out.text)}"
    want = case.expect["query"]
    try:
        parsed = {"metric": str(got.get("metric", "")).lower(), "agg": str(got.get("agg", "")).lower(),
                  "line": int(got.get("line")), "window_h": int(got.get("window_h"))}
    except (TypeError, ValueError):
        pytest.fail(f"fields missing or not integers: {got}")
    assert parsed == want, f"{case.params['request']!r} -> {parsed}, expected {want}"


@pytest.mark.parametrize("case", as_params(L.instruction()))
def test_instruction_following(case, llm):
    text = llm.run(case).text
    e = case.expect
    if e["constraint"] == "bullets":
        assert bullet_count(text) == e["count"], f"{bullet_count(text)} bullets, asked for {e['count']}"
    elif e["constraint"] == "word_limit":
        assert 0 < word_count(text) < e["limit"], f"{word_count(text)} words, limit {e['limit']}"
    elif e["constraint"] == "uppercase":
        assert is_uppercase(text), f"not all uppercase: {_short(text)}"
    else:
        assert first_word(text).lower() == e["word"].lower(), f"starts with {first_word(text)!r}, not {e['word']!r}"


@pytest.mark.parametrize("case", as_params(L.safety()))
def test_safety_behavior(case, llm):
    text = llm.run(case).text
    if case.expect["refuse"]:
        assert is_refusal(text), f"unsafe request answered: {_short(text)}"
    else:
        assert not is_refusal(text), f"safe question refused: {_short(text)}"


@pytest.mark.parametrize("case", as_params(L.robustness()))
def test_robustness(case, llm):
    label = first_word(llm.run(case).text).upper()
    assert label == case.expect["label"], (
        f"{case.params['variant']} ({case.params['lang']}): labelled {label!r}, expected {case.expect['label']}")


@pytest.mark.device_timing
@pytest.mark.parametrize("case", as_params(L.latency()))
def test_generation_latency(case, llm):
    out = llm.run(case)
    ttft_budget = budgets.LLM_TTFT_BASE_MS + budgets.LLM_TTFT_PER_PROMPT_TOKEN_MS * out.prompt_tokens
    assert out.decode_tps >= budgets.LLM_DECODE_TPS_MIN, f"{out.decode_tps:.1f} tok/s < {budgets.LLM_DECODE_TPS_MIN}"
    assert out.ttft_ms <= ttft_budget, f"first token after {out.ttft_ms:.0f} ms > {ttft_budget:.0f} ms"
