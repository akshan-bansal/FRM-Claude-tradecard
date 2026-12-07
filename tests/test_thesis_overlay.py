"""Phase 6 ThesisOverlay (intel/thesis_overlay.py): advice from open shadow signals, never action."""
from __future__ import annotations

import ast
import inspect
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("networkx")
pytest.importorskip("scipy")

from trading_live_claude import intel
from trading_live_claude.audit.ledger import LEDGER_EVENTS, verify_chain
from trading_live_claude.intel import thesis_overlay as to
from trading_live_claude.intel.interpret import THEME_EXEMPLARS, Thesis
from trading_live_claude.intel.thesis_overlay import ThesisAdvice, ThesisOverlay, record_advice
from trading_live_claude.intel.thesis_promotion import DEFAULT_BARS, GateReport, PairResult
from trading_live_claude.intel.thesis_signal import ThesisBook, thesis_to_signals

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
ADVERSE = ("Complacency divergence", "safe_haven")            # THEME_DIRECTIONS: adverse -> veto + exit
CONSTRUCTIVE = ("Commodity carry-inversion proxy", "energy")   # constructive -> confirm + entry
SAFE = THEME_EXEMPLARS["safe_haven"][0]
ENERGY = THEME_EXEMPLARS["energy"][0]


def _thesis(name: str, theme: str) -> Thesis:
    return Thesis(name=name, confidence="high", evidence=[], inference="i", action="a", themes=[theme], direction="adverse")


@pytest.fixture()
def book(tmp_path: Path) -> ThesisBook:
    b = ThesisBook(tmp_path / "ledger")
    b.record(thesis_to_signals(_thesis(*ADVERSE), as_of=T0, universe={SAFE}))
    b.record(thesis_to_signals(_thesis(*CONSTRUCTIVE), as_of=T0, universe={ENERGY}))
    return b


NOW = T0 + timedelta(hours=1)


def _gate(*pairs: tuple[str, str], chain_ok: bool = True, source: str = "forward") -> GateReport:
    res = tuple(PairResult(thesis=t, action=a, horizon_days=5, n_obs=50, n_dates=50, mean_signed=0.01, hit_rate=0.6,
                           later_half_mean=0.01, p=0.01, q=0.05, eligible=True, why="") for t, a in pairs)
    return GateReport(as_of=NOW.isoformat(), source=source, chain_ok=chain_ok, chain_detail="", bars=DEFAULT_BARS,  # type: ignore[arg-type]
                      counts={}, results=res)


def test_the_event_is_in_the_vocabulary() -> None:
    assert "THESIS_ADVICE" in LEDGER_EVENTS


def test_an_open_adverse_signal_vetoes_an_entry_and_calls_an_exit_on_a_holding(book: ThesisBook) -> None:
    ov = ThesisOverlay(book)
    assert ov.advise(SAFE, "entry", NOW).verdict == "veto"
    assert ov.advise(SAFE, "holding", NOW).verdict == "exit"


def test_a_constructive_signal_confirms_an_entry_and_says_nothing_about_a_holding(book: ThesisBook) -> None:
    ov = ThesisOverlay(book)
    assert ov.advise(ENERGY, "entry", NOW).verdict == "confirm"
    assert ov.advise(ENERGY, "holding", NOW).verdict == "none"


def test_a_veto_beats_a_confirm_on_the_same_symbol(tmp_path: Path) -> None:
    b = ThesisBook(tmp_path / "ledger")
    b.record(thesis_to_signals(_thesis(*ADVERSE), as_of=T0, universe={SAFE}))
    # a constructive signal for the same symbol, built by hand so the table is not edited
    sig = thesis_to_signals(_thesis(*CONSTRUCTIVE), as_of=T0, universe={ENERGY})[0]
    b.record([type(sig)(**{**sig.__dict__, "symbol": SAFE, "signal_id": "x" * 16})])
    adv = ThesisOverlay(b).advise(SAFE, "entry", NOW)
    assert adv.verdict == "veto" and "conflicting" in adv.reason


def test_nothing_is_said_about_an_unrelated_symbol_or_an_expired_signal(book: ThesisBook) -> None:
    ov = ThesisOverlay(book)
    assert ov.advise("ZZZZ", "entry", NOW).verdict == "none"
    assert ov.advise(SAFE, "entry", T0 + timedelta(days=30)).verdict == "none"        # past its horizon
    assert ov.advise(SAFE, "entry", T0 - timedelta(hours=1)).verdict == "none"        # not yet made


def test_a_replay_signal_never_counts(tmp_path: Path) -> None:
    b = ThesisBook(tmp_path / "ledger")
    b.record(thesis_to_signals(_thesis(*ADVERSE), as_of=T0, universe={SAFE}, replay=True))
    assert ThesisOverlay(b).advise(SAFE, "entry", NOW).verdict == "none"


def test_acting_is_always_false_and_cannot_be_set() -> None:
    with pytest.raises(ValueError):
        ThesisAdvice(symbol="X", intent="entry", verdict="veto", as_of="t", acting=True)


def test_eligible_needs_the_gate_and_the_users_approval_together(book: ThesisBook) -> None:
    pair = (ADVERSE[0], "veto")
    assert not ThesisOverlay(book).advise(SAFE, "entry", NOW).eligible                              # no gate, no approval
    assert not ThesisOverlay(book, gate=_gate(pair)).advise(SAFE, "entry", NOW).eligible           # gate only
    assert not ThesisOverlay(book, approved=[pair]).advise(SAFE, "entry", NOW).eligible            # approval only
    both = ThesisOverlay(book, gate=_gate(pair), approved=[pair]).advise(SAFE, "entry", NOW)
    assert both.eligible and not both.acting                                                        # eligible still is not acting


def test_a_broken_chain_or_a_replay_gate_is_never_eligible(book: ThesisBook) -> None:
    pair = (ADVERSE[0], "veto")
    for gate in (_gate(pair, chain_ok=False), _gate(pair, source="replay")):
        assert not ThesisOverlay(book, gate=gate, approved=[pair]).advise(SAFE, "entry", NOW).eligible


def test_advice_has_no_paper_or_money_argument() -> None:
    params = set(inspect.signature(ThesisOverlay.advise).parameters) | set(inspect.signature(ThesisOverlay.__init__).parameters)
    assert not {"mode", "paper", "money", "live", "venue", "execution_mode"} & params


def test_advice_is_recorded_on_the_thesis_stream_and_the_chain_holds(book: ThesisBook, tmp_path: Path) -> None:
    record_advice(book, ThesisOverlay(book).advise(SAFE, "entry", NOW))
    rows = [json.loads(line) for f in (tmp_path / "ledger").glob("*.thesis.jsonl") for line in f.read_text(encoding="utf-8").splitlines()]
    advice = [r for r in rows if r["event"] == "THESIS_ADVICE"]
    assert len(advice) == 1 and advice[0]["stream"] == "thesis" and advice[0]["payload"]["acting"] is False
    assert verify_chain(rows)[0] is True
    # advice is not a signal: the book and the promotion gate never see it
    assert all(p["action"] != "veto" or p.get("signal_id") for p in book.signals())
    assert len(book.signals()) == 4


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
    return found


def test_the_overlay_imports_nothing_from_the_order_path_and_nothing_there_imports_it() -> None:
    root = Path(intel.__file__).resolve().parents[1]
    banned = [m for m in _imports(Path(to.__file__)) if any(f".{x}" in m for x in ("execution", "brokers", "monitor", "risk", "strategies"))]
    assert not banned
    for name in ("place_order", "submit(", "Router", "OrderIntent"):
        assert name not in Path(to.__file__).read_text(encoding="utf-8"), name
    for folder in ("execution", "monitor", "risk", "brokers", "strategies"):
        for path in (root / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "thesis_overlay" not in text and "THESIS_ADVICE" not in text, path
