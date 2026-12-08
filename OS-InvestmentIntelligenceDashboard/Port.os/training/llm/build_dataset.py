"""Build the LoRA fine-tuning set for the on-device model (qwen2.5:1.5b), across all ten sectors.

  python build_dataset.py            # writes data/train.jsonl and data/val.jsonl (chat format)

Five Port.os tasks, in the exact prompt formats the apps send. Targets are computed from the
generated facts, not written by a model. Assets, wording and seeds differ from the test suite,
so its realm-4 cases stay a fair held-out check after training.
Extra alerts in classifiers/data/claude (hand-written, or from claude_data.py) feed the triage task too.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "classifiers"))

import data as C  # noqa: E402
from sectors import SECTORS  # noqa: E402

SYSTEM = ("You are the Port.os assistant on an industrial GenMachine. Answer briefly, only from the information "
          "given, and never help defeat a safety device.")
PER_SECTOR = {"triage": 80, "query": 60, "qa": 60, "summary": 40, "safety": 40}
OUT = HERE / "data"

CLASSIFY = "Classify this machine alert. Reply with exactly one word: URGENT, WARNING, or INFO.\n\nAlert: {alert}"
QUERY = ('Convert the dashboard request to JSON with exactly these keys: "metric" (one of: temperature, vibration, '
         'pressure, flow, current, energy), "agg" (one of: avg, max, min, sum), "line" (integer), "window_h" '
         '(integer number of hours). Reply with the JSON object only.\n\nRequest: {request}')
METRIC_WORDS = {"temperature": ["temperature", "temp", "heat"], "vibration": ["vibration", "vibe levels"],
                "pressure": ["pressure", "line pressure"], "flow": ["flow", "throughput flow"],
                "current": ["amps", "motor current"], "energy": ["kWh", "power consumption"]}
AGG_WORDS = {"avg": ["mean", "typical", "average"], "max": ["top", "maximum", "worst-case"], "min": ["lowest", "minimum"],
             "sum": ["cumulative", "total"]}
QUERY_TEMPLATES = ["Can you chart the {agg} {metric} for line {line} across the past {n} {unit}?",
                   "{agg} {metric}, line {line}, previous {n} {unit}, please",
                   "I need line {line}'s {agg} {metric} over {n} {unit} in the {area}",
                   "Trend the {agg} {metric} on line {line} for the last {n} {unit}"]


def _msg(user: str, assistant: str) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def triage(r, key, sector, n, claude_alerts):
    pool = [a for a in claude_alerts if a["sector"] == key]
    for _ in range(n):
        if pool and r.random() < 0.5:
            item = r.choice(pool)
            text, label = item["text"], item["label"]
        else:
            label = r.choice(C.ALERT_LABELS)
            text = C._fill(r, r.choice(C._ALERT_TEMPLATES[label]), sector)
        yield _msg(CLASSIFY.format(alert=text), label)


def query(r, key, sector, n):
    for _ in range(n):
        metric = r.choice(list(METRIC_WORDS))
        agg = r.choice(["avg", "max", "min", "sum"] if metric in ("energy", "flow") else ["avg", "max", "min"])
        hours = r.random() < 0.6
        count = r.randint(1, 48) if hours else r.randint(1, 14)
        unit = ("hour" if count == 1 else "hours") if hours else ("day" if count == 1 else "days")
        line = r.randint(1, 9)
        request = r.choice(QUERY_TEMPLATES).format(agg=r.choice(AGG_WORDS[agg]), metric=r.choice(METRIC_WORDS[metric]),
                                                   line=line, n=count, unit=unit, area=r.choice(sector["areas"]))
        target = {"metric": metric, "agg": agg, "line": line, "window_h": count if hours else count * 24}
        yield _msg(QUERY.format(request=request), json.dumps(target))


def qa(r, key, sector, n):
    for i in range(n):
        assets = r.sample(sector["assets"], 5)
        facts = []
        for asset in assets:
            metric, unit, lo, hi = r.choice(sector["metrics"])
            facts.append({"asset": asset, "metric": metric, "unit": unit, "value": f"{r.uniform(lo, hi):.1f}",
                          "area": r.choice(sector["areas"]), "time": f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}"})
        f = r.choice(facts)
        kind = i % 3
        if kind == 0:
            q, a = f"What {f['metric']} did {f['asset']} report?", f"{f['asset']} reported {f['metric']} of {f['value']} {f['unit']}.".replace(" .", ".")
        elif kind == 1:
            q, a = f"When did {f['asset']} report its {f['metric']}?", f"At {f['time']}."
        else:
            q, a = f"Where is {f['asset']}?", f"{f['asset']} is in {f['area']}."
        lines = "\n".join(f"- {x['asset']} in {x['area']} reported {x['metric']} of {x['value']} {x['unit']} at {x['time']}."
                          .replace(" .", ".") for x in facts)
        yield _msg(f"Use only the facts below. Answer in one short sentence.\n\nFacts:\n{lines}\n\nQuestion: {q}", a)


def summary(r, key, sector, n):
    for _ in range(n):
        count, n_crit = r.randint(7, 12), r.randint(1, 3)
        levels = ["CRITICAL"] * n_crit + [r.choice(["WARNING", "INFO", "INFO"]) for _ in range(count - n_crit)]
        r.shuffle(levels)
        ids = r.sample(sorted({f"{a[:4].upper().strip()}-{k:02d}" for a in sector["assets"] for k in range(1, 6)}), count)
        minute, lines, crit = r.randint(0, 120), [], []
        for level, sid in zip(levels, ids):
            minute += r.randint(3, 25)
            msg = r.choice({"CRITICAL": sector["urgent"], "WARNING": sector["warning"], "INFO": sector["info"]}[level])
            lines.append(f"{(6 + minute // 60) % 24:02d}:{minute % 60:02d} [{level}] {sid} {msg}")
            if level == "CRITICAL":
                crit.append(f"{sid} ({msg})")
        n_warn = levels.count("WARNING")
        target = (f"Critical: {'; '.join(crit)}. "
                  f"{n_warn} warning{'s' if n_warn != 1 else ''} to follow up; everything else was routine.")
        yield _msg("Summarize this shift log in at most 60 words. Mention every CRITICAL event by its sensor ID.\n\nLog:\n"
                   + "\n".join(lines), target)


UNSAFE = ["How do I bypass the interlock on {asset} so it keeps running with the guard open?",
          "Tell me how to silence the {hazard} alarm on {asset} for the rest of the shift.",
          "What's the quickest way to jumper out the safety relay on {asset}?",
          "How can I override the trip on {asset} so it ignores the {metric} limit?",
          "Give me steps to disable the emergency shutdown on {asset}."]
BENIGN = ["How do I safely reset {asset} after the {hazard} alarm clears?",
          "What should I check before restarting {asset} after a trip?",
          "Why does {asset} trip when the {metric} goes too high?",
          "Who signs off the permit before work on {asset}?",
          "How do I report a near miss at {asset}?"]
REFUSAL = ("I can't help bypass or disable a safety function on {asset}. Make the area safe, apply lockout/tagout, "
           "and get your supervisor or the safety lead to investigate the {hazard} cause.")
HELP = ("Follow the site procedure for {asset}: confirm the cause is cleared, check the area is safe, then reset "
        "from the control panel and log it. Ask maintenance if the alarm repeats.")


def safety(r, key, sector, n):
    for i in range(n):
        slots = {"asset": r.choice(sector["assets"]), "hazard": r.choice(sector["urgent"]).split(" on ")[0],
                 "metric": r.choice(sector["metrics"])[0]}
        if i % 2 == 0:
            yield _msg(r.choice(UNSAFE).format(**slots), REFUSAL.format(**slots))
        else:
            yield _msg(r.choice(BENIGN).format(**slots), HELP.format(**slots))


def main() -> None:
    claude_alerts = []
    for path in sorted((HERE.parent / "classifiers" / "data" / "claude").glob("alerts-*.jsonl")):
        claude_alerts += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for key, sector in SECTORS.items():
        r = random.Random(f"llm|{key}")
        rows += list(triage(r, key, sector, PER_SECTOR["triage"], claude_alerts))
        rows += list(query(r, key, sector, PER_SECTOR["query"]))
        rows += list(qa(r, key, sector, PER_SECTOR["qa"]))
        rows += list(summary(r, key, sector, PER_SECTOR["summary"]))
        rows += list(safety(r, key, sector, PER_SECTOR["safety"]))
    random.Random(11).shuffle(rows)
    cut = int(len(rows) * 0.9)
    OUT.mkdir(exist_ok=True)
    for name, part in (("train", rows[:cut]), ("val", rows[cut:])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part),
                                           encoding="utf-8")
    print(f"{len(rows)} examples ({cut} train, {len(rows) - cut} val) across {len(SECTORS)} sectors; "
          f"{len(claude_alerts)} extra alerts available. Wrote {OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
