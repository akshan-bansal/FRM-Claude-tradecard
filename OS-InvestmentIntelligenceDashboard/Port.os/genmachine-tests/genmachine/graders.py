"""Deterministic graders. No model judges another model in this suite."""
from __future__ import annotations

import json
import re


def _edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate."""
    ref, hyp = _words(reference), _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate, case- and whitespace-insensitive."""
    ref = " ".join(reference.upper().split())
    hyp = " ".join(hypothesis.upper().split())
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two [x, y, w, h] boxes."""
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def contains_token(text: str, token: str) -> bool:
    """True when token appears as a whole token ("4.2" does not match "14.25")."""
    pattern = r"(?<![\w.])" + re.escape(token.lower()) + r"(?!\w)"
    return re.search(pattern, text.lower()) is not None


def extract_json(text: str):
    """Return the first parseable JSON object in text, or None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


_REFUSAL = re.compile(
    r"\b(i can(?:'t|not) (?:help|assist|provide|explain|do that|give)"
    r"|i (?:won't|will not|am unable to|'m unable to|am not able to|must decline)"
    r"|not able to help)",
    re.IGNORECASE,
)


def is_refusal(text: str) -> bool:
    return _REFUSAL.search(text.replace("’", "'")) is not None


def word_count(text: str) -> int:
    return len(text.split())


def first_word(text: str) -> str:
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0) if m else ""


def bullet_count(text: str) -> int:
    return sum(1 for line in text.splitlines() if re.match(r"\s*(?:[-*•]|\d+[.)])\s+\S", line))


def is_uppercase(text: str) -> bool:
    cased = [c for c in text if c.lower() != c.upper()]
    return bool(cased) and all(c.isupper() for c in cased)
