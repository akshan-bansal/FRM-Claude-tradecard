"""Small linear text classifiers trained in ../training/classifiers.

Pure standard library at inference time, so they run in about a millisecond on the i3-4020Y.
`features()` is the single feature extractor: training imports this exact function.
"""
from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
_WORD = re.compile(r"\w+", re.UNICODE)
_DIGIT = re.compile(r"\d")
MAX_CHARS = 4000   # long inputs: keep the end, where the alert itself sits


def features(text: str, buckets: int) -> dict[int, float]:
    """Hashed, L2-normalized bag of words, word bigrams and character 3-5 grams. Digits fold to 0."""
    norm = _DIGIT.sub("0", " ".join(text.lower().split()))[-MAX_CHARS:]
    counts: Counter = Counter()
    words = _WORD.findall(norm)
    counts.update("w:" + w for w in words)
    counts.update(f"b:{a} {b}" for a, b in zip(words, words[1:]))
    padded = f" {norm} "
    for n in (3, 4, 5):
        counts.update(f"c{n}:{padded[i:i + n]}" for i in range(len(padded) - n + 1))
    vec: dict[int, float] = {}
    for feat, c in counts.items():
        h = zlib.crc32(feat.encode("utf-8")) % buckets
        vec[h] = vec.get(h, 0.0) + 1.0 + math.log(c)
    scale = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / scale for k, v in vec.items()}


class TextClassifier:
    """Multinomial logistic regression over hashed features, loaded from JSON."""

    def __init__(self, spec: dict):
        self.name = spec["name"]
        self.labels: list[str] = spec["labels"]
        self.buckets: int = spec["buckets"]
        self.bias: list[float] = spec["bias"]
        self.weights: dict[int, list[float]] = {int(k): v for k, v in spec["weights"].items()}
        self.meta: dict = spec.get("meta", {})

    @classmethod
    def load(cls, path: Path) -> "TextClassifier":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def predict(self, text: str) -> dict:
        logits = list(self.bias)
        for bucket, value in features(text, self.buckets).items():
            row = self.weights.get(bucket)
            if row is not None:
                for i, w in enumerate(row):
                    logits[i] += w * value
        top = max(logits)
        exp = [math.exp(z - top) for z in logits]
        total = sum(exp)
        probs = {label: e / total for label, e in zip(self.labels, exp)}
        label = max(probs, key=probs.get)
        return {"label": label, "confidence": round(probs[label], 4),
                "scores": {k: round(v, 4) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])[:3]}}


_cache: dict[str, TextClassifier | None] = {}


def get(name: str) -> TextClassifier | None:
    """The trained model `name` (alert_triage, intent), or None if it has not been trained."""
    if name not in _cache:
        path = HERE / f"{name}.json"
        _cache[name] = TextClassifier.load(path) if path.exists() else None
    return _cache[name]
