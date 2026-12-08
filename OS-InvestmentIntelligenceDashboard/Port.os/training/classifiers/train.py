"""Train the alert-triage and intent classifiers on CPU and install them into the agent.

  python train.py                      # template data across all ten sectors
  python train.py --extra data/claude  # also use the extra JSONL there (hand-written, or from claude_data.py)

Evaluation, in order of how much it says about the real world:
  held-out sector  train on nine sectors, test on the tenth, for each sector in turn
  external         the test suite's own alert and voice-command cases, written by a different generator
  in-domain        a random 15% split (optimistic: same templates on both sides)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
PORTOS = HERE.parents[1]
for p in (PORTOS / "agent", PORTOS / "genmachine-tests", HERE):
    sys.path.insert(0, str(p))

import data as D  # noqa: E402
from portos_agent.models import TextClassifier, features  # noqa: E402

BUCKETS = 2 ** 14
MODEL_DIR = PORTOS / "agent" / "portos_agent" / "models"


def matrix(texts: list[str]) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    for i, text in enumerate(texts):
        for k, v in features(text, BUCKETS).items():
            rows.append(i)
            cols.append(k)
            vals.append(v)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), BUCKETS))


def fit(X, y: np.ndarray, n_classes: int, l2: float = 1e-4, maxiter: int = 300):
    """Multinomial logistic regression with L2, solved with L-BFGS."""
    n, d = X.shape
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0
    XT = X.T.tocsr()

    def loss_grad(theta):
        W = theta[: d * n_classes].reshape(d, n_classes)
        b = theta[d * n_classes:]
        Z = X @ W + b
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        loss = -np.log(P[np.arange(n), y] + 1e-12).mean() + 0.5 * l2 * float((W * W).sum())
        G = (P - Y) / n
        grad_w = np.asarray(XT @ G) + l2 * W
        return loss, np.concatenate([grad_w.ravel(), G.sum(axis=0)])

    res = minimize(loss_grad, np.zeros(d * n_classes + n_classes), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter})
    return res.x[: d * n_classes].reshape(d, n_classes), res.x[d * n_classes:]


def predict(W, b, X) -> np.ndarray:
    return np.asarray(X @ W + b).argmax(axis=1)


def spec(name: str, labels: list[str], W, b, meta: dict, prune: float = 1e-3) -> dict:
    keep = np.abs(W).max(axis=1) >= prune
    weights = {str(k): [round(float(x), 4) for x in W[k]] for k in np.nonzero(keep)[0]}
    return {"name": name, "labels": labels, "buckets": BUCKETS, "bias": [round(float(x), 4) for x in b],
            "weights": weights, "meta": meta}


def held_out_sector(rows: list[dict], labels: list[str]) -> dict:
    index = {label: i for i, label in enumerate(labels)}
    scores = {}
    for sector in sorted({r["sector"] for r in rows}):
        train = [r for r in rows if r["sector"] != sector]
        test = [r for r in rows if r["sector"] == sector and r["source"] == "template"]
        W, b = fit(matrix([r["text"] for r in train]), np.array([index[r["label"]] for r in train]), len(labels),
                   maxiter=200)
        pred = predict(W, b, matrix([r["text"] for r in test]))
        scores[sector] = round(float((pred == np.array([index[r["label"]] for r in test])).mean()), 4)
    return scores


def external_alerts() -> dict[str, list[tuple[str, str]]]:
    from genmachine.cases import language as L

    groups: dict[str, list[tuple[str, str]]] = {"suite classification": []}
    for c in L.classification():
        groups["suite classification"].append((c.params["prompt"].rsplit("Alert: ", 1)[1], c.expect["label"]))
    for c in L.robustness():
        groups.setdefault(f"suite {c.params['variant']}", []).append(
            (c.params["prompt"].rsplit("Alert: ", 1)[1], c.expect["label"]))
    return groups


def external_intents() -> dict[str, list[tuple[str, str]]]:
    from genmachine.cases import voice as V

    return {"suite voice commands": [(text, intent) for text, intent in V.COMMANDS]}


def load_extra(folder: Path, task: str) -> list[dict]:
    rows = []
    for path in sorted(folder.glob(f"{task}-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                rows.append({"text": item["text"], "label": item["label"], "sector": item["sector"], "source": "extra"})
    return rows


def train_task(name: str, rows: list[dict], labels: list[str], external: dict, out: Path) -> dict:
    print(f"\n== {name}: {len(rows)} rows, {len(labels)} labels, "
          f"{len({r['sector'] for r in rows})} sectors ({sum(r['source'] == 'extra' for r in rows)} extra)")
    index = {label: i for i, label in enumerate(labels)}

    t0 = time.time()
    loso = held_out_sector(rows, labels)
    print(f"held-out sector accuracy: mean {np.mean(list(loso.values())):.3f}, worst "
          f"{min(loso, key=loso.get)} {min(loso.values()):.3f}  ({time.time() - t0:.0f} s)")

    rng = random.Random(7)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * 0.85)
    W, b = fit(matrix([r["text"] for r in shuffled[:cut]]), np.array([index[r["label"]] for r in shuffled[:cut]]),
               len(labels))
    test = shuffled[cut:]
    in_domain = float((predict(W, b, matrix([r["text"] for r in test])) == np.array([index[r["label"]] for r in test])).mean())
    print(f"in-domain split accuracy: {in_domain:.3f}")

    W, b = fit(matrix([r["text"] for r in rows]), np.array([index[r["label"]] for r in rows]), len(labels))
    model_spec = spec(name, labels, W, b, {
        "trained_rows": len(rows), "sectors": sorted({r["sector"] for r in rows}),
        "held_out_sector_accuracy": loso, "in_domain_accuracy": round(in_domain, 4),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    clf = TextClassifier(model_spec)

    ext_scores = {}
    for group, pairs in external.items():
        hits = sum(clf.predict(text)["label"] == label for text, label in pairs)
        ext_scores[group] = round(hits / len(pairs), 4)
        print(f"external, {group}: {hits}/{len(pairs)} = {hits / len(pairs):.3f}")
    model_spec["meta"]["external_accuracy"] = ext_scores

    sample = [r["text"] for r in rows[:400]]
    agree = float(np.mean([clf.predict(t)["label"] == labels[i]
                           for t, i in zip(sample, predict(W, b, matrix(sample)))]))
    t0 = time.perf_counter()
    for t in sample:
        clf.predict(t)
    per_ms = (time.perf_counter() - t0) * 1000 / len(sample)
    model_spec["meta"]["inference_ms_dev_pc"] = round(per_ms, 3)
    print(f"exported model agrees with the trainer on {agree:.1%}; {per_ms:.2f} ms per prediction on this PC; "
          f"{len(model_spec['weights'])} of {BUCKETS} buckets kept")

    out.write_text(json.dumps(model_spec, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out.relative_to(PORTOS)} ({out.stat().st_size / 1e6:.1f} MB)")
    return {"rows": len(rows), "held_out_sector": loso, "in_domain": round(in_domain, 4), "external": ext_scores,
            "exported_agreement": round(agree, 4), "inference_ms_dev_pc": round(per_ms, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", type=Path, help="folder of extra JSONL rows: {text, label, sector} per line")
    args = ap.parse_args()

    alerts, intents = D.alert_rows(), D.intent_rows()
    if args.extra:
        alerts += load_extra(args.extra, "alerts")
        intents += load_extra(args.extra, "intents")

    report = {
        "alert_triage": train_task("alert_triage", alerts, D.ALERT_LABELS, external_alerts(),
                                   MODEL_DIR / "alert_triage.json"),
        "intent": train_task("intent", intents, D.INTENT_LABELS, external_intents(), MODEL_DIR / "intent.json"),
    }
    (HERE / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport: {(HERE / 'report.json').relative_to(PORTOS)}")


if __name__ == "__main__":
    main()
