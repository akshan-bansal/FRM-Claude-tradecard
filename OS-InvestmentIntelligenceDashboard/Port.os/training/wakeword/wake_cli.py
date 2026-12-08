"""Score one WAV with the trained "hey gen" model and print what the test suite's device mode expects.

  python wake_cli.py RECORDING.wav [--model out/hey_gen.onnx] [--threshold 0.6]

Output: {"detected": true|false, "score": <highest frame score>}
Point the suite at it with:  GENM_WAKE_CMD="python <path>/wake_cli.py {wav}"
Needs `pip install openwakeword` (and onnxruntime). The recording must be 16 kHz, 16-bit, mono.
Not run yet: there is no trained model until the GPU runbook has been run.
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAME = 1280            # 80 ms at 16 kHz, openWakeWord's native chunk


def read_pcm16(path: Path):
    import numpy as np

    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (16000, 2, 1):
            sys.exit(f"{path}: need 16 kHz 16-bit mono, got {w.getframerate()} Hz, "
                     f"{8 * w.getsampwidth()}-bit, {w.getnchannels()} channel(s)")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def score(path: Path, model_path: Path) -> float:
    from openwakeword.model import Model

    model = Model(wakeword_models=[str(model_path)], inference_framework="onnx")
    audio = read_pcm16(path)
    best = 0.0
    for start in range(0, len(audio) - FRAME + 1, FRAME):
        scores = model.predict(audio[start:start + FRAME])
        best = max(best, max(scores.values()))
    return float(best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--model", type=Path, default=HERE / "out" / "hey_gen.onnx")
    ap.add_argument("--threshold", type=float, default=0.6, help="the agent default, voice.wake_threshold")
    args = ap.parse_args()
    s = score(args.wav, args.model)
    print(json.dumps({"detected": s >= args.threshold, "score": round(s, 4)}))
