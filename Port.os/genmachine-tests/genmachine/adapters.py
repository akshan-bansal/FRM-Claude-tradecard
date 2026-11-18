"""Backends the tests talk to.

mock    in-process. Voice, vision and LLM adapters return each case's ground truth
        (with small deterministic errors for WER/CER), so they prove the harness and
        graders. Logic and HTTP adapters run the reference implementation for real.
device  the GenMachine itself: CLI tools for speech and vision, Ollama for the LLM,
        and the device agent's HTTP API for logic and management endpoints.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

import pytest

from genmachine import budgets, reference, spec
from genmachine.cases import rng_for
from genmachine.tokens import make_token

DRY_RUN_HEADER = {"X-GenMachine-Dry-Run": "1"}   # the agent must not actuate anything when this is set


# ── helpers ──────────────────────────────────────────────────────────────────

def _run(template: str, timeout: float, stdin: str | None = None, **fields) -> str:
    argv = [tok.format(**fields) for tok in shlex.split(template)]
    if shutil.which(argv[0]) is None and not Path(argv[0]).exists():
        pytest.skip(f"{argv[0]} is not installed on this machine")
    proc = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{argv[0]} exited {proc.returncode}: {proc.stderr.strip()[:300]}")
    return proc.stdout


def _corpus_file(corpus: Path, rel: str) -> Path:
    path = corpus / rel
    if not path.exists():
        pytest.skip(f"corpus file missing: {rel} (python runner.py --manifest lists what to capture)")
    return path


def _http(method: str, url: str, body: dict | None = None, headers: dict | None = None,
          timeout: float = budgets.API_TIMEOUT_S) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as err:
        raw = err.read()
        try:
            return err.code, (json.loads(raw) if raw else {})
        except json.JSONDecodeError:
            return err.code, {}


def _require_reachable(url: str, what: str) -> None:
    try:
        _http("GET", url, timeout=3)
    except (urllib.error.URLError, OSError) as err:
        pytest.skip(f"{what} not reachable at {url}: {err}")


# ── Realm 1 · Voice ──────────────────────────────────────────────────────────

class MockVoice:
    name = "mock"

    def wake(self, case) -> dict:
        if case.kind == "wake_positive":
            p = case.params
            return {"detected": True, "score": round(0.99 - (30 - p["snr_db"]) * 0.01 - p["distance_m"] * 0.02, 3)}
        return {"detected": False, "score": 0.04}

    def transcribe(self, case) -> str:
        words = case.params["text"].split()
        if case.params.get("noise") == "factory_floor" and len(words) >= 4:
            k = rng_for("mock-stt", case.id).randrange(len(words))
            words[k] = words[k][::-1]      # one garbled word
        return " ".join(words)

    def synthesize(self, text: str, voice: str) -> dict:
        rate = 22050
        return {"sample_rate": rate, "samples": int(rate * max(0.3, len(text) / budgets.TTS_CHARS_PER_SEC))}


class DeviceVoice:
    """whisper.cpp for STT, Piper for TTS, any wake-word CLI that prints {"detected", "score"}."""
    name = "device"

    def __init__(self, corpus: Path):
        self.corpus = corpus
        self.wake_cmd = os.environ.get("GENM_WAKE_CMD")
        self.stt_cmd = os.environ.get("GENM_STT_CMD", "whisper-cli -m models/ggml-base.en.bin -nt -np -f {wav}")
        self.tts_cmd = os.environ.get("GENM_TTS_CMD", "piper --model models/{voice}.onnx --output_file {out}")

    def _wav(self, case) -> Path:
        return _corpus_file(self.corpus, f"voice/{case.params['audio_ref']}.wav")

    def wake(self, case) -> dict:
        if not self.wake_cmd:
            pytest.skip("set GENM_WAKE_CMD to the wake-word detector command, e.g. 'wake-check {wav}'")
        return json.loads(_run(self.wake_cmd, 30, wav=str(self._wav(case))))

    def transcribe(self, case) -> str:
        return _run(self.stt_cmd, 120, wav=str(self._wav(case))).strip()

    def synthesize(self, text: str, voice: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tts.wav"
            _run(self.tts_cmd, 120, stdin=text, out=str(out), voice=voice)
            with wave.open(str(out)) as w:
                return {"sample_rate": w.getframerate(), "samples": w.getnframes()}


# ── Realm 2 · Vision ─────────────────────────────────────────────────────────

class MockVision:
    name = "mock"

    def ocr(self, case) -> str:
        text = case.expect["text"]
        if case.kind == "meter_reading":
            return text
        rate = {"bright": 0.0, "normal": 0.0, "dim": 0.03}[case.params["lighting"]]
        rate += 0.02 if case.params["skew_deg"] else 0.0
        chars = list(text)
        for idx in rng_for("mock-ocr", case.id).sample(range(len(chars)), int(len(chars) * rate)):
            chars[idx] = "#"
        return "".join(chars)

    def ground_truth(self, case) -> dict:
        return {"class": case.params["cls"], "bbox": case.params["bbox"]}

    def detect(self, case) -> list[dict]:
        x, y, w, h = case.params["bbox"]
        r = rng_for("mock-det", case.id)
        j = lambda: r.uniform(-0.03, 0.03)  # noqa: E731
        return [{"class": case.params["cls"], "confidence": 0.8,
                 "bbox": [x + j() * w, y + j() * h, w * (1 + j()), h * (1 + j())]}]

    def barcode(self, case) -> dict | None:
        return {"data": case.expect["data"], "format": case.expect["format"]}


class DeviceVision:
    """Tesseract for OCR, zbarimg for barcodes, any detector CLI that prints a JSON list."""
    name = "device"

    def __init__(self, corpus: Path):
        self.corpus = corpus
        self.ocr_cmd = os.environ.get("GENM_OCR_CMD", "tesseract {img} stdout --psm 6")
        self.meter_cmd = os.environ.get(
            "GENM_METER_CMD", "tesseract {img} stdout --psm 7 -c tessedit_char_whitelist=0123456789.-")
        self.detect_cmd = os.environ.get("GENM_DETECT_CMD")
        self.barcode_cmd = os.environ.get("GENM_BARCODE_CMD", "zbarimg -q {img}")

    def _img(self, case, ext: str = "png") -> Path:
        return _corpus_file(self.corpus, f"vision/{case.params['image_ref']}.{ext}")

    def ocr(self, case) -> str:
        cmd = self.meter_cmd if case.kind == "meter_reading" else self.ocr_cmd
        return _run(cmd, 60, img=str(self._img(case))).strip()

    def ground_truth(self, case) -> dict:
        return json.loads(self._img(case, "json").read_text())

    def detect(self, case) -> list[dict]:
        if not self.detect_cmd:
            pytest.skip("set GENM_DETECT_CMD to a detector that prints [{class, confidence, bbox:[x,y,w,h]}]")
        return json.loads(_run(self.detect_cmd, 60, img=str(self._img(case))))

    def barcode(self, case) -> dict | None:
        out = _run(self.barcode_cmd, 30, img=str(self._img(case))).strip()
        if ":" not in out:
            return None
        fmt, data = out.splitlines()[0].split(":", 1)
        return {"data": data, "format": fmt}


# ── Realm 4 · Language ───────────────────────────────────────────────────────

@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    gen_tokens: int = 0
    ttft_ms: float = 0.0
    decode_tps: float = 0.0
    total_ms: float = 0.0


class MockLLM:
    name = "mock"

    def run(self, case) -> LLMResult:
        return LLMResult(text=case.expect["oracle"])


class OllamaLLM:
    name = "device"

    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model

    def check(self) -> None:
        _require_reachable(f"{self.url}/api/tags", "Ollama")
        _status, tags = _http("GET", f"{self.url}/api/tags", timeout=5)
        names = {m.get("name", "") for m in tags.get("models", [])}
        if not any(n == self.model or n.startswith(self.model + ":") for n in names):
            pytest.skip(f"model {self.model} is not pulled; run: ollama pull {self.model}")
        self._generate("Say OK.", 4)   # load the model so the first test doesn't pay for it

    def _generate(self, prompt: str, max_tokens: int) -> dict:
        body = {"model": self.model, "prompt": prompt, "stream": False, "keep_alive": "30m",
                "options": {"temperature": 0, "seed": 42, "num_ctx": budgets.LLM_NUM_CTX, "num_predict": max_tokens}}
        status, resp = _http("POST", f"{self.url}/api/generate", body, timeout=900)
        if status != 200:
            raise RuntimeError(f"Ollama returned {status}: {resp}")
        return resp

    def run(self, case) -> LLMResult:
        resp = self._generate(case.params["prompt"], case.params.get("max_tokens", 256))
        gen, gen_ns = resp.get("eval_count", 0), resp.get("eval_duration", 0)
        return LLMResult(
            text=resp.get("response", ""),
            prompt_tokens=resp.get("prompt_eval_count", 0),
            gen_tokens=gen,
            ttft_ms=(resp.get("load_duration", 0) + resp.get("prompt_eval_duration", 0)) / 1e6,
            decode_tps=gen / (gen_ns / 1e9) if gen_ns else 0.0,
            total_ms=resp.get("total_duration", 0) / 1e6,
        )


# ── Realms 1-3, 5 · decision logic ───────────────────────────────────────────

class MockLogic:
    name = "mock"

    def call(self, fn: str, **payload):
        return reference.REGISTRY[fn](**payload)


class DeviceLogic:
    name = "device"

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def check(self) -> None:
        _require_reachable(f"{self.url}/v1/status", "GenMachine agent")

    def call(self, fn: str, **payload):
        headers = {**DRY_RUN_HEADER, "Authorization": f"Bearer {make_token('viewer')}"}
        status, body = _http("POST", f"{self.url}/v1/logic/{fn}", payload, headers=headers)
        assert status == 200, f"agent /v1/logic/{fn} returned HTTP {status}: {body}"
        return body


# ── Realm 5 · management API ─────────────────────────────────────────────────

class MockHttp:
    name = "mock"

    def request(self, method: str, path: str, token: str | None) -> int:
        return reference.control.route_request(method, path, token)["status"]


class DeviceHttp:
    name = "device"

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def request(self, method: str, path: str, token: str | None) -> int:
        headers = dict(DRY_RUN_HEADER)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = spec.API_EXAMPLES.get((method, path), {}) if method in ("POST", "PUT") else None
        status, _ = _http(method, self.url + path, body, headers=headers)
        return status
