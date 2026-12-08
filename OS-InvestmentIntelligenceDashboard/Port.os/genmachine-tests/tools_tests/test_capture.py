"""capture.py: plans, format checks, import, prompts and recording, against temporary folders.

  python -m pytest -q tools_tests        (from genmachine-tests/; the realm suite does not collect these)
"""
from __future__ import annotations

import json
import struct
import sys
import wave
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import capture  # noqa: E402


def wav(path: Path, seconds: float = 1.0, rate: int = 16000, channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * channels * int(rate * seconds))
    return path


def png(path: Path, w: int = 64, h: int = 48) -> Path:
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    raw = b"".join(b"\0" + b"\x80" * w * 3 for _ in range(h))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


def jpg(path: Path, w: int = 80, h: int = 60) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, h, w, 1) + b"\x01\x11\x00"
    path.write_bytes(b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\0" * 9 + sof + b"\xff\xd9")
    return path


def args(**kw):
    base = dict(list=False, dry_run=False, import_dir=None, record=False, audio_cmd=capture.AUDIO_CMD,
                photo_cmd=capture.PHOTO_CMD)
    return type("A", (), {**base, **kw})()


MANIFEST = ("file,what_to_capture\n"
            "voice/r1-wake-hey_gen-30db-0.5m-female_a.wav,\"Say 'hey gen' - speaker female_a, 0.5 m, 30 dB SNR\"\n"
            "voice/r1-stt-00-quiet_office.wav,\"Say 'status' - 1 m, noise profile quiet_office\"\n"
            "vision/r2-det-person-warehouse_aisle-bright-1m.png,\"person in warehouse_aisle, bright light, 1 m\"\n"
            "vision/r2-det-person-warehouse_aisle-bright-1m.json,\"Ground truth: {...}\"\n")


@pytest.fixture
def suite(tmp_path):
    (tmp_path / "manifest.csv").write_text(MANIFEST, encoding="utf-8")
    return capture.suite_items(tmp_path / "corpus", tmp_path / "manifest.csv")


def test_real_plans_have_the_expected_sizes():
    assert len(capture.suite_items(ROOT / "data", ROOT / "data" / "manifest.csv")) == 2060
    det = capture.detector_items(capture.TRAINING / "detector" / "capture_plan.csv", Path("/x"))
    assert len(det) == 7680 and sum("/val/" in i.path.as_posix() for i in det) == 960
    noise = capture.noise_items(capture.TRAINING / "wakeword" / "noise_plan.csv", Path("/n"))
    assert len(noise) == 40 and all(i.seconds == 1800 for i in noise)
    assert len({i.path for i in noise}) == 40


def test_suite_plan_links_boxes_to_photos(suite):
    box = [i for i in suite if i.kind == "box"][0]
    assert box.extra["class"] == "person" and box.extra["image"].name.endswith("-1m.png")
    assert [i.seconds for i in suite if i.kind == "wav"] == [3, 6]


def test_format_checks(tmp_path):
    assert capture.check_wav(wav(tmp_path / "ok.wav"), 0.3) is None
    assert "16 kHz" in capture.check_wav(wav(tmp_path / "cd.wav", rate=44100, channels=2), 0.3)
    assert "long" in capture.check_wav(wav(tmp_path / "short.wav", seconds=0.1), 0.3)
    assert capture.image_size(png(tmp_path / "a.png", 64, 48)) == (64, 48)
    assert capture.image_size(jpg(tmp_path / "a.jpg", 80, 60)) == (80, 60)
    (tmp_path / "x.png").write_bytes(b"not an image")
    assert capture.image_size(tmp_path / "x.png") is None


def test_import_dir_places_checks_and_resumes(tmp_path, suite):
    drop = tmp_path / "drop"
    wav(drop / "r1-wake-hey_gen-30db-0.5m-female_a.wav")
    wav(drop / "r1-stt-00-quiet_office.wav", rate=48000)                       # wrong rate: rejected
    png(drop / "r2-det-person-warehouse_aisle-bright-1m.png", 64, 48)
    (drop / "r2-det-person-warehouse_aisle-bright-1m.json").write_text(
        json.dumps({"class": "person", "bbox": [4, 4, 20, 30]}), encoding="utf-8")
    out = []
    assert capture.run(suite, args(import_dir=drop), say=out.append) == 1
    assert "imported 3; 1 rejected" in out
    assert [capture.done(i) for i in suite] == [True, False, True, True]
    out.clear()
    capture.run(suite, args(list=True), say=out.append)
    assert out[0] == "3 of 4 done, 1 to go"


def test_prompts_import_paths_and_write_boxes(tmp_path, suite):
    src = png(tmp_path / "photo.png", 64, 48)
    w1, w2 = wav(tmp_path / "w1.wav"), wav(tmp_path / "w2.wav", seconds=2)
    answers = iter([str(w1), "", str(w2), str(src), "10 10 999 5", "10 10 20 30"])
    out = []
    capture.run(suite, args(), ask=lambda _: next(answers), say=out.append)
    assert all(capture.done(i) for i in suite)
    assert any("problem: missing" in line for line in out)                    # Enter before the file was there
    assert any("must fit inside the 64x48 photo" in line for line in out)
    box = json.loads([i for i in suite if i.kind == "box"][0].path.read_text())
    assert box == {"class": "person", "bbox": [10.0, 10.0, 20.0, 30.0]}


def test_quit_stops_and_keeps_progress(tmp_path, suite):
    answers = iter([str(wav(tmp_path / "w.wav")), "q"])
    capture.run(suite, args(), ask=lambda _: next(answers), say=lambda _: None)
    assert [capture.done(i) for i in suite] == [True, False, False, False]


def test_record_mode_uses_the_capture_command(tmp_path):
    noise = capture.noise_items(capture.TRAINING / "wakeword" / "noise_plan.csv", tmp_path / "noise")[:1]
    noise[0].seconds, noise[0].min_seconds = 2, 1
    fake = tmp_path / "fake_arecord.py"
    fake.write_text("import sys, wave\nout = sys.argv[-1]\nw = wave.open(out, 'wb')\nw.setnchannels(1)\n"
                    "w.setsampwidth(2)\nw.setframerate(16000)\nw.writeframes(b'\\0\\0' * 16000 * int(sys.argv[1]))\n"
                    "w.close()\n", encoding="utf-8")
    cmd = f'"{sys.executable}" "{fake}" {{seconds}} {{out}}'
    answers = iter([""])
    capture.run(noise, args(record=True, audio_cmd=cmd), ask=lambda _: next(answers), say=lambda _: None)
    assert capture.done(noise[0]) and noise[0].path.parent.name == "manufacturing"


def test_detector_photos_accept_jpeg_or_png(tmp_path):
    items = capture.detector_items(capture.TRAINING / "detector" / "capture_plan.csv", tmp_path / "ds")[:2]
    drop = tmp_path / "drop"
    jpg(drop / (items[0].path.stem + ".jpeg"))
    png(drop / (items[1].path.stem + ".png"))
    capture.run(items, args(import_dir=drop), say=lambda _: None)
    assert all(capture.done(i) for i in items)
    assert (tmp_path / "ds" / "images" / "train" / (items[0].path.stem + ".jpg")).exists()
    assert (tmp_path / "ds" / "images" / "train" / (items[1].path.stem + ".png")).exists()
