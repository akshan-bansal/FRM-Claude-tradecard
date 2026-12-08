"""CPU checks for the GPU kits and their Colab runbooks: everything that can run without a GPU.

  python -m pytest -q tests/            (from training/)

Tests that need torch, PyYAML, nbformat or ultralytics skip when those are missing. The YOLO smoke
training run is opt-in: PORTOS_SLOW_TESTS=1. What these do not cover: any GPU run, transformers/peft
training, openWakeWord training, the OpenVINO export, and the downloads the notebooks make.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parents[1]
for sub in ("llm", "wakeword", "detector", "colab"):
    sys.path.insert(0, str(TRAINING / sub))
sys.path.insert(0, str(TRAINING))


# ── LLM: assistant-only masking ──────────────────────────────────────────────

class FakeTokenizer:
    """Qwen-style chat template over character codes, enough to check the masking arithmetic."""

    def __init__(self, as_dict: bool = False):
        self.as_dict = as_dict

    def _render(self, msgs, add_generation_prompt=False):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=True):
        ids = [ord(c) for c in self._render(msgs, add_generation_prompt)]
        return {"input_ids": ids} if self.as_dict else ids


def _chat_file(tmp_path: Path, rows: list[list[dict]]) -> Path:
    path = tmp_path / "chat.jsonl"
    path.write_text("".join(json.dumps({"messages": m}) + "\n" for m in rows), encoding="utf-8")
    return path


CONVO = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Classify: pump trip"},
         {"role": "assistant", "content": "URGENT"}]


@pytest.mark.parametrize("as_dict", [False, True])
def test_masking_trains_only_the_reply(tmp_path, as_dict):
    import train_lora

    items, skipped = train_lora.build_examples(_chat_file(tmp_path, [CONVO]), FakeTokenizer(as_dict))
    assert len(items) == 1 and sum(skipped.values()) == 0
    trained = "".join(chr(t) for t, lab in zip(items[0]["input_ids"], items[0]["labels"]) if lab != -100)
    assert trained == "URGENT<|im_end|>\n"


def test_masking_skips_long_and_reply_less_rows(tmp_path):
    import train_lora

    rows = [CONVO, CONVO[:2], CONVO[:2] + [{"role": "assistant", "content": "x" * 3000}]]
    items, skipped = train_lora.build_examples(_chat_file(tmp_path, rows), FakeTokenizer())
    assert len(items) == 1 and skipped == {"too_long": 1, "prefix_mismatch": 0, "no_assistant": 1}


def test_collate_pads_and_masks():
    torch = pytest.importorskip("torch")
    import train_lora

    batch = train_lora.collate([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
                                {"input_ids": [8], "labels": [8]}], pad_id=0)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert batch["attention_mask"].dtype == torch.long and batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_built_dataset_passes_the_check():
    import train_lora

    data = TRAINING / "llm" / "data"
    if not (data / "train.jsonl").exists():
        pytest.skip("run llm/build_dataset.py first")
    report = train_lora.check(data, FakeTokenizer())
    assert report["train"]["conversations"] == 2520 and report["val"]["conversations"] == 280
    assert report["train"]["kept"] == 2520 and report["train"]["min_trained_tokens"] > 0


# ── wake word: config resolution ─────────────────────────────────────────────

def _wav(path: Path, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))


def test_prepare_config_keeps_only_recorded_noise(tmp_path):
    yaml = pytest.importorskip("yaml")
    import prepare_config

    _wav(tmp_path / "audioset_16k" / "a.wav", 30)
    _wav(tmp_path / "noise" / "mining" / "fan.wav", 120)
    (tmp_path / "noise" / "water").mkdir(parents=True)                   # empty folder: dropped
    cfg = yaml.safe_load((TRAINING / "wakeword" / "hey_gen.yml").read_text(encoding="utf-8"))
    resolved, report = prepare_config.resolve(cfg, tmp_path, tmp_path / "noise")
    assert [Path(p).name for p in resolved["background_paths"]] == ["audioset_16k", "mining"]
    assert resolved["background_paths_duplication_rate"] == [1, 3]
    assert report["sector"]["mining"] == 2.0 and report["sector"]["water"] == 0.0
    assert Path(resolved["output_dir"]).is_absolute() and all(Path(p).is_absolute() for p in resolved["rir_paths"])
    assert len(report["sector"]) == 10


def test_wake_cli_rejects_wrong_formats(tmp_path):
    pytest.importorskip("numpy")
    import wake_cli

    path = tmp_path / "x.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\0\0\0\0" * 100)
    with pytest.raises(SystemExit, match="16 kHz 16-bit mono"):
        wake_cli.read_pcm16(path)
    _wav(path, 1)
    assert len(wake_cli.read_pcm16(path)) == 16000


# ── detector: dataset check ──────────────────────────────────────────────────

def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ds"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    (tmp_path / "data.yaml").write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
                                        "  0: person\n  1: forklift\n", encoding="utf-8")
    return root


def test_check_dataset_accepts_good_labels_and_counts_plan_cells(tmp_path):
    import check_dataset

    root = _dataset(tmp_path)
    for i in range(2):
        stem = f"logistics-person-dim-6m-{i}"
        (root / "images" / "train" / f"{stem}.jpg").write_bytes(b"jpg")
        (root / "labels" / "train" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    (root / "images" / "val" / "empty-scene.png").write_bytes(b"png")
    (root / "labels" / "val" / "empty-scene.txt").write_text("", encoding="utf-8")       # background image
    plan = tmp_path / "plan.csv"
    plan.write_text("sector,class,lighting,distance_m,images\nlogistics,person,dim,6,2\nlogistics,forklift,dim,6,8\n",
                    encoding="utf-8")
    r = check_dataset.check(tmp_path / "data.yaml", plan)
    assert r["problems"] == [] and r["boxes"] == {"person": 2} and r["images"] == {"train": 2, "val": 1}
    assert r["classes_without_boxes"] == ["forklift"]
    assert r["plan_cells_short"] == [("logistics", "forklift", "dim", 6, 0, 8)]


def test_check_dataset_reports_bad_labels(tmp_path):
    import check_dataset

    root = _dataset(tmp_path)
    for name, label in [("a", "7 0.5 0.5 0.1 0.1"), ("b", "0 1.5 0.5 0.1 0.1"), ("c", "0 0.5 0.5 0 0.1"),
                        ("d", "zero 0.5 0.5 0.1 0.1")]:
        (root / "images" / "train" / f"{name}.jpg").write_bytes(b"jpg")
        (root / "labels" / "train" / f"{name}.txt").write_text(label, encoding="utf-8")
    (root / "images" / "train" / "e.jpg").write_bytes(b"jpg")                            # no label file
    problems = check_dataset.check(tmp_path / "data.yaml", None)["problems"]
    assert len(problems) == 5
    assert any("class id 7" in p for p in problems) and any("no label file" in p for p in problems)


@pytest.mark.skipif(os.environ.get("PORTOS_SLOW_TESTS") != "1", reason="set PORTOS_SLOW_TESTS=1 (CPU YOLO training)")
def test_detector_trains_on_cpu(tmp_path):
    pytest.importorskip("ultralytics")
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw

    root = _dataset(tmp_path)
    for split, n in (("train", 8), ("val", 2)):
        for i in range(n):
            img = Image.new("RGB", (64, 64), (90, 90, 90))
            ImageDraw.Draw(img).rectangle([16, 16, 44, 48], fill=(220, 40, 40))
            img.save(root / "images" / split / f"{i}.jpg")
            (root / "labels" / split / f"{i}.txt").write_text("0 0.47 0.5 0.44 0.5\n", encoding="utf-8")
    env = {**os.environ, "YOLO_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, str(TRAINING / "detector" / "train.py"), "--data", str(tmp_path / "data.yaml"),
                           "--model", "yolo11n.yaml", "--epochs", "1", "--imgsz", "64", "--batch", "4", "--device", "cpu",
                           "--workers", "0", "--no-export", "--project", str(tmp_path / "runs")],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=tmp_path,
                          timeout=900)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (tmp_path / "runs" / "portos" / "weights" / "best.pt").exists()
    out = subprocess.run([sys.executable, str(TRAINING / "detector" / "detect_cli.py"),
                          str(root / "images" / "val" / "0.jpg"), "--model",
                          str(tmp_path / "runs" / "portos" / "weights" / "best.pt"), "--conf", "0"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=tmp_path,
                         timeout=300)
    detections = json.loads(out.stdout.strip().splitlines()[-1])
    assert isinstance(detections, list) and all({"class", "confidence", "bbox"} <= set(d) for d in detections)


# ── Colab runbooks and the upload zips ───────────────────────────────────────

NOTEBOOKS = sorted((TRAINING / "colab").glob("*.ipynb"))


def _python_source(cell_source: str) -> str:
    """Drop IPython shell (!) and magic (%) lines, keeping their indentation so blocks still parse."""
    lines = []
    for line in cell_source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            lines.append(line[: len(line) - len(stripped)] + "pass")
        elif lines and lines[-1].rstrip().endswith("pass") and line.startswith("    ") and lines[-1].endswith("\\"):
            continue
        else:
            lines.append(line)
    return "\n".join(lines)


def test_there_are_three_runbooks():
    assert [p.name for p in NOTEBOOKS] == ["portos_detector.ipynb", "portos_llm_lora.ipynb", "portos_wakeword.ipynb"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_runbook_is_valid_and_parses(path):
    nbformat = pytest.importorskip("nbformat")
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    for i, cell in enumerate(book.cells):
        if cell.cell_type == "code":
            src = re.sub(r"\\\n", " ", cell.source)          # join shell continuation lines first
            ast.parse(_python_source(src), filename=f"{path.name} cell {i}")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_runbook_commands_exist(path):
    """Every `python <kit>/<script>.py` a notebook runs is a file in the kit it uploads."""
    import pack

    kit = {"portos_llm_lora": "llm", "portos_wakeword": "wakeword", "portos_detector": "detector"}[path.stem]
    shipped = {p.relative_to(TRAINING).as_posix() for p in pack.files_for(kit)}
    text = path.read_text(encoding="utf-8")
    called = set(re.findall(r"python ((?:llm|wakeword|detector)/[a-z_]+\.py)", text))
    assert called and called <= shipped, called - shipped


def test_llm_zip_rebuilds_the_dataset_elsewhere(tmp_path):
    import pack

    target = pack.pack("llm", out_dir=tmp_path)
    zipfile.ZipFile(target).extractall(tmp_path / "x")
    work = tmp_path / "x" / "training"
    subprocess.run([sys.executable, "llm/build_dataset.py"], cwd=work, check=True, capture_output=True)
    assert (work / "llm" / "data" / "train.jsonl").read_bytes() == (TRAINING / "llm" / "data" / "train.jsonl").read_bytes()
    proc = subprocess.run([sys.executable, "llm/train_lora.py", "--check"], cwd=work, capture_output=True, text=True)
    assert proc.returncode == 0 and json.loads(proc.stdout)["train"]["conversations"] == 2520
