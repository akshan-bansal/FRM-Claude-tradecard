#!/usr/bin/env python3
"""Capture the recordings and photos the device runs and the GPU kits need, one item at a time.

  python capture.py suite      data/manifest.csv: 360 WAVs and 1,100 PNGs (+600 box files) for device mode
  python capture.py detector   ../training/detector/capture_plan.csv: 7,680 photos to label for the detector
  python capture.py noise      ../training/wakeword/noise_plan.csv: 40 plant-noise recordings, 30 min each

Every plan is resumable: an item counts as done when its file exists and passes the format check, so
stop with q (or Ctrl-C) and run the same command later. Options:

  --list                 progress per group, change nothing
  --dry-run              show the next items and where they would go, change nothing
  --only TEXT            only items whose path or description contains TEXT (e.g. r1-wake, mining)
  --import-dir DIR       no prompts: take each missing item from DIR by file name, check it, copy it
  --record               capture with the commands below (on the GenMachine) instead of waiting for a file
  --audio-cmd TEMPLATE   default: arecord -q -f S16_LE -r 16000 -c 1 -d {seconds} {out}
  --photo-cmd TEMPLATE   default: ffmpeg -loglevel error -y -f v4l2 -i /dev/video0 -frames:v 1 {out}

At each item: Enter captures it (with --record) or checks for the file you put at the shown path;
a path imports that file; s skips; q quits. Audio must be 16 kHz, 16-bit, mono WAV. Suite photos must
be PNG (other formats are converted when Pillow is installed). For each detection photo the tool then
asks for the object's box in pixels and writes the ground-truth JSON the suite reads.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import shutil
import struct
import subprocess
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT.parent / "training"
AUDIO_CMD = "arecord -q -f S16_LE -r 16000 -c 1 -d {seconds} {out}"
PHOTO_CMD = "ffmpeg -loglevel error -y -f v4l2 -i /dev/video0 -frames:v 1 {out}"
IMAGE_EXT = (".png", ".jpg", ".jpeg")


@dataclass
class Item:
    path: Path               # where the file must end up
    what: str                # what to capture, as shown to the person
    kind: str                # wav | png | photo | box
    group: str               # for --list
    seconds: int = 0         # recording length for wav items
    min_seconds: float = 0.3
    extra: dict = field(default_factory=dict)


# ── plans ────────────────────────────────────────────────────────────────────

def suite_items(corpus: Path, manifest: Path) -> list[Item]:
    items = []
    for row in csv.DictReader(manifest.open(encoding="utf-8")):
        rel, what = row["file"], row["what_to_capture"]
        group = "-".join(Path(rel).stem.split("-")[:2])
        if rel.endswith(".wav"):
            secs = 6 if "-stt-" in rel else 3
            items.append(Item(corpus / rel, what, "wav", group, seconds=secs))
        elif rel.endswith(".png"):
            items.append(Item(corpus / rel, what, "png", group))
        elif rel.endswith(".json"):
            items.append(Item(corpus / rel, what, "box", group))
    # each box file follows its photo; the class comes from the photo's description ("<class> in <scene>, ...")
    photos = {i.path.with_suffix(""): i for i in items if i.kind == "png"}
    for i in items:
        if i.kind == "box":
            photo = photos[i.path.with_suffix("")]
            i.extra = {"image": photo.path, "class": photo.what.split(" in ", 1)[0]}
            i.what = f"Box around the {i.extra['class']} in {photo.path.name}"
    return items


def detector_items(plan: Path, dataset: Path) -> list[Item]:
    items = []
    for row in csv.DictReader(plan.open(encoding="utf-8")):
        n = int(row["images"])
        for k in range(n):
            split = "val" if k % 8 == 7 else "train"             # 1 in 8 to validation
            stem = f"{row['sector']}-{row['class']}-{row['lighting']}-{row['distance_m']}m-{k}"
            items.append(Item(dataset / "images" / split / f"{stem}.jpg",
                              f"{row['class'].replace('_', ' ')} in a {row['sector'].replace('_', ' ')} setting, "
                              f"{row['lighting']} light, about {row['distance_m']} m away (photo {k + 1} of {n})",
                              "photo", f"{row['sector']}/{row['class']}"))
    return items


def noise_items(plan: Path, noise_dir: Path) -> list[Item]:
    items = []
    for row in csv.DictReader(plan.open(encoding="utf-8")):
        slug = re.sub(r"[^a-z0-9]+", "_", row["environment"].lower()).strip("_")
        minutes = int(row["minutes"])
        items.append(Item(noise_dir / row["sector"] / f"{slug}.wav",
                          f"{minutes} minutes of {row['environment']} ({row['sector_name']}). Keep speech out of it.",
                          "wav", row["sector"], seconds=minutes * 60, min_seconds=60))
    return items


# ── format checks ────────────────────────────────────────────────────────────

def check_wav(path: Path, min_seconds: float) -> str | None:
    try:
        with wave.open(str(path)) as w:
            rate, width, channels, frames = w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()
    except (wave.Error, EOFError, OSError) as err:
        return f"not a readable WAV ({err})"
    if (rate, width, channels) != (16000, 2, 1):
        return f"need 16 kHz 16-bit mono, got {rate} Hz {8 * width}-bit {channels} ch"
    if frames / rate < min_seconds:
        return f"only {frames / rate:.1f} s long (need at least {min_seconds:g} s)"
    return None


def image_size(path: Path) -> tuple[int, int] | None:
    """Width and height of a PNG or JPEG, read from its header. None if it is neither."""
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        return struct.unpack(">II", data[16:24])
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker, length = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return w, h
            i += 2 + length
    return None


def check_item(item: Item) -> str | None:
    if not item.path.exists():
        return "missing"
    if item.kind == "wav":
        return check_wav(item.path, item.min_seconds)
    if item.kind in ("png", "photo"):
        size = image_size(item.path)
        if size is None:
            return "not a PNG or JPEG"
        if item.kind == "png" and item.path.read_bytes()[:4] != b"\x89PNG":
            return "must be PNG"
        return None if min(size) >= 32 else f"too small ({size[0]}x{size[1]})"
    if item.kind == "box":
        try:
            box = json.loads(item.path.read_text(encoding="utf-8"))
            x, y, w, h = box["bbox"]
            assert box["class"] == item.extra["class"] and w > 0 and h > 0
        except (ValueError, KeyError, TypeError, AssertionError):
            return "not a valid ground-truth box"
        return None
    return "unknown kind"


def done(item: Item) -> bool:
    if item.kind == "photo":                 # detector photos may be .jpg or .png
        return any(check_item(Item(item.path.with_suffix(ext), item.what, item.kind, item.group)) is None
                   for ext in IMAGE_EXT)
    return check_item(item) is None


# ── putting a file in place ──────────────────────────────────────────────────

def place(src: Path, item: Item) -> str | None:
    """Copy src into place (converting suite photos to PNG if needed). Returns an error or None."""
    target = item.path
    if item.kind == "photo" and src.suffix.lower() in IMAGE_EXT:
        target = item.path.with_suffix(".jpg" if src.suffix.lower() == ".jpeg" else src.suffix.lower())
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    if item.kind == "png" and src.read_bytes()[:4] != b"\x89PNG":
        try:
            from PIL import Image
        except ImportError:
            return f"{src.name} is not a PNG; convert it, or install Pillow so this tool can"
        Image.open(src).save(tmp, format="PNG")
    else:
        shutil.copyfile(src, tmp)
    problem = check_item(Item(tmp, item.what, item.kind, item.group, item.seconds, item.min_seconds, item.extra)) \
        if item.kind != "photo" else (None if image_size(tmp) else "not a PNG or JPEG")
    if problem:
        tmp.unlink()
        return problem
    tmp.replace(target)
    return None


def write_box(item: Item, text: str) -> str | None:
    size = image_size(item.extra["image"]) if item.extra["image"].exists() else None
    if size is None:
        return f"take the photo {item.extra['image'].name} first"
    try:
        x, y, w, h = (float(v) for v in text.replace(",", " ").split())
    except ValueError:
        return "type four numbers: x y width height, in pixels from the top-left corner"
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > size[0] or y + h > size[1]:
        return f"the box must fit inside the {size[0]}x{size[1]} photo"
    item.path.parent.mkdir(parents=True, exist_ok=True)
    item.path.write_text(json.dumps({"class": item.extra["class"], "bbox": [x, y, w, h]}), encoding="utf-8")
    return None


def record(item: Item, args) -> str | None:
    template = args.audio_cmd if item.kind == "wav" else args.photo_cmd
    out = item.path.with_name(item.path.stem + ".rec" + (".wav" if item.kind == "wav" else ".png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [tok.format(seconds=item.seconds, out=str(out)) for tok in shlex.split(template)]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=item.seconds + 60)
    except FileNotFoundError:
        return f"{argv[0]} is not installed here; use --audio-cmd/--photo-cmd or put the file in place yourself"
    except subprocess.TimeoutExpired:
        return f"{argv[0]} did not finish"
    if proc.returncode != 0 or not out.exists():
        return f"{argv[0]} failed: {proc.stderr.strip()[-200:]}"
    problem = place(out, item)
    out.unlink(missing_ok=True)
    return problem


# ── the loop ─────────────────────────────────────────────────────────────────

def progress(items: list[Item]) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = {}
    for i in items:
        d = out.setdefault(i.group, [0, 0])
        d[0] += done(i)
        d[1] += 1
    return {k: (a, b) for k, (a, b) in out.items()}


def run(items: list[Item], args, ask=input, say=print) -> int:
    todo = [i for i in items if not done(i)]
    say(f"{len(items) - len(todo)} of {len(items)} done, {len(todo)} to go")
    if args.list:
        for group, (a, b) in sorted(progress(items).items()):
            say(f"  {group:32s} {a:5d} / {b}")
        return 0
    if args.dry_run:
        for i in todo[:20]:
            say(f"  {i.path}  <-  {i.what}")
        return 0
    if args.import_dir:
        imported, problems = 0, []
        for i in todo:
            if i.kind == "box":
                src = Path(args.import_dir) / i.path.name
                if not src.exists():
                    continue
                i.path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, i.path)
                err = check_item(i)
                if err:
                    i.path.unlink()
                    problems.append(f"{src.name}: {err}")
                else:
                    imported += 1
                continue
            names = [i.path.name] + ([i.path.with_suffix(e).name for e in IMAGE_EXT] if i.kind != "wav" else [])
            src = next((Path(args.import_dir) / n for n in names if (Path(args.import_dir) / n).exists()), None)
            if src is None:
                continue
            err = place(src, i)
            if err:
                problems.append(f"{src.name}: {err}")
            else:
                imported += 1
        say(f"imported {imported}; {len(problems)} rejected")
        for p in problems[:30]:
            say("  " + p)
        return 1 if problems else 0

    for n, item in enumerate(todo, 1):
        if done(item):
            continue
        while True:
            say(f"\n[{n}/{len(todo)}] {item.path}\n  {item.what}")
            if item.kind == "box":
                answer = ask("  box x y w h in pixels (s skip, q quit): ").strip()
                if answer in ("q", "s"):
                    break
                err = write_box(item, answer)
            else:
                hint = f"Enter to {'record' if item.kind == 'wav' else 'take'} it" if args.record \
                    else "Enter once the file is at that path"
                answer = ask(f"  {hint}, or a file path to import (s skip, q quit): ").strip().strip('"')
                if answer in ("q", "s"):
                    break
                if answer:
                    err = place(Path(answer), item) if Path(answer).exists() else f"no file {answer}"
                elif args.record:
                    err = record(item, args)
                else:
                    err = None if done(item) else (check_item(item) or "missing")
            if err is None:
                say("  ok")
                break
            say(f"  problem: {err}")
        if answer == "q":
            break
    left = sum(not done(i) for i in items)
    say(f"\n{len(items) - left} of {len(items)} done")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", choices=("suite", "detector", "noise"))
    ap.add_argument("--corpus", type=Path, default=ROOT / "data", help="suite corpus folder (as runner.py --corpus)")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    ap.add_argument("--dataset", type=Path, default=TRAINING / "detector" / "dataset")
    ap.add_argument("--noise-dir", type=Path, default=TRAINING / "wakeword" / "noise")
    ap.add_argument("--only", help="only items whose path or description contains this text")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--import-dir", type=Path)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--audio-cmd", default=AUDIO_CMD)
    ap.add_argument("--photo-cmd", default=PHOTO_CMD)
    args = ap.parse_args(argv)
    if args.plan == "suite":
        items = suite_items(args.corpus, args.manifest)
    elif args.plan == "detector":
        items = detector_items(TRAINING / "detector" / "capture_plan.csv", args.dataset)
    else:
        items = noise_items(TRAINING / "wakeword" / "noise_plan.csv", args.noise_dir)
    if args.only:
        items = [i for i in items if args.only in str(i.path) or args.only in i.what]
    try:
        return run(items, args)
    except (KeyboardInterrupt, EOFError):
        print("\nstopped; run the same command to continue")
        return 0


if __name__ == "__main__":
    sys.exit(main())
