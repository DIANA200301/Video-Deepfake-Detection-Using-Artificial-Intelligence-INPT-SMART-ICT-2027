"""Inventory local Celeb-DF paths and optionally decode selected videos."""
import argparse
import hashlib
import json
import csv
import logging
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import yaml

LABELS = {"Celeb-real": 1, "Celeb-synthesis": 0, "YouTube-real": 1}
Row = dict[str, str | int | float]


def inventory(root: Path) -> list[Row]:
    """Reject ambiguous official assignments before writing any manifest."""
    root = root.resolve()
    files = {}
    for source, label in LABELS.items():
        if (root / source).is_symlink():
            raise ValueError(source)
        paths = sorted((root / source).glob("*.mp4"))
        if not paths:
            raise ValueError(f"No videos in {source}")
        for path in paths:
            if not path.is_file() or path.is_symlink():
                raise ValueError(path)
            files[path.relative_to(root).as_posix()] = label
    test = set()
    lines = (root / "List_of_testing_videos.txt").read_text("utf-8-sig").splitlines()
    for line in lines:
        if not line.strip():
            continue
        label, name = line.split()
        if name in test or name not in files or str(files[name]) != label:
            raise ValueError(f"Duplicate, missing or mislabeled test entry {line}")
        test.add(name)
    if not test:
        raise ValueError("Empty test list")
    return [dict(video_id=name, source=name.split("/")[0], label=label,
                 partition="test" if name in test else "development",
                 status="unchecked", fps="", width="", height="", frames="",
                 decoded="", seconds="", sha256="", bytes="") for name, label in files.items()]


def inspect_video(path: Path, row: Row) -> None:
    """Stream frames and flag discrepancies with container metadata."""
    cap = cv2.VideoCapture()
    row["status"] = "unreadable"
    try:
        if not cap.open(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE, cv2.CAP_PROP_N_THREADS, 6]):
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        count = 0
        # FFmpeg grab decodes a frame without converting every image to BGR.
        while cap.grab():
            if not count:
                ok, frame = cap.retrieve()
                if not ok:
                    return
                row["height"], row["width"] = frame.shape[:2]
            count += 1
        row["decoded"] = count
        if not count:
            return
        if math.isfinite(fps) and fps > 0:
            row.update(fps=fps, seconds=count / fps)
        if math.isfinite(frames) and frames > 0:
            row["frames"] = frames
        if not row.get("fps") or not frames.is_integer() or frames <= 0 or (
                width, height) != (row["width"], row["height"]):
            row["status"] = "invalid_header"
        else:
            row["status"] = "ok" if count == frames else "count_mismatch"
    except (cv2.error, OSError) as exc:
        logging.warning("%s %s", path, exc)
    finally:
        cap.release()


def scan(root: Path, selected: list[Row], checkpoint: Path) -> None:
    """Resume by relative path and fresh content digest, preserving current assignments."""
    cache = {}
    with checkpoint.open("a+b") as stream:
        stream.seek(0)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            old = json.loads(line)
            cache[old["video_id"]] = old
        for i, row in enumerate(selected, 1):
            path = root / str(row["video_id"])
            old = cache.get(row["video_id"], {})
            try:
                row["bytes"] = path.stat().st_size
                with path.open("rb") as video:
                    row["sha256"] = hashlib.file_digest(video, "sha256").hexdigest()
            except OSError as exc:
                logging.error("%s", exc)
                row["status"] = "unreadable"
            if row["sha256"] and old.get("sha256") == row["sha256"] and old["status"] == "ok":
                row.update(old, partition=row["partition"], label=row["label"])
                continue
            if row["sha256"]:
                inspect_video(path, row)
            stream.write(json.dumps(row).encode() + b"\n")
            stream.flush()
            print(i, "/", len(selected), row["video_id"], row["status"], flush=True)


def main() -> None:
    """Create a separate CSV for each coverage level."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["inventory", "smoke", "full"], default="inventory")
    mode = parser.parse_args().mode
    config = yaml.safe_load(Path("dataset.yaml").read_text())
    root = Path("..") / Path(config["root"])
    rows = inventory(root)
    rng = random.Random(config["seed"])
    selected = []
    for source in LABELS:
        group = [r for r in rows if r["source"] == source]
        if mode == "smoke":
            selected.extend(rng.sample(group, config["sample_per_source"]))
        elif mode == "full":
            selected.extend(group)
    scan(root, selected, Path("checkpoint.jsonl"))
    output = Path("dataset_analysis.csv" if mode == "full" else mode + ".csv")
    temp = output.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output)
    print(Counter((r["partition"], r["label"]) for r in rows))


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent)
    main()
