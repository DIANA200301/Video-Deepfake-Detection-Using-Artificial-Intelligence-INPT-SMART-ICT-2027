"""Bounded, resumable lossless sampling of validated videos."""
import argparse
import csv
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SPLITS = ROOT / "03_dataset_splitting"
CONFIG = yaml.safe_load((BASE / "extraction_config.yaml").read_text())
N = CONFIG["frames_per_video"]
PARTS = ("train", "validation", "test")
FIELDS = "split source video_id original_path label group_id frame_index timestamp_sec width height output_path png_bytes png_sha256 pixel_sha256".split()


def read(path: Path) -> list[dict]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def manifests(smoke=False) -> list[dict]:
    """Reject inconsistent manifests before opening any video."""
    master = read(SPLITS / "grouping_manifest.csv")
    excluded = read(SPLITS / "excluded_videos.csv")
    blocked = {r["video_id"] for r in excluded}
    if len(blocked) != 15 or len({r["video_id"] for r in master}) != 1203:
        raise ValueError("Unexpected Phase 3 inventory")
    rows, groups, hashes = [], {}, {}
    for part, count in zip(PARTS, (870, 218, 100)):
        group = read(SPLITS / (part+".csv"))
        if len(group) != count or group != [r for r in master if r["split"] == part]:
            raise ValueError(part)
        for r in group:
            name = Path(r["video_id"])
            if (str(name) in blocked or name.parts != (r["source"], name.name)
                    or name.suffix != ".mp4" or r["source"] not in
                    ("Celeb-real", "Celeb-synthesis", "YouTube-real")
                    or groups.setdefault(r["group_id"], part) != part
                    or hashes.setdefault(r["sha256"], part) != part):
                raise ValueError(r)
        rows.extend(group)
    if smoke:
        return [next(r for r in rows if r["split"] == part and r["source"] == source)
                for part in PARTS[:2] for source in ("Celeb-real", "Celeb-synthesis", "YouTube-real")]
    return rows


def indices(total: int, requested: int) -> list[int]:
    """Sample rounded positions including endpoints, never repeat an index."""
    if total <= 0 or requested <= 0:
        raise ValueError("Invalid sample size")
    if requested == 1:
        return [total//2]
    return np.rint(np.linspace(0, total-1, min(total, requested))).astype(int).tolist()


def describe(r: dict, i: int) -> dict:
    row = {k:r[k] for k in ("split","source","video_id","label","group_id","width","height")}
    row.update(original_path="data/raw/Celeb-DF/"+r["video_id"], frame_index=i,
               timestamp_sec=round(i/float(r["fps"]), 9),
               output_path=f"data/frames/{r['split']}/{r['source']}/{Path(r['video_id']).stem}_{i:06}.png")
    return row


def digest(data) -> str:
    return hashlib.sha256(data).hexdigest()


def valid(path: Path, record: dict) -> bool:
    """Verify the exact PNG previously written from decoded pixels."""
    try:
        return digest(path.read_bytes()) == record["png_sha256"]
    except (OSError, KeyError):
        return False


def extract(r: dict, previous: dict) -> list[dict]:
    """Decode sequentially up to the last missing frame, one image at a time."""
    if r["split"] not in PARTS:
        raise ValueError("Excluded video")
    targets = [describe(r, i) for i in indices(int(r["decoded"]), N)]
    path = ROOT / targets[0]["original_path"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != r["sha256"]:
            raise ValueError(f"Source changed {path}")
    result, missing = {}, {}
    for row in targets:
        i = row["frame_index"]
        old = previous.get(row["output_path"], {})
        if all(old.get(k) == v for k,v in row.items()) and valid(ROOT/row["output_path"], old):
            result[i] = old
        else:
            missing[i] = row
    if missing:
        (ROOT / targets[0]["output_path"]).parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
        try:
            for i in range(max(missing)+1):
                if not cap.grab():
                    raise ValueError(f"Decode failure at {i}")
                if i not in missing:
                    continue
                row = missing[i]
                ok, frame = cap.retrieve()
                if not ok or frame.shape != (int(r["height"]), int(r["width"]), 3):
                    raise ValueError(f"Invalid image at {i}")
                ok, png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise ValueError("Encoding failed")
                out = ROOT / row["output_path"]
                tmp = out.with_suffix(".partial")
                tmp.write_bytes(png)
                tmp.replace(out)
                row.update(png_bytes=png.size, png_sha256=digest(png), pixel_sha256=digest(frame))
                result[i] = row
        finally:
            cap.release()
    return [result[i] for i in sorted(result)]


def restore(stream) -> dict:
    """Ignore a torn final checkpoint and reuse previously committed images."""
    stream.seek(0)
    saved = {}
    while line := stream.readline():
        if not line.endswith(b"\n"):
            stream.truncate(stream.tell()-len(line))
            break
        for record in json.loads(line):
            saved[record["output_path"]] = record
    return saved


def main(smoke: bool) -> None:
    logging.basicConfig(filename=BASE/"execution.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    rows = manifests(smoke)
    workers = CONFIG["workers"]
    if not 1 <= workers <= 3 or type(N) is not int or N < 1:
        raise ValueError(CONFIG)
    logging.info("Start smoke=%s config=%s", smoke, CONFIG)
    records, failed = [], []
    with (BASE/"checkpoint.jsonl").open("a+b") as stream:
        previous = restore(stream)
        with ThreadPoolExecutor(workers) as pool:
            jobs = [(r,pool.submit(extract,r,previous)) for r in rows]
            for r,job in tqdm(jobs, unit="video", mininterval=5):
                try:
                    batch = job.result()
                except Exception:
                    logging.exception("Failed %s", r["video_id"])
                    failed.append(r["video_id"])
                    continue
                if any(previous.get(x["output_path"]) != x for x in batch):
                    stream.write(json.dumps(batch).encode()+b"\n")
                    stream.flush()
                records.extend(batch)
                logging.info("%s %s %s frames",r["split"],r["video_id"],len(batch))
    dest = BASE/("smoke.csv" if smoke else "frame_metadata.csv")
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    dest.with_suffix(".tmp").replace(dest)
    logging.info("Frames %d failed %s",len(records),failed)
    if failed:
        raise SystemExit(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
