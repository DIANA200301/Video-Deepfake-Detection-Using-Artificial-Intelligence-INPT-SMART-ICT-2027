"""Compute non-image perceptual descriptors in memory."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
RAW = BASE.parent / "data/raw/Celeb-DF"
AUDIT = BASE.parent / "02_dataset_validation"


def read(path: Path) -> list[dict]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def fingerprint(row: dict) -> list:
    """Return nine 144-bit low-frequency perceptual hashes."""
    path = RAW / row["video_id"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(path)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    targets = set(np.rint(np.linspace(.07, .93, 9)*(int(row["decoded"])-1)).astype(int))
    hashes = []
    try:
        for index in range(max(targets)+1):
            if not cap.grab():
                raise ValueError(path)
            if index in targets:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(path)
                small = cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                coeff = cv2.dct(gray.astype(np.float32))[:12, :12].flatten()
                coeff[0] = 0
                hashes.append(np.packbits(coeff > np.median(coeff)).tolist())
    finally:
        cap.release()
    return hashes


def collect(rows: list[dict]) -> np.ndarray:
    """Cache packed hashes by full content digest."""
    cache = BASE / "fingerprints.jsonl"
    data = {}
    with cache.open("a+b") as stream:
        stream.seek(0)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell()-len(line))
                break
            data.update(json.loads(line))
        todo = [r for r in rows if r["sha256"] not in data]
        with ThreadPoolExecutor(3) as pool:
            for i, (r, bits) in enumerate(zip(todo, pool.map(fingerprint, todo)), 1):
                data[r["sha256"]] = bits
                stream.write(json.dumps({r["sha256"]: bits}).encode()+b"\n")
                stream.flush()
                if i % 100 == 0:
                    print("Fingerprinted", i, "of", len(todo), flush=True)
    return np.array([data[r["sha256"]] for r in rows], dtype=np.uint8)


if __name__ == "__main__":
    print(collect(read(AUDIT / "dataset_analysis.csv")).shape)
