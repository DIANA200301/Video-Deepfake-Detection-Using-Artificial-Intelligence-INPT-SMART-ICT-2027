"""Build source and visual components before a seeded development split."""
from collections import Counter, defaultdict
import csv
import random
from pathlib import Path

import numpy as np

from fingerprints import AUDIT, BASE, collect, read

PARTS = ("train", "validation", "test", "excluded")
SEED = 42


def write(name: str, rows: list[dict], fields=None) -> None:
    with (BASE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def family(name: str) -> str:
    """Use the first identity and clip suffix for the provisional source."""
    if name.startswith("YouTube-real/"):
        return name
    tokens = Path(name).stem.split("_")
    return f"Celeb-real/{tokens[0]}_{tokens[-1]}.mp4"


def distances(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For all pairs find the lowest mean Hamming distance at lags -2..2."""
    n = len(bits)
    best = np.full((n, n), 145., dtype=np.float32)
    lag = np.zeros((n, n), dtype=np.int8)
    for shift in range(3):
        width = 9-shift
        for i in range(n):
            start = i+1 if not shift else 0
            xor = bits[i, :width] ^ bits[start:, shift:]
            scores = np.bitwise_count(xor).sum(axis=(1, 2)) / width
            js = np.flatnonzero(scores < best[i, start:]) + start
            best[i, js] = best[js, i] = scores[js-start]
            lag[i, js], lag[js, i] = shift, -shift
    return best, lag


def evidence(rows: list[dict], bits: np.ndarray) -> tuple[list, list]:
    """Screen every pair and compare both filename hypotheses."""
    d, lag = distances(bits)
    index = {r["video_id"]: i for i, r in enumerate(rows)}
    links = Counter(r["synthetic"] for r in read(AUDIT / "candidate_links.csv"))
    checks = []
    for name, i in index.items():
        if not name.startswith("Celeb-synthesis/"):
            continue
        _, second, suffix = Path(name).stem.split("_")
        j = index[family(name)]
        k = index.get(f"Celeb-real/{second}_{suffix}.mp4")
        checks.append(dict(video_id=name, timing_candidates=links[name],
                           first_distance=round(float(d[i, j]), 3),
                           second_distance="" if k is None else round(float(d[i, k]), 3),
                           first_supported=int(d[i, j] <= 26)))
    pairs = [dict(left=rows[i]["video_id"], right=rows[j]["video_id"],
                  distance=round(float(d[i, j]), 3), lag=int(lag[i, j]))
             for i, j in zip(*np.where(np.triu(d <= 22, 1)))]
    return checks, pairs


def components(rows: list[dict], pairs: list) -> None:
    """Merge path families, exact duplicates and visual links transitively."""
    parent = {r["video_id"]: r["video_id"] for r in rows}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    hashes = {}
    for r in rows:
        name = r["video_id"]
        r["family"] = family(name)
        join(name, r["family"])
        join(name, hashes.setdefault(r["sha256"], name))
    for pair in pairs:
        join(pair["left"], pair["right"])
    for r in rows:
        r["group_id"] = root(r["video_id"])


def choose(groups: dict, seed: int) -> set:
    """Search whole-group assignments minimizing source and total residuals."""
    rng = random.Random(seed)
    names = sorted(groups)
    sizes = {g: Counter(r["source"] for r in groups[g]) for g in names}
    totals = Counter(r["source"] for g in names for r in groups[g])
    target = sum(totals.values()) / 5
    best = float("inf")
    selected = set()
    for _ in range(4000):
        rng.shuffle(names)
        count = Counter()
        for i, g in enumerate(names):
            count.update(sizes[g])
            n = sum(count.values())
            if n >= target - 5:
                score = (n-target)**2 + sum((count[s]-v/5)**2 for s, v in totals.items())
                if score < best:
                    best, selected = score, set(names[:i+1])
            if n > target + 5:
                break
    return selected


def assign(rows: list[dict], pairs: list, seed: int = SEED) -> None:
    """Lock test membership and reserve every linked development video."""
    components(rows, pairs)
    locked = defaultdict(list)
    for r in rows:
        if r["partition"] == "test":
            locked[r["group_id"]].append(r["video_id"])
    eligible = defaultdict(list)
    for r in rows:
        g = r["group_id"]
        r.update(reason="", related_test="")
        if r["partition"] == "test":
            r["split"] = "test"
        elif g in locked:
            r.update(split="excluded", reason="component touches test", related_test=";".join(locked[g]))
        else:
            eligible[g].append(r)
    val = choose(eligible, seed)
    for g, members in eligible.items():
        for r in members:
            r["split"] = "validation" if g in val else "train"


def filename(part: str) -> str:
    return "excluded_videos.csv" if part == "excluded" else part + ".csv"


def main() -> None:
    rows = read(AUDIT / "dataset_analysis.csv")
    checks, pairs = evidence(rows, collect(rows))
    write("family_checks.csv", checks)
    write("visual_pairs.csv", pairs, ["left", "right", "distance", "lag"])
    assign(rows, pairs)
    write("grouping_manifest.csv", rows)
    for part in PARTS:
        write(filename(part), [r for r in rows if r["split"] == part], list(rows[0]))
    print(Counter(r["split"] for r in rows), len(pairs), "visual links")


if __name__ == "__main__":
    main()
