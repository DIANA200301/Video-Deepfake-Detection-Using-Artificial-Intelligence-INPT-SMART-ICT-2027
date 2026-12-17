"""Check consistency of the completed local audit without decoding again."""
import csv
import json
import re
from collections import Counter
from pathlib import Path


def verify() -> None:
    """Fail on a missing path, changed test membership or inconsistent metrics."""
    with Path("dataset_analysis.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads(Path("dataset_statistics.json").read_text())
    root = Path("../data/raw/Celeb-DF")
    actual = {p.relative_to(root).as_posix() for p in root.glob("*/*.mp4")}
    assert len(rows) == len(actual) == summary["total"] == 1203
    assert {r["video_id"] for r in rows} == actual
    test = {tuple(line.split()) for line in (root / "List_of_testing_videos.txt").read_text().splitlines()
            if line.strip()}
    assert {(r["label"], r["video_id"]) for r in rows if r["partition"] == "test"} == test
    assert Counter(r["label"] for r in rows) == {"0": 795, "1": 408}
    assert Counter(r["status"] for r in rows) == summary["status"]
    for r in rows:
        assert r["status"] in {"ok", "invalid_header", "count_mismatch", "unreadable"}
        assert re.fullmatch("[0-9a-f]{64}", r["sha256"]), r["video_id"]
        if r["status"] == "ok":
            assert int(r["decoded"]) == float(r["frames"]) > 0
            assert float(r["fps"]) > 0 and int(r["height"]) > 0 and int(r["width"]) > 0
    assert len({r["sha256"] for r in rows}) == summary["overlap"]["unique_hashes"]
    print("Verified coverage, local test membership, labels, hashes and summary consistency.")


if __name__ == "__main__":
    verify()
