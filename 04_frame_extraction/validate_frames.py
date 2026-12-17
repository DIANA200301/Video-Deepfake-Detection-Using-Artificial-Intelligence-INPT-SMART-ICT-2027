"""Audit expected metadata, decoded pixel hashes and split isolation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os

from extract_frames import BASE, ROOT, N, PARTS, describe, digest, indices, manifests, read
import cv2
import numpy as np
from tqdm import tqdm


def verify(row: dict) -> None:
    """Read a PNG back and compare both encoded and decoded content."""
    data = (ROOT / row["output_path"]).read_bytes()
    if len(data) != int(row["png_bytes"]) or digest(data) != row["png_sha256"]:
        raise ValueError(row["output_path"])
    img = cv2.imdecode(np.frombuffer(data,np.uint8), cv2.IMREAD_UNCHANGED)
    if (img is None or img.shape != (int(row["height"]),int(row["width"]),3)
            or digest(img) != row["pixel_sha256"]):
        raise ValueError(row["output_path"])


def plots(rows: list, counts: dict) -> None:
    os.environ["MPLCONFIGDIR"] = str(BASE)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,3, figsize=(10,4.8), layout="constrained")
    for ax, row in zip(axes.flat, read(BASE/"smoke.csv")[N//2::N]):
        ax.imshow(cv2.imread(str(ROOT / row["output_path"]))[:,:,::-1])
        ax.set_title(f"{row['split']} • {row['video_id']} • {row['frame_index']}",fontsize=8)
        ax.axis("off")
    fig.savefig(BASE/"frame_samples.png",dpi=110)
    plt.close(fig)
    if "test" in counts:
        fig, ax = plt.subplots(figsize=(7,4),layout="constrained")
        for offset, label, color in [(-.18,"0","#bd5736"),(.18,"1","#167877")]:
            bars = ax.bar(np.arange(3)+offset,[counts[p][label] for p in PARTS],.36,
                          label="FAKE" if label=="0" else "REAL", color=color)
            ax.bar_label(bars)
        ax.set_xticks(range(3),PARTS)
        ax.legend()
        ax.set_title("Verified native-resolution PNG frames")
        ax.margins(y=.15)
        fig.savefig(BASE/"frame_distribution.png",dpi=140)
        plt.close(fig)


def validate(smoke: bool) -> None:
    videos = manifests(smoke)
    rows = read(BASE/("smoke.csv" if smoke else "frame_metadata.csv"))
    counts, owners, paths = {}, {}, set()
    idx = 0
    conflicts = []
    for r in videos:
        for i in indices(int(r["decoded"]), N):
            expected = describe(r,i)
            row = rows[idx]
            idx += 1
            if any(row[k] != str(v) for k,v in expected.items()) or row["output_path"] in paths:
                raise ValueError(row)
            paths.add(row["output_path"])
            h = row["pixel_sha256"]
            old = owners.setdefault(h,row)
            if old["split"] != row["split"]:
                conflicts.append([old["output_path"],row["output_path"]])
            counts.setdefault(row["split"],Counter())[row["label"]] += 1
    if idx != len(rows):
        raise ValueError("Unexpected metadata rows")
    with ThreadPoolExecutor(3) as pool:
        for _ in tqdm(pool.map(verify, rows), total=len(rows),mininterval=15):
            pass
    stats = dict(videos=len(videos), frames=len(rows), labels=counts,
                 png_bytes=sum(int(r["png_bytes"]) for r in rows),
                 unique_pixel_hashes=len(owners), cross_split_pixels=conflicts)
    if not smoke:
        actual = {str(p.relative_to(ROOT)) for p in (ROOT/"data/frames").glob("*/*/*.png")}
        stats["unlisted_pngs"] = sorted(actual-paths)
        (BASE/"extraction_statistics.json").write_text(json.dumps(stats,indent=2)+"\n")
    plots(rows,counts)
    print(str(stats)[:500])
    if conflicts or stats.get("unlisted_pngs"):
        raise ValueError("See statistics for isolation or inventory issues")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    validate(parser.parse_args().smoke)
