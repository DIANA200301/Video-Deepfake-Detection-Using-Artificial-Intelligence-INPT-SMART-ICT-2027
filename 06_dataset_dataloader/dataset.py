"""Lazy verified PNG dataset with immutable video assignments."""
import csv
import hashlib
import io
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
import yaml

from transforms import build

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
CFG = yaml.safe_load((BASE/"dataset_config.yaml").read_text())
PARTS = ("train", "validation", "test")


def records() -> dict:
    """Enforce Phase 3 provenance before selecting successful Phase 5 detections."""
    with (ROOT/"03_dataset_splitting/grouping_manifest.csv").open() as f:
        videos = {r["video_id"]:r for r in csv.DictReader(f) if r["split"] in PARTS}
    data = {p:[] for p in PARTS}
    seen, paths, groups, hashes = set(), set(), {}, {}
    with (ROOT/"05_face_extraction/face_metadata.csv").open() as stream:
        for r in csv.DictReader(stream):
            video, part = r["video_id"], r["partition"]
            v = videos[video]
            key = video, int(r["frame_index"])
            if (part != v["split"] or key in seen or
                    any(v[k]!=r[k] for k in ("label","group_id","source")) or
                    groups.setdefault(r["group_id"],part)!=part):
                raise ValueError(key)
            seen.add(key)
            if r["detection_status"] != "ok":
                continue
            path = f"data/faces/{part}/{r['source']}/{Path(video).stem}_{key[1]:06}.png"
            digest = r["face_sha256"]
            if path != r["face_path"] or path in paths or hashes.setdefault(digest,part)!=part:
                raise ValueError(path)
            paths.add(path)
            data[part].append(dict(video_id=video,partition=part,source=r["source"],
                group_id=r["group_id"],frame_index=key[1],timestamp=float(r["timestamp"]),
                label=int(r["label"]),face_path=path,face_sha256=digest))
    if {r["video_id"] for rows in data.values() for r in rows} != set(videos):
        raise ValueError("Video coverage changed")
    return data


def image(row: dict) -> Image.Image:
    """Check the exact bytes being decoded, including RGB mode and native size."""
    path = ROOT/row["face_path"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row["face_sha256"]:
        raise ValueError(f"SHA-256 mismatch {path}")
    with Image.open(io.BytesIO(raw)) as img:
        if (img.format,img.mode,img.size)!=("PNG","RGB",(224,224)):
            raise ValueError(path)
        img.load()
        return img.copy()


class FaceDataset(Dataset):
    """Return float32 CHW images and scalar int64 labels for cross entropy."""

    def __init__(self, partition: str, data=None, cfg=CFG):
        self.rows = (records() if data is None else data)[partition]
        self.transform = build(partition=="train",cfg)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        r = self.rows[index]
        return {**r, "image":self.transform(image(r)), "label":torch.tensor(r["label"],dtype=torch.long)}
