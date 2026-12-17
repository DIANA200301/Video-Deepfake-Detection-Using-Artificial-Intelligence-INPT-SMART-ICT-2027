"""Run MTCNN on verified Phase 4 images and checkpoint each outcome."""
import argparse
import csv
import hashlib
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
import yaml

from align_faces import align, select, similarity
from check_environment import BASE, check

ROOT = BASE.parent
CFG = yaml.safe_load((BASE/"face_config.yaml").read_text())
FIELDS = ("video_id group_id partition label source frame_index timestamp frame_path face_path "
          "bounding_box facial_landmarks detection_confidence detection_status alignment_matrix "
          "candidate_count face_sha256 face_bytes frame_sha256 signature").split()


def sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def signature() -> str:
    files = ["face_config.yaml","detect_faces.py","align_faces.py","requirements.txt"]
    return sha(b"".join((BASE/f).read_bytes() for f in files))


def read(path: Path) -> list[dict]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(name: str, rows: list) -> None:
    path = BASE/name
    with path.with_suffix(".tmp").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def inventory(smoke: bool) -> list:
    """Cross-check all metadata without opening test images during development."""
    videos = {r["video_id"]:r for r in read(ROOT/"03_dataset_splitting/grouping_manifest.csv")}
    frames = read(ROOT/"04_frame_extraction/frame_metadata.csv")
    seen, groups, paths = set(), {}, set()
    for f in frames:
        v = videos[f["video_id"]]
        part = f["split"]
        key = (f["video_id"],f["frame_index"])
        expected = f"data/frames/{part}/{f['source']}/{Path(f['video_id']).stem}_{int(f['frame_index']):06}.png"
        if (part not in ("train","validation","test") or key in seen or expected in paths
                or expected != f["output_path"] or groups.setdefault(f["group_id"],part) != part
                or any(f[k] != v[k] for k in ("split","label","source","group_id"))):
            raise ValueError(key)
        seen.add(key)
        paths.add(expected)
    if len(frames) != 23760:
        raise ValueError("Incomplete Phase 4 manifest")
    if not smoke:
        return frames
    return [r for part in ("train","validation")
            for src in ("Celeb-real","Celeb-synthesis","YouTube-real")
            for r in [f for f in frames if f["split"]==part and f["source"]==src][10:100:20]]


def load(f: dict) -> np.ndarray:
    data = (ROOT/f["output_path"]).read_bytes()
    if sha(data) != f["png_sha256"]:
        raise ValueError("frame_hash_error")
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data,np.uint8),1),cv2.COLOR_BGR2RGB)


def record(f: dict, sig: str) -> dict:
    row = dict.fromkeys(FIELDS,"")
    row.update({k:f[k] for k in ("video_id","group_id","label","source","frame_index")})
    row.update(partition=f["split"],timestamp=f["timestamp_sec"],frame_path=f["output_path"],
               frame_sha256=f["png_sha256"],signature=sig)
    return row


def save(row: dict, rgb: np.ndarray, detection: tuple) -> None:
    boxes, scores, points = detection
    row["candidate_count"] = 0 if boxes is None else len(boxes)
    choice,status = select(boxes,scores,points,rgb.shape,CFG["confidence"])
    row["detection_status"] = status
    if choice is None:
        return
    box, score, pts = choice
    row.update(bounding_box=json.dumps(box.tolist()), facial_landmarks=json.dumps(pts.tolist()),
               detection_confidence=score)
    try:
        matrix = similarity(pts,CFG["margin"])
    except ValueError:
        row["detection_status"] = "unreliable_alignment"
        return
    crop = align(rgb,matrix)
    ok, png = cv2.imencode(".png",cv2.cvtColor(crop,cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok:
        raise OSError("PNG encoding failed")
    dest = ROOT/row["frame_path"].replace("data/frames/","data/faces/",1)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix(".partial")
    tmp.write_bytes(png)
    tmp.replace(dest)
    row.update(face_path=dest.relative_to(ROOT).as_posix(),alignment_matrix=json.dumps(matrix.tolist()),
               face_sha256=sha(png),face_bytes=png.size)


def reusable(old: dict, expected: dict) -> bool:
    if any(old.get(k)!=v for k,v in expected.items() if v!=""):
        return False
    if old.get("detection_status")!="ok":
        return old.get("detection_status") in {"no_face","below_threshold","invalid_geometry","unreliable_alignment"}
    try:
        if old["face_path"] != expected["frame_path"].replace("data/frames/","data/faces/",1):
            return False
        data = (ROOT/old["face_path"]).read_bytes()
        return sha(data)==old["face_sha256"] and cv2.imdecode(np.frombuffer(data,np.uint8),-1).shape==(224,224,3)
    except (KeyError,OSError,AttributeError,cv2.error):
        return False


def restore(stream) -> dict:
    stream.seek(0)
    cache = {}
    while line := stream.readline():
        if not line.endswith(b"\n"):
            stream.truncate(stream.tell()-len(line))
            break
        r = json.loads(line)
        cache[r["frame_path"]] = r
    return cache


def run(smoke: bool) -> None:
    sig = signature()
    if not smoke and (not (BASE/"frozen.sha256").exists() or (BASE/"frozen.sha256").read_text().strip()!=sig):
        raise SystemExit("Validate and visually accept development samples before full run")
    if not 1 <= CFG["batch_size"] <= 4 or not 0 <= CFG["confidence"] <= 1 or not 0 <= CFG["margin"] <= .5:
        raise ValueError(CFG)
    env = check()
    if not env["ready"]:
        raise SystemExit(env["error"])
    import torch
    from facenet_pytorch import MTCNN
    torch.set_num_threads(CFG["threads"])
    device = "cuda" if env["cuda"] and CFG["device"]!="cpu" else "cpu"
    model = MTCNN(keep_all=True,min_face_size=CFG["min_face_size"],device=device).eval()
    start = time.monotonic()
    frames = inventory(smoke)
    rows = []
    with (BASE/"checkpoint.jsonl").open("a+b") as stream, torch.inference_mode(), tqdm(total=len(frames)) as bar:
        cache = restore(stream)
        i = 0
        while i<len(frames):
            batch, pending = [], []
            first = frames[i]
            while i<len(frames) and len(batch)<CFG["batch_size"]:
                f = frames[i]
                if (f["width"],f["height"])!=(first["width"],first["height"]):
                    break
                i+=1
                row = record(f,sig)
                old = cache.get(row["frame_path"],{})
                if reusable(old,row):
                    rows.append(old)
                    continue
                rows.append(row)
                pending.append(row)
                try:
                    batch.append((row,load(f)))
                except Exception:
                    logging.exception("Read %s",row["frame_path"])
                    row["detection_status"]="input_error"
            if batch:
                try:
                    detections = model.detect(np.stack([rgb for _,rgb in batch]),landmarks=True)
                    for (row,rgb), values in zip(batch,zip(*detections),strict=True):
                        save(row,rgb,values)
                except Exception:
                    logging.exception("Batch failure at %s",first["output_path"])
                    for row,_ in batch:
                        if not row["face_path"]:
                            row["detection_status"]="processing_error"
                    if device=="cuda":
                        torch.cuda.empty_cache()
            for row in pending:
                stream.write(json.dumps(row).encode()+b"\n")
            stream.flush()
            bar.update(i-bar.n)
    prefix = "smoke_" if smoke else ""
    write(prefix+"face_metadata.csv",rows)
    write(prefix+"failed_detections.csv",[r for r in rows if r["detection_status"]!="ok"])
    info = dict(seconds=time.monotonic()-start,device=device,signature=sig,processed=len(rows),
                reused=sum(1 for r in rows if cache.get(r["frame_path"]) is r))
    (BASE/(prefix+"runtime.json")).write_text(json.dumps(info,indent=2))
    logging.info("%s",info)


if __name__=="__main__":
    logging.basicConfig(filename=BASE/"execution.log",level=logging.INFO,format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args().smoke)
