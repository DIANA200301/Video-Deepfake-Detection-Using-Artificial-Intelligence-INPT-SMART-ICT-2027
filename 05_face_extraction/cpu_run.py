"""Bound CPU concurrency while sharing a read-only detector and one checkpoint writer."""
from concurrent.futures import ThreadPoolExecutor
import time
import logging
from itertools import islice
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm
from detect_faces import (BASE, CFG, inventory, signature, restore, record, reusable,
                          save, load, write, json, np, cv2)


def main():
    sig = signature()
    if (BASE/"frozen.sha256").read_text().strip()!=sig:
        raise ValueError("Unapproved configuration")
    logging.basicConfig(filename=BASE/"execution.log",level=logging.INFO,format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = MTCNN(keep_all=True,min_face_size=CFG["min_face_size"],device="cpu").eval()
    start = time.monotonic()
    frames = inventory(False)
    workers = 6
    rows = []
    with (BASE/"checkpoint.jsonl").open("a+b") as stream, ThreadPoolExecutor(workers) as pool:
        cache = restore(stream)

        @torch.inference_mode()
        def process(batch):
            pending, results = [], []
            for f in batch:
                r = record(f,sig)
                old = cache.get(r["frame_path"],{})
                if reusable(old,r):
                    results.append(old)
                    continue
                results.append(r)
                try:
                    pending.append((r,load(f)))
                except Exception:
                    logging.exception("Read %s",r["frame_path"])
                    r["detection_status"]="input_error"
            if pending:
                try:
                    out = model.detect(np.stack([im for _,im in pending]),landmarks=True)
                    for (r,im),values in zip(pending,zip(*out),strict=True):
                        save(r,im,values)
                except Exception:
                    logging.exception("Batch %s",batch[0]["output_path"])
                    for r,_ in pending:
                        if not r["face_path"]:
                            r["detection_status"]="processing_error"
            return results

        batches = []
        for f in frames:
            if not batches or len(batches[-1])>=CFG["batch_size"] or batches[-1][0]["video_id"]!=f["video_id"]:
                batches.append([])
            batches[-1].append(f)
        for batch in tqdm(pool.map(process,batches),total=len(batches),mininterval=10):
            for r in batch:
                if cache.get(r["frame_path"]) is not r:
                    stream.write(json.dumps(r).encode()+b"\n")
            stream.flush()
            rows.extend(batch)
    write("face_metadata.csv",rows)
    write("failed_detections.csv",[r for r in rows if r["detection_status"]!="ok"])
    info = dict(seconds=time.monotonic()-start,device="cpu",workers=workers,signature=sig,processed=len(rows),
                reused=sum(cache.get(r["frame_path"]) is r for r in rows))
    (BASE/"runtime.json").write_text(json.dumps(info,indent=2))
    logging.info("%s",info)


if __name__=="__main__":
    main()
