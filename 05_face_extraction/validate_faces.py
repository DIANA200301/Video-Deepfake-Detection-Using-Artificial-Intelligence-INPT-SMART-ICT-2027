"""Validate face records, render development previews and measure missingness."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from collections import Counter
import json
import cv2
import numpy as np

from detect_faces import BASE, ROOT, CFG, inventory, load, read, record, reusable, signature
from align_faces import similarity


def preview(pairs: list) -> None:
    """Show original detections and aligned crops for development review only."""
    tiles = []
    for f,r in pairs:
        if f["split"]=="test":
            raise ValueError("Test preview forbidden")
        image = cv2.cvtColor(load(f),cv2.COLOR_RGB2BGR)
        tile = np.zeros((260,640,3),np.uint8)
        if r["bounding_box"]:
            x,y,u,v = np.rint(json.loads(r["bounding_box"])).astype(int)
            cv2.rectangle(image,(x,y),(u,v),(0,255,0),2)
            for pt in np.rint(json.loads(r["facial_landmarks"])).astype(int):
                cv2.circle(image,tuple(pt),3,(0,255,255),-1)
        scale = min(400/image.shape[1],224/image.shape[0])
        small = cv2.resize(image,None,fx=scale,fy=scale)
        tile[:small.shape[0],:small.shape[1]]=small
        if r["face_path"]:
            tile[:224,416:]=cv2.imread(str(ROOT/r["face_path"]))
        cv2.putText(tile,r["video_id"]+" "+r["detection_status"],(5,248),0,.55,(255,255,255),1)
        tiles.append(tile)
    if not cv2.imwrite(str(BASE/"alignment_samples.png"),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])):
        raise OSError("preview")


def breakdown(rows: list, keys: tuple) -> dict:
    groups = {}
    for row in rows:
        name = "/".join(row[k] for k in keys)
        groups.setdefault(name,Counter())[row["detection_status"]]+=1
    return {k:dict(total=sum(c.values()),success=c["ok"],rate=c["ok"]/sum(c.values()),statuses=c)
            for k,c in groups.items()}


def validate(smoke: bool, accept=False) -> None:
    prefix = "smoke_" if smoke else ""
    rows = read(BASE/(prefix+"face_metadata.csv"))
    frames = inventory(smoke)
    sig = signature()
    runtime = json.loads((BASE/(prefix+"runtime.json")).read_text())
    if runtime["signature"]!=sig:
        raise ValueError("Changed configuration")
    paths = set()
    hashes = {}
    def verify(pair):
        f,r = pair
        if not reusable(r,record(f,sig)):
            raise ValueError(r["frame_path"])

    with ThreadPoolExecutor(4) as pool:
        for _ in tqdm(pool.map(verify,zip(frames,rows,strict=True)),total=len(rows),mininterval=10):
            pass
    for f,r in zip(frames,rows,strict=True):
        if r["detection_status"]!="ok":
            if r["face_path"]:
                raise ValueError(r)
            continue
        pts = np.array(json.loads(r["facial_landmarks"]))
        if (r["face_path"] in paths or float(r["detection_confidence"])<CFG["confidence"]
                or not np.allclose(similarity(pts,CFG["margin"]),json.loads(r["alignment_matrix"]))
                or hashes.setdefault(r["face_sha256"],r["partition"])!=r["partition"]):
            raise ValueError(r)
        paths.add(r["face_path"])
    if read(BASE/(prefix+"failed_detections.csv")) != [r for r in rows if r["detection_status"]!="ok"]:
        raise ValueError("Failure manifest")
    stats = dict(runtime=runtime,frames=len(rows),faces=len(paths),bytes=sum(int(r["face_bytes"] or 0) for r in rows))
    for keys in [("partition",),("label",),("source",),("partition","label"),("partition","source")]:
        stats["_".join(keys)] = breakdown(rows,keys)
    stats["failure_gap_fake_minus_real_pp"] = 100*(stats["label"]["1"]["rate"]-stats["label"]["0"]["rate"])
    stats["celebrity_failure_gap_pp"] = 100*(stats["source"]["Celeb-real"]["rate"]-stats["source"]["Celeb-synthesis"]["rate"])
    (BASE/(prefix+"face_statistics.json")).write_text(json.dumps(stats,indent=2))
    if smoke:
        preview(list(zip(frames,rows)))
        if any(s["success"]==0 for s in stats["partition_source"].values()):
            raise ValueError("No verified face in a development stratum")
        if accept:
            (BASE/"frozen.sha256").write_text(sig)
    else:
        canvas = np.full((540,900,3),255,np.uint8)
        for i,(key,counts) in enumerate(stats["partition_source"].items()):
            y = 40+i*55
            cv2.putText(canvas,key,(10,y),0,.58,(30,30,30),1)
            cv2.rectangle(canvas,(340,y-20),(340+int(400*counts["rate"]),y),(125,120,20),-1)
            cv2.putText(canvas,f"{counts['rate']:.2%}",(760,y),0,.65,(30,30,30),1)
        if not cv2.imwrite(str(BASE/"face_distribution.png"),canvas):
            raise OSError("chart")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--accept-visual",action="store_true")
    args = parser.parse_args()
    validate(args.smoke,args.accept_visual)
