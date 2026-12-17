"""Freeze validation-derived choices before reading any official test pixels."""
import argparse
import csv
import json
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from inference import (BASE,ROOT,MODELS,CFG,E,D,LOCK,FaceDataset,records,sha,load_model,Predictor)
from metrics import metrics,videos,calibration,intervals

SPLIT=ROOT/"03_dataset_splitting"
RAW=ROOT/"data/raw/Celeb-DF"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name,data):
    (BASE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def write(name,rows,fields=None):
    with (BASE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inventory():
    data=records()
    locked={(name,int(lab)) for lab,name in (x.split() for x in
            (RAW/"List_of_testing_videos.txt").read_text().splitlines() if x.strip())}
    counts=Counter((r["video_id"],r["label"]) for r in data["test"])
    if len(locked)!=100 or set(counts)!=locked or set(counts.values())!={20}:
        raise ValueError("Official protocol mismatch")
    if len({r["group_id"] for r in data["test"]})!=42:
        raise ValueError("Unexpected grouping")
    return data


def freeze():
    data=inventory()
    files=[RAW/"List_of_testing_videos.txt",SPLIT/"grouping_manifest.csv",SPLIT/"test.csv",
           ROOT/"04_frame_extraction/extract_frames.py",ROOT/"04_frame_extraction/extraction_config.yaml",
           ROOT/"05_face_extraction/face_metadata.csv",ROOT/"05_face_extraction/face_config.yaml",
           ROOT/"05_face_extraction/align_faces.py",ROOT/"06_dataset_dataloader/transforms.py",
           ROOT/"06_dataset_dataloader/dataset.py",ROOT/"06_dataset_dataloader/dataset_config.yaml",
           BASE/"evaluation_config.yaml",BASE/"deployment_config.yaml",BASE/"inference.py",
           BASE/"metrics.py",BASE/"evaluate_test.py"]
    if D["threshold"]!=E["primary_threshold"] or D["model"]!=E["candidate"]:
        raise ValueError("Deployment mismatch")
    auc={}
    for name,path in MODELS.items():
        files.extend(path/f for f in ("best_model.pth","last_checkpoint.pth","model.py",
                                      "training_config.yaml","training_statistics.json","validation_predictions.csv"))
        stats=json.loads((path/"training_statistics.json").read_text())
        for filename,digest in stats["hashes"].items():
            if filename.startswith(("03_","05_","06_")) and sha(ROOT/filename)!=digest:
                raise ValueError(filename)
        best=torch.load(path/"best_model.pth",weights_only=True,map_location="cpu")
        # Only the two trusted local training archives contain Python RNG objects.
        last=torch.load(path/"last_checkpoint.pth",weights_only=False,map_location="cpu")
        embedded=last["best_state" if name=="CNN" else "best"]
        if not (best["epoch"]==embedded["epoch"]==stats["best_epoch"] and
                best["threshold"]==E["primary_threshold"] and
                best["model"].keys()==embedded["model"].keys() and
                all(torch.equal(v,embedded["model"][k]) for k,v in best["model"].items())):
            raise ValueError(name)
        val=read(path/"validation_predictions.csv")
        for r,stored,f in zip(val,best["validation"],data["validation"],strict=True):
            if (r["video_id"],int(r["frame_index"]),int(r["label"]),float(r["score"]))!=(
                    f["video_id"],f["frame_index"],f["label"],stored["score"]):
                raise ValueError("Validation mismatch")
            r.update(label=int(r["label"]),score=float(r["score"]),source=f["source"])
        auc[name]=metrics(videos(val),E["primary_threshold"])["roc_auc"]
        if not np.isclose(auc[name],best["auc"]):
            raise ValueError("AUC mismatch")
        if name!="CNN" and stats["separate_validation_threshold"]!=E["secondary_threshold"]:
            raise ValueError("Threshold mismatch")
    if max(auc,key=auc.get)!=E["candidate"]:
        raise ValueError("Candidate mismatch")
    lock=dict(evaluation=E,deployment=D,validation_auc=auc,files={str(f.relative_to(ROOT)):sha(f) for f in files})
    if LOCK.exists() and lock!=json.loads(LOCK.read_text()):
        raise ValueError("Protocol changed")
    if not LOCK.exists():
        save(LOCK.name,lock)
    print("Frozen",sha(LOCK),auc)


def check():
    lock=json.loads(LOCK.read_text())
    for f,h in lock["files"].items():
        if sha(ROOT/f)!=h:
            raise ValueError("Changed "+f)


def sync():
    if DEVICE=="cuda":
        torch.cuda.synchronize()


def resources():
    gpu=DEVICE=="cuda"
    return dict(cpu_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None)


@torch.inference_mode()
def smoke():
    check()
    data=inventory()
    ds=FaceDataset("validation",data)
    samples=[next(i for i,r in enumerate(ds.rows) if r["source"]==s)
             for s in ("Celeb-real","Celeb-synthesis","YouTube-real")]
    x=torch.stack([ds[samples[i%3]]["image"] for i in range(E["batch_size"])]).to(DEVICE)
    bench=dict(device=DEVICE,torch=torch.__version__,batch_size=len(x),lock=sha(LOCK),models={})
    for name,path in MODELS.items():
        if DEVICE=="cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        model=load_model(name,DEVICE)
        sync()
        load=time.perf_counter()-start
        for _ in range(3):
            out=model(x)
        if out.shape!=(len(x),2) or not torch.isfinite(out).all():
            raise ValueError(name)
        sync()
        times=[]
        for _ in range(20):
            start=time.perf_counter()
            model(x)
            sync()
            times.append(1000*(time.perf_counter()-start))
        bench["models"][name]=dict(load_s=load,checkpoint_bytes=(path/"best_model.pth").stat().st_size,
             median_batch_ms=float(np.median(times)),p95_batch_ms=float(np.percentile(times,95)),
             ms_per_image=float(np.mean(times)/len(x)),images_s=float(1000*len(x)/np.mean(times)),**resources())
        del model
    start=time.perf_counter()
    engine=Predictor(DEVICE)
    bench["engine_init_s"]=time.perf_counter()-start
    result=[]
    for i in samples:
        name=ds.rows[i]["video_id"]
        start=time.perf_counter()
        pred=engine.predict(RAW/name)
        if pred["status"]!="ok":
            raise ValueError(pred)
        result.append(dict(video=name,seconds=time.perf_counter()-start,**pred))
    bench.update(pipeline=result,video_s=len(result)/sum(r["seconds"] for r in result),**resources())
    save("inference_benchmark.json",bench)
    print(bench)


@torch.inference_mode()
def evaluate():
    check()
    if json.loads((BASE/"inference_benchmark.json").read_text())["lock"]!=sha(LOCK):
        raise ValueError("Development smoke required")
    data=inventory()
    ds=FaceDataset("test",data)
    models={k:load_model(k,DEVICE) for k in MODELS}
    rows={k:[] for k in models}
    for start in range(0,len(ds),E["batch_size"]):
        batch=[ds[i] for i in range(start,min(len(ds),start+E["batch_size"]))]
        x=torch.stack([r.pop("image") for r in batch]).to(DEVICE)
        for name,model in models.items():
            scores=model(x).softmax(1)[:,0].tolist()
            if not np.isfinite(scores).all():
                raise ValueError(name)
            for f,p in zip(batch,scores,strict=True):
                rows[name].append(dict(model=name,video_id=f["video_id"],source=f["source"],group_id=f["group_id"],
                       label=int(f["label"]),frame_index=f["frame_index"],face_path=f["face_path"],score=p))
        if start%400==0:
            print("Verified test face",start+len(batch),flush=True)
    save("scores.json",dict(lock=sha(LOCK),rows=rows))
    analyze(rows)


def analyze(rows):
    comparison,errors,predictions=[],[],[]
    stats=dict(lock=sha(LOCK),device=DEVICE,experiments={})
    for model,experiment,cut in [("CNN","primary",E["primary_threshold"]),
                                  (E["candidate"],"primary",E["primary_threshold"]),
                                  (E["candidate"],"secondary",E["secondary_threshold"])]:
        frames=rows[model]
        vids=videos(frames)
        name=model+"_"+experiment
        result=dict(coverage=len(vids)/100,threshold=cut,sources={})
        for level,items in (("frame",frames),("video",vids)):
            m=metrics(items,cut)
            comparison.append(dict(model=model,experiment=experiment,threshold=cut,level=level,**m))
            result[level]=dict(metrics=m,calibration=calibration(items,E["calibration_bins"]),
                               bootstrap=intervals(items,cut,E))
        for s in sorted({r["source"] for r in vids}):
            group=[v for v in vids if v["source"]==s]
            n=sum(int(v["score"]<cut)!=v["label"] for v in group)
            result["sources"][s]=dict(n=len(group),errors=n,correct_rate=1-n/len(group))
        for v in vids:
            if int(v["score"]<cut)!=v["label"]:
                errors.append(dict(experiment=experiment,model=model,threshold=cut,**v,
                                   error="FN" if v["label"]==0 else "FP"))
        stats["experiments"][name]=result
        if experiment=="primary":
            scores={v["video_id"]:v["score"] for v in vids}
            for f in frames:
                p=scores[f["video_id"]]
                extra=model==E["candidate"]
                predictions.append(dict(**f,video_score=p,frame_prediction=int(f["score"]<cut),
                        video_prediction=int(p<cut),secondary_frame=int(f["score"]<E["secondary_threshold"]) if extra else "",
                        secondary_video=int(p<E["secondary_threshold"]) if extra else ""))
        print(name,result["video"]["metrics"],flush=True)
    write("test_predictions.csv",predictions)
    write("model_comparison.csv",comparison)
    write("error_analysis.csv",errors,["experiment","model","threshold","video_id","group_id","source","label","score","frames","error"])
    save("test_statistics.json",stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["freeze","smoke","evaluate"])
    torch.set_num_threads(E["cpu_threads"])
    {"freeze":freeze,"smoke":smoke,"evaluate":evaluate}[parser.parse_args().step]()
