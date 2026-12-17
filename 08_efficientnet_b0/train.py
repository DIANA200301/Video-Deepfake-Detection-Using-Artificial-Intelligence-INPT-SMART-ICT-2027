"""Guarded CUDA training or a small development-only smoke run."""
import argparse
import gc
import hashlib
import json
import logging
import os
import platform
from importlib.metadata import version
import random
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.dont_write_bytecode = True
import numpy as np
import torch
import torchvision
import yaml
from torch.utils.data import DataLoader

from evaluate import BASE, csv_out, evaluate, export, predictions
from metrics import levels
from model import pretrained, weight_file

ROOT = BASE.parent
SIX = ROOT/"06_dataset_dataloader"
sys.path.insert(0,str(SIX))
from dataset import CFG, FaceDataset, records
from dataloader import _CopiedBatch, seed_worker

CONFIG = yaml.safe_load((BASE/"training_config.yaml").read_text())
LAST = BASE/"last_checkpoint.pth"
BEST = BASE/"best_model.pth"


def hashes() -> dict:
    files = [ROOT/"05_face_extraction/face_metadata.csv",
             *(ROOT/"03_dataset_splitting"/(p+".csv") for p in ("train","validation","grouping_manifest")),
             *(SIX/n for n in ("dataset_config.yaml","transforms.py","dataset.py","dataloader.py")),
             *(BASE/n for n in ("train.py","metrics.py","model.py","evaluate.py"))]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def development(smoke: bool) -> dict:
    """Only retain development rows. Smoke uses two frames from each sampled video."""
    data = records()
    del data["test"]
    if smoke:
        for part,n in (("train",8),("validation",4)):
            subset = []
            for label in (0,1):
                candidates = [r for r in data[part] if r["label"]==label]
                videos = sorted({r["video_id"] for r in candidates})
                for v in random.Random(CONFIG["seed"]).sample(videos,n):
                    subset.extend([r for r in candidates if r["video_id"]==v][:2])
            data[part] = subset
    return data


def make_loaders(data: dict, cfg: dict) -> dict:
    workers = cfg["num_workers"]
    extra = dict(multiprocessing_context="spawn",collate_fn=_CopiedBatch,timeout=90) if workers else {}
    return {p:DataLoader(FaceDataset(p,data,CFG),batch_size=cfg["batch_size"],shuffle=p=="train",
             generator=torch.Generator().manual_seed(cfg["seed"]+i),num_workers=workers,
             pin_memory=torch.cuda.is_available(),worker_init_fn=seed_worker,drop_last=False,**extra)
            for i,p in enumerate(("train","validation"))}


def atomic(state: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(path)


def snapshot(model,opt,sched,scaler,loaders,**state) -> dict:
    return dict(**state,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                scaler=scaler.state_dict(),python=random.getstate(),numpy=np.random.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                generators={p:l.generator.get_state() for p,l in loaders.items()})


def restore(state,model,opt,sched,scaler,loaders) -> None:
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    for p,l in loaders.items():
        l.generator.set_state(state["generators"][p])


def seed(n: int) -> None:
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def memory() -> dict:
    gpu = torch.cuda.is_available()
    return dict(main_peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None)


def epoch(model,loader,opt,scaler,loss_fn,device,amp,probe=False) -> tuple:
    model.train()
    output = []
    for i,b in enumerate(loader):
        if set(b["partition"])!={"train"}:
            raise ValueError("Unexpected data")
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(b["image"].to(device,non_blocking=True))
            loss = loss_fn(logits,b["label"].to(device,non_blocking=True))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if probe:
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
                raise FloatingPointError("Invalid gradients")
        scaler.step(opt)
        scaler.update()
        if probe:
            return [],float(loss.detach())
        output.extend(predictions(b,logits))
        if (i+1)%100==0:
            logging.info("Batch %d/%d",i+1,len(loader))
    return output,levels(output,CUT)


from importlib import import_module
import csv
from evaluate import latency, comparison
from metrics import aggregate, threshold
from model import Transfer

P7 = ROOT/"07_baseline_cnn"
REF = json.loads((P7/"training_statistics.json").read_text())
CUT = REF["threshold"]


def reference() -> dict:
    """Recompute the baseline from its validation scores, checking its provenance."""
    if REF["mode"]!="full":
        raise ValueError("Need completed Phase 7")
    for name,expected in REF["hashes"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Phase 7 input changed: {name}")
    with (P7/"validation_predictions.csv").open() as stream:
        rows = [dict(video_id=r["video_id"],label=int(r["label"]),score=float(r["score"]))
                for r in csv.DictReader(stream)]
    metrics = levels(rows,CUT)
    if len(rows)!=4360 or len(aggregate(rows))!=218 or not np.isclose(metrics["video_roc_auc"],REF["video_auc"]):
        raise ValueError("Baseline predictions inconsistent")
    with (P7/"training_history.csv").open() as f:
        history = list(csv.DictReader(f))
    return dict(model="CNN",status="measured",threshold=CUT,parameters=REF["trainable"],
                training_seconds=sum(float(h["seconds"]) for h in history),
                peak_allocated_mib=max(float(h["allocated_peak_mib"]) for h in history),
                peak_reserved_mib=max(float(h["reserved_peak_mib"]) for h in history),
                checkpoint_bytes=(P7/"best_model.pth").stat().st_size,ms_per_image=None,**metrics)


def blocks(stage: str,n: int) -> int:
    return 0 if stage=="A" else max(v for k,v in CONFIG["unfreeze"].items() if k<=n)


def setup(model,stage):
    """Register all future parameters up front so later unfreezing preserves Adam state."""
    groups = [dict(params=model.classifier.parameters(),lr=CONFIG["lr_a" if stage=="A" else "head_lr_b"])]
    if stage=="B":
        groups.append(dict(params=model.features.parameters(),lr=CONFIG["backbone_lr_b"]))
    opt = torch.optim.AdamW(groups,weight_decay=CONFIG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=2,threshold=0)
    return opt,sched,torch.cuda.amp.GradScaler(enabled=CONFIG["amp"],init_scale=1024.)


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def smoke(cfg: dict) -> dict:
    """Probe actual AMP updates at every freeze depth, discarding all trial states."""
    seed(cfg["seed"])
    model = pretrained().cuda()
    data = development(True)
    batches = make_loaders(data,cfg)
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for stage,n in [("A",1)]+[("B",n) for n in CONFIG["unfreeze"]]:
        model.unfreeze(blocks(stage,n))
        opt,_,scaler = setup(model,stage)
        before = model.classifier[1].weight.detach().clone()
        _,loss = epoch(model,batches["train"],opt,scaler,torch.nn.CrossEntropyLoss(),"cuda",True,True)
        if torch.equal(before,model.classifier[1].weight):
            raise RuntimeError("No optimizer update")
        losses.append(loss)
    scores = evaluate(model,batches["validation"],"cuda",True)
    levels(scores,CUT)
    return dict(losses=losses,validation_frames=len(scores),**memory())


def fingerprint() -> dict:
    files = hashes()
    for p in (P7/"metrics.py",P7/"validation_predictions.csv",P7/"training_statistics.json",
              P7/"best_model.pth",BASE/"training_config.yaml",weight_file()):
        files[p.name if p==weight_file() else str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files


def schedule(model: Transfer) -> dict:
    result = {}
    for count in [0,*CONFIG["unfreeze"].values()]:
        model.unfreeze(count)
        result[count]=model.counts()
    model.unfreeze(0)
    return result


def fit(model,data,cfg,inputs,probe,resume):
    seed(cfg["seed"])
    loaders = make_loaders(data,cfg)
    history,stale,best = [],0,None
    stage,n = "A",0
    if resume:
        state = torch.load(LAST,map_location="cpu",weights_only=False)
        if state["config"]!=cfg or state["inputs"]!=inputs:
            raise ValueError("Resume inputs differ")
        history,stale,best,stage,n = (state[k] for k in ("history","stale","best","stage","n"))
    opt,sched,scaler = setup(model,stage)
    if resume:
        restore(state,model,opt,sched,scaler,loaders)
    while True:
        if n>=cfg["epochs_"+stage.lower()] or stale>=cfg["patience"]:
            if stage=="B":
                break
            logging.info("Stage B starts from A epoch %s",best["epoch"])
            model.load_state_dict(best["model"])
            stage,n,stale = "B",0,0
            opt,sched,scaler = setup(model,stage)
        n+=1
        model.unfreeze(blocks(stage,n))
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        h = dict(epoch=len(history)+1,stage=stage,stage_epoch=n,head_lr=opt.param_groups[0]["lr"],
                 backbone_lr=opt.param_groups[1]["lr"] if stage=="B" else 0,**model.counts())
        _,train_scores = epoch(model,loaders["train"],opt,scaler,torch.nn.CrossEntropyLoss(),"cuda",True)
        rows = evaluate(model,loaders["validation"],"cuda",True)
        scores = levels(rows,CUT)
        auc = scores["video_roc_auc"]
        sched.step(auc)
        stale+=1
        if best is None or auc>best["auc"]:
            best = dict(model=cpu_state(model),epoch=h["epoch"],stage=stage,auc=auc,
                        validation=rows,threshold=CUT)
            stale = 0
        for prefix,values in (("train",train_scores),("validation",scores)):
            h.update({prefix+"_"+k:v for k,v in values.items()})
        h.update(seconds=time.monotonic()-start,auc_gap=train_scores["video_roc_auc"]-auc,**memory())
        history.append(h)
        state = snapshot(model,opt,sched,scaler,loaders,stage=stage,n=n,history=history,
                         config=cfg,inputs=inputs,best=best,stale=stale)
        atomic(state,LAST)
        atomic(best,BEST)
        csv_out("training_history.csv",history)
        logging.info("%s%d video_auc=%.5f gap=%.5f best=%d seconds=%.1f",stage,n,auc,h["auc_gap"],best["epoch"],h["seconds"])
    atomic(best,BEST)
    csv_out("training_history.csv",history)
    model.load_state_dict(best["model"])
    return best,history,loaders


def finish(model,best,history,loaders,stats,base):
    val = best["validation"]
    fixed = export(val,history,"EfficientNet B0",CUT)["metrics"]
    tuned = threshold(aggregate(val))
    x = next(iter(loaders["validation"]))["image"].cuda()
    cnn = import_module("07_baseline_cnn.model").BaselineCNN()
    cnn.load_state_dict(torch.load(P7/"best_model.pth",map_location="cpu",weights_only=True)["model"])
    base["ms_per_image"] = latency(cnn.cuda(),x)
    eff = dict(model="EfficientNet-B0",status="measured",threshold=CUT,parameters=model.counts()["total"],
               training_seconds=sum(h["seconds"] for h in history),
               peak_allocated_mib=max(h["allocated_peak_mib"] for h in history),
               peak_reserved_mib=max(h["reserved_peak_mib"] for h in history),
               checkpoint_bytes=BEST.stat().st_size,ms_per_image=latency(model,x),**fixed)
    comparison([base,eff])
    stats.update(status="complete",best_epoch=best["epoch"],best_stage=best["stage"],
                 primary=eff,baseline=base,separate_validation_threshold=tuned,
                 separate_validation_metrics=levels(val,tuned),epochs=len(history))
    publish(stats)


def publish(stats):
    (BASE/"training_statistics.json").write_text(json.dumps(stats,indent=2))
    lines = ["# EfficientNet-B0", "", "Status — "+stats["status"], "",
             "Primary threshold from Phase 7: "+str(CUT), "",
             "| Unfrozen feature groups | Total | Frozen | Trainable |","|---|---|---|---|"]
    for k,r in stats["parameters"].items():
        lines.append(f"|{k}|{r['total']}|{r['frozen']}|{r['trainable']}|")
    lines += ["","| Validation measure | CNN | EfficientNet-B0 |","|---|---|---|"]
    for k,v in stats["baseline"].items():
        if k not in ("model","status"):
            lines.append(f"|{k}|{v if v is not None else '—'}|{stats.get('primary',{}).get(k,'—')}|")
    if "primary" in stats:
        lines += ["",f"Best epoch {stats['best_epoch']} in stage {stats['best_stage']}.",
                  f"Secondary validation-only threshold {stats['separate_validation_threshold']}. "
                  "Its metrics are separate in training_statistics.json.",
                  "![Curves](training_curves.png)","![ROC](validation_roc_curve.png)",
                  "![Confusion](validation_confusion_matrix.png)"]
    lines += ["","FAKE = 0 is positive. Each video score averages its frame probabilities. "
              "Model selection uses validation video AUC. No official test evaluation.",
              "Execution details and limitations are in README.md."]
    (BASE/"training_report.md").write_text("\n".join(lines)+"\n")


def main(args):
    torch.set_num_threads(2)
    cfg = CONFIG.copy()
    if args.workers is not None:
        cfg["num_workers"] = args.workers
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    base = reference()
    if args.audit:
        if LAST.exists():
            raise SystemExit("Preserving existing training outputs")
        # Architecture inspection only. No samples, optimizer or predictions.
        model = Transfer(torchvision.models.efficientnet_b0(weights=None))
        inputs = hashes()
    else:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. GPU smoke and training skipped.")
        if args.full and LAST.exists()!=args.resume:
            raise SystemExit("Use --full --resume for an existing run, --full for a new run")
        inputs = fingerprint()
        seed(cfg["seed"])
        model = pretrained()
    stats = dict(config=cfg,phase6=CFG,hashes=inputs,parameters=schedule(model),
                 python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
                 cuda=torch.cuda.is_available(),versions={k:version(k) for k in
                 ("numpy","Pillow","PyYAML","opencv-python-headless")},baseline=base)
    if args.audit:
        stats["status"]="Architecture audit only. Pretrained GPU run pending."
        publish(stats)
        comparison([base,dict(model="EfficientNet-B0",status="pending",threshold=CUT,parameters=4010110)])
        print(stats["parameters"])
        return
    stats["gpu"]=torch.cuda.get_device_name()
    stats["cuda_runtime"]=torch.version.cuda
    stats["probe"]=smoke(cfg)
    logging.info("GPU smoke passed %s",stats["probe"])
    (BASE/"gpu_smoke.json").write_text(json.dumps(stats,indent=2))
    if not args.full:
        return
    gc.collect()
    torch.cuda.empty_cache()
    data = development(False)
    if [len(data[k]) for k in ("train","validation")]!=[17390,4360]:
        raise ValueError("Unexpected coverage")
    stats["status"]="GPU smoke passed. Training started."
    if not args.resume:
        publish(stats)
    model.cuda()
    result = fit(model,data,cfg,inputs,stats["probe"],args.resume)
    finish(model,*result,stats,base)
    logging.info("Finished validation, best epoch %d",result[0]["epoch"])


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(),logging.FileHandler(BASE/"execution.log")])
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for option in ("audit","smoke","full"):
        group.add_argument("--"+option,action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--workers",type=int,choices=[0,2])
    parser.add_argument("--batch-size",type=int,choices=[4,8,16])
    main(parser.parse_args())
