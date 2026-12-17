"""Guarded CUDA training or a small development-only smoke run."""
import argparse
import gc
import hashlib
import json
import logging
import os
import platform
from importlib.metadata import version
from report import report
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
from model import BaselineCNN

ROOT = BASE.parent
SIX = ROOT/"06_dataset_dataloader"
sys.path.insert(0,str(SIX))
from dataset import CFG, FaceDataset, records
from dataloader import _CopiedBatch, seed_worker, weights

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
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Invalid gradients")
        scaler.step(opt)
        scaler.update()
        if probe:
            return [],float(loss.detach())
        output.extend(predictions(b,logits))
        if (i+1)%100==0:
            logging.info("Batch %d/%d",i+1,len(loader))
    return output,levels(output)


def build(cfg,device):
    model = BaselineCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,
                patience=cfg["scheduler_patience"],threshold=0)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["amp"],init_scale=1024.)
    return model,opt,scheduler,scaler


def preflight(data,cfg,device):
    """Discard trial weights and optimizer after a real train step and validation batch."""
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    loaders = make_loaders(data,cfg)
    model,opt,_,scaler = build(cfg,device)
    _,loss = epoch(model,loaders["train"],opt,scaler,torch.nn.CrossEntropyLoss(),device,cfg["amp"],True)
    val = next(iter(loaders["validation"]))
    with torch.no_grad():
        out = model.eval()(val["image"].to(device))
        if not torch.isfinite(out).all():
            raise FloatingPointError("Invalid validation output")
    return dict(loss=loss,**memory())


def run(args) -> None:
    gpu = torch.cuda.is_available()
    if args.full and not gpu:
        raise SystemExit("Full training requires CUDA. No CPU fallback.")
    if args.resume and not args.full:
        raise SystemExit("Resume requires --full")
    mode = "full" if args.full else "smoke"
    device = "cuda" if gpu else "cpu"
    cfg = dict(CONFIG,amp=CONFIG["amp"] and gpu)
    if args.workers is not None:
        cfg["num_workers"] = args.workers
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if cfg["batch_size"]<1 or cfg["epochs"]<1:
        raise ValueError(cfg)
    if not args.full:
        cfg["epochs"] = 1
    torch.set_num_threads(2)
    seed(cfg["seed"])
    digests = hashes()
    previous = torch.load(LAST,map_location="cpu",weights_only=False) if LAST.exists() else None
    if previous and previous["mode"]=="full" and not args.resume:
        raise SystemExit("Full checkpoint exists. Use --full --resume or archive the run.")
    if args.resume:
        if not previous or previous["mode"]!="full" or previous["hashes"]!=digests:
            raise SystemExit("No compatible full checkpoint")
        for key in ("num_workers","batch_size"):
            cfg[key]=previous["config"][key]
        if cfg!=previous["config"]:
            raise SystemExit("Resume configuration mismatch")
    data = development(not args.full)
    logging.info("Mode %s, device %s",mode,device)
    while True:
        try:
            probe = preflight(data,cfg,device)
            break
        except torch.cuda.OutOfMemoryError:
            if args.resume or cfg["batch_size"]<=1:
                raise
            cfg["batch_size"]//=2
            logging.warning("GPU memory limit. Retrying with batch %d",cfg["batch_size"])
        except (OSError,RuntimeError,EOFError) as exc:
            if not cfg["num_workers"] or args.resume:
                raise
            logging.warning("Preflight failed with workers (%s). Retrying locally.",exc)
            cfg["num_workers"]=0
        gc.collect()
        torch.cuda.empty_cache()
    logging.info("Probe %s config %s",probe,cfg)
    gc.collect()
    torch.cuda.empty_cache()
    seed(cfg["seed"])
    loaders = make_loaders(data,cfg)
    model,opt,sched,scaler = build(cfg,device)
    weight = weights(data["train"]).to(device) if cfg["weighted_loss"] else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    history,best,stale,best_epoch = [],-1.,0,0
    if args.resume:
        restore(previous,model,opt,sched,scaler,loaders)
        history,best,stale,best_epoch = (previous[k] for k in ("history","best","stale","best_epoch"))
        best_state = previous["best_state"]
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("Trainable parameters %d",count)
    for number in range(len(history)+1,cfg["epochs"]+1):
        if stale>=cfg["patience"]:
            break
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        _,train_metrics = epoch(model,loaders["train"],opt,scaler,loss_fn,device,cfg["amp"])
        validation = evaluate(model,loaders["validation"],device,cfg["amp"])
        metrics = levels(validation)
        auc = metrics["video_roc_auc"]
        sched.step(auc)
        stale += 1
        if auc>best:
            best,best_epoch,stale = auc,number,0
            best_state = dict(mode=mode,epoch=number,auc=auc,model={k:v.detach().cpu().clone()
                              for k,v in model.state_dict().items()},validation=validation)
        h = dict(mode=mode,epoch=number,lr=lr,seconds=time.monotonic()-start,**memory())
        for p,values in (("train",train_metrics),("validation",metrics)):
            h.update({p+"_"+k:v for k,v in values.items()})
        history.append(h)
        state = snapshot(model,opt,sched,scaler,loaders,mode=mode,config=cfg,hashes=digests,history=history,
                         best=best,best_epoch=best_epoch,stale=stale,best_state=best_state,epoch=number)
        atomic(state,LAST)
        atomic(best_state,BEST)
        logging.info("Epoch %d video AUC %.5f best %d time %.2fs",number,auc,best_epoch,h["seconds"])
        csv_out("training_history.csv",history)
    csv_out("training_history.csv",history)
    final = export(best_state["validation"],history,mode)
    atomic(dict(best_state,threshold=final["threshold"]),BEST)
    versions = {k:version(k) for k in ("torch","torchvision","numpy","Pillow","PyYAML","opencv-python-headless")}
    stats = dict(mode=mode,versions=versions,cuda_runtime=torch.version.cuda,config=cfg,phase6_defaults=CFG,hashes=digests,probe=probe,device=device,
                 gpu=torch.cuda.get_device_name() if gpu else None,python=platform.python_version(),
                 torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,
                 trainable=count,epochs=len(history),best_epoch=best_epoch,video_auc=best,
                 frames={p:len(rs) for p,rs in data.items()},
                 videos={p:len({r["video_id"] for r in rs}) for p,rs in data.items()},**final)
    (BASE/"training_statistics.json").write_text(json.dumps(stats,indent=2))
    report(stats,history,BASE/"training_report.md")
    logging.info("Completed %s. Best validation video ROC-AUC %.5f",mode,best)


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(),logging.FileHandler(BASE/"execution.log")])
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--full",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--workers",type=int,choices=[0,2])
    parser.add_argument("--batch-size",type=int,choices=[1,2,4,8,16])
    run(parser.parse_args())
