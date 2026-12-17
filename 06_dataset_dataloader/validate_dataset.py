"""Read-only inventory audit, deterministic eval checks and development benchmark."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import torch
import torchvision
from tqdm import tqdm
from dataset import BASE, CFG, PARTS, image, records
from dataloader import loaders, weights


def verify(row: dict) -> None:
    image(row).close()


def memory() -> float:
    """Linux proportional resident memory, counting shared pages proportionally."""
    pid = os.getpid()
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    total = 0
    for proc in [pid,*children]:
        try:
            for line in Path(f"/proc/{proc}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1])
        except FileNotFoundError:
            pass
    return round(total/1024,1)


def benchmark(data: dict) -> list:
    """Time the same first N shuffled training samples, including worker startup."""
    results = []
    config = CFG["benchmark"]
    for workers in config["workers"]:
        for size in config["batch_sizes"]:
            cfg = dict(CFG,num_workers=workers,batch_size=size,copy_batches=bool(workers))
            loader = loaders(cfg,data)["train"]
            total,elapsed,mem = 0,0,0
            start = time.perf_counter()
            if workers:
                loader.timeout = 20
            iterator = iter(loader)
            while total < config["samples"]:
                b = next(iterator)
                total += len(b["label"])
                elapsed += time.perf_counter()-start
                if total in (size,256,512):
                    mem = max(mem,memory())
                start = time.perf_counter()
            del iterator
            result = dict(workers=workers,transport="numpy_copy" if workers else "local",batch_size=size,samples=total,seconds=round(elapsed,3),
                          images_per_second=round(total/elapsed,2),sampled_peak_pss_mib=mem)
            results.append(result)
            print(result,flush=True)
    return results


def gpu() -> None:
    """Exercise an actual host-to-CUDA transfer without model training."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this process")
    b = next(iter(loaders()["validation"]))
    x = b["image"].to("cuda",non_blocking=True)
    print(torch.cuda.get_device_name(),torch.version.cuda,x.device,x.shape,
          "mean",x.mean().item(),"allocated bytes",torch.cuda.memory_allocated())


def main() -> None:
    data = records()
    batches = loaders(data=data)
    stats = dict(config=CFG,torch=torch.__version__,torchvision=torchvision.__version__,
                 cuda=torch.cuda.is_available(),weights=weights(data["train"]).tolist(),splits={})
    for p in PARTS:
        rows = data[p]
        videos = Counter(r["video_id"] for r in rows)
        stats["splits"][p] = dict(faces=len(rows),videos=len(videos),groups=len({r["group_id"] for r in rows}),
            labels=Counter(r["label"] for r in rows),sources=Counter(r["source"] for r in rows),
            faces_per_video=Counter(videos.values()),batches=len(batches[p]))
    print(stats,flush=True)
    stats["benchmark"] = benchmark(data)
    with ThreadPoolExecutor(4) as pool:
        for p in PARTS:
            for _ in tqdm(pool.map(verify,data[p]),total=len(data[p]),desc=p,mininterval=10):
                pass
    stats["verified_pngs"] = sum(map(len,data.values()))
    (BASE/"dataset_statistics.json").write_text(json.dumps(stats,indent=2)+"\n")
    print("Verified PNGs",stats["verified_pngs"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",action="store_true")
    if parser.parse_args().gpu:
        gpu()
    else:
        main()
