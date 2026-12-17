"""Reproducible CPU data loading with optional training-only balancing."""
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from dataset import CFG, PARTS, FaceDataset, records


def _restore_batch(batch: dict) -> dict:
    return {k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v for k,v in batch.items()}


class _CopiedBatch:
    """Serialize CPU arrays through worker pipes when tensor sharing is unavailable."""
    def __init__(self, samples):
        self.batch = torch.utils.data.default_collate(samples)

    def __reduce__(self):
        arrays = {k:v.numpy() if torch.is_tensor(v) else v for k,v in self.batch.items()}
        return _restore_batch, (arrays,)


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def weights(train: list) -> torch.Tensor:
    """Inverse-frequency weights ordered FAKE then REAL."""
    if any(r["partition"]!="train" for r in train):
        raise ValueError("Training labels only")
    n = torch.bincount(torch.tensor([r["label"] for r in train]),minlength=2)
    if len(n)!=2 or n.min()==0:
        raise ValueError("Two training classes required")
    return len(train)/(2*n.float())


def loaders(cfg=CFG, data=None) -> dict:
    """Seed once at experiment start. Each subsequent epoch advances the RNG."""
    if cfg["weighted_sampler"] and cfg["weighted_loss"]:
        raise ValueError("Choose one balancing method")
    data = records() if data is None else data
    seed = cfg["seed"]
    torch.set_num_threads(cfg["torch_threads"])
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    result = {}
    for i,p in enumerate(PARTS):
        ds = FaceDataset(p,data,cfg)
        sampler = None
        if p=="train" and cfg["weighted_sampler"]:
            w = weights(ds.rows)
            sampler = WeightedRandomSampler(w[[r["label"] for r in ds.rows]],len(ds),replacement=True,
                                             generator=torch.Generator().manual_seed(seed))
        result[p] = DataLoader(ds,batch_size=cfg["batch_size"],num_workers=cfg["num_workers"],
            shuffle=p=="train" and cfg["shuffle_train"] and sampler is None,
            sampler=sampler,drop_last=cfg["drop_last"] and p=="train",pin_memory=torch.cuda.is_available(),
            collate_fn=_CopiedBatch if cfg["num_workers"] and cfg["copy_batches"] else None,
            worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(seed+i))
    return result


def criterion(cfg=CFG, data=None) -> torch.nn.CrossEntropyLoss:
    if cfg["weighted_loss"] and cfg["weighted_sampler"]:
        raise ValueError("Choose one balancing method")
    w = weights((data or records())["train"]) if cfg["weighted_loss"] else None
    return torch.nn.CrossEntropyLoss(weight=w)
