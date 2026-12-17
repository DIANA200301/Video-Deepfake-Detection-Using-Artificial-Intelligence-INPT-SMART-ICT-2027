"""Weighted binary metrics with FAKE as positive. Resample whole components."""
from collections import defaultdict
import numpy as np


def videos(rows: list) -> list:
    groups=defaultdict(list)
    for r in rows:
        groups[r["video_id"]].append(r)
    result=[]
    for name,g in groups.items():
        if len({(x["label"],x["group_id"]) for x in g})!=1:
            raise ValueError(name)
        result.append(dict(video_id=name,group_id=g[0]["group_id"],source=g[0]["source"],
                           label=g[0]["label"],score=float(np.mean([r["score"] for r in g])),frames=len(g)))
    return result


def metrics(rows: list,cut: float,weights=None,curve=False):
    y=np.array([r["label"]==0 for r in rows])
    p=np.array([r["score"] for r in rows],float)
    ix=np.argsort(-p)
    y,p=y[ix],p[ix]
    w=np.ones(len(rows)) if weights is None else weights[ix].astype(float)
    end=np.r_[np.where(np.diff(p)!=0)[0],len(p)-1]
    t=np.cumsum(w*y)[end]
    f=np.cumsum(w*~y)[end]
    if not (t[-1] and f[-1]):
        return None
    recall=t/t[-1]
    far=f/f[-1]
    precision=np.divide(t,t+f,out=np.ones_like(t),where=t+f>0)
    if curve:
        return np.r_[0,far],np.r_[0,recall],np.r_[1,precision]
    tp,fn,fp,tn=[int(w[mask].sum()) for mask in (y&(p>=cut),y&(p<cut),~y&(p>=cut),~y&(p<cut))]
    return dict(tp=tp,fn=fn,fp=fp,tn=tn,accuracy=(tp+tn)/(tp+tn+fp+fn),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn),
                specificity=tn/(tn+fp),f1=2*tp/(2*tp+fp+fn),
                fpr=fp/(fp+tn),fnr=fn/(tp+fn),
                roc_auc=float(np.trapz(np.r_[0,recall],np.r_[0,far])),
                average_precision=float(np.diff(np.r_[0,recall])@precision))


def intervals(rows,cut,cfg):
    group,ix=np.unique([r["group_id"] for r in rows],return_inverse=True)
    rng=np.random.default_rng(cfg["seed"])
    samples=[]
    for _ in range(cfg["bootstrap_replicates"]):
        counts=np.bincount(rng.integers(len(group),size=len(group)),minlength=len(group))
        m=metrics(rows,cut,counts[ix])
        if m:
            samples.append(m)
    return dict(valid=len(samples),groups=len(group),ci={k:np.percentile([s[k] for s in samples],
                cfg["interval"]).tolist() for k in samples[0]})


def calibration(rows,bins=10):
    p=np.array([r["score"] for r in rows])
    y=np.array([r["label"]==0 for r in rows])
    out=[]
    for i in range(bins):
        mask=np.minimum((p*bins).astype(int),bins-1)==i
        if mask.any():
            out.append(dict(bin=i,n=int(mask.sum()),score=float(p[mask].mean()),fake_rate=float(y[mask].mean())))
    return dict(brier=float(np.mean((p-y)**2)),ece=sum(b["n"]*abs(b["score"]-b["fake_rate"]) for b in out)/len(p),
                bins=out,quantiles={k:np.quantile(p[m],[.05,.5,.95]).tolist() for k,m in [("fake",y),("real",~y)]})
