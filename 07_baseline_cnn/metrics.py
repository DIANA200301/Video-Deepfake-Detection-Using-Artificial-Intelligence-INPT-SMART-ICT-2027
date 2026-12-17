"""Class zero is positive. ROC ties are processed as one score group."""
from collections import defaultdict
import numpy as np


def aggregate(rows: list) -> list:
    """Give each video one vote, averaging class-zero probabilities."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["video_id"]].append(row)
    result = []
    for name, group in groups.items():
        if len({r["label"] for r in group})!=1:
            raise ValueError(name)
        result.append(dict(video_id=name,label=group[0]["label"],
                           score=float(np.mean([r["score"] for r in group])),frames=len(group)))
    return result


def roc(rows: list) -> tuple:
    score = np.array([r["score"] for r in rows],float)
    pos = np.array([r["label"]==0 for r in rows])
    if not (pos.any() and (~pos).any() and np.isfinite(score).all()):
        raise ValueError("Need both classes and finite scores")
    order = np.argsort(-score)
    s = score[order]
    idx = np.r_[np.where(np.diff(s)!=0)[0],len(s)-1]
    tp = np.cumsum(pos[order])[idx]
    return (np.r_[0,(idx+1-tp)/(~pos).sum()],np.r_[0,tp/pos.sum()],s[idx])


def threshold(rows: list) -> float:
    """Maximize validation video balanced accuracy, breaking ties toward 0.5."""
    f,t,s = roc(rows)
    j = (t-f)[1:]
    return float(s[np.argmin(np.where(np.isclose(j,j.max(),rtol=0,atol=1e-12),abs(s-.5),np.inf))])


def measure(rows: list, cutoff=.5) -> dict:
    f,t,_ = roc(rows)
    p = np.array([r["score"] for r in rows],float)
    y = np.array([r["label"]==0 for r in rows])
    pred = p>=cutoff
    tp,fn,fp,tn = [int(mask.sum()) for mask in (y&pred,y&~pred,~y&pred,~y&~pred)]
    return dict(loss=float(-np.log(np.clip(np.where(y,p,1-p),1e-12,1)).mean()),
                accuracy=(tp+tn)/len(y),balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),
                precision=tp/max(1,tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fn+fp),
                roc_auc=float(np.trapz(t,f)),tp=tp,fn=fn,fp=fp,tn=tn)


def levels(rows: list, cutoff=.5) -> dict:
    return {level+"_"+k:v for level,data in (("frame",rows),("video",aggregate(rows)))
            for k,v in measure(data,cutoff).items()}
