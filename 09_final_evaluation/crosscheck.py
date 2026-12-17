"""Optional independent verification in the existing scikit-learn environment."""
import json
from pathlib import Path
import numpy as np
from sklearn import metrics as sk
from metrics import videos
P=Path(__file__).parent
raw=json.loads((P/"scores.json").read_text())["rows"]
stats=json.loads((P/"test_statistics.json").read_text())
for key,results in stats["experiments"].items():
    frames=raw[key.split("_")[0]]
    for level,rows in [("frame",frames),("video",videos(frames))]:
        y=np.array([r["label"]==0 for r in rows])
        p=np.array([r["score"] for r in rows])
        pred=p>=results["threshold"]
        m=results[level]["metrics"]
        for k,fun in [("accuracy",sk.accuracy_score),("balanced_accuracy",sk.balanced_accuracy_score),
                      ("precision",sk.precision_score),("recall",sk.recall_score),("f1",sk.f1_score),
                      ("roc_auc",sk.roc_auc_score),("average_precision",sk.average_precision_score)]:
            assert np.isclose(fun(y,p if k in ("roc_auc","average_precision") else pred),m[k]),(level,k)
        assert sk.confusion_matrix(y,pred,labels=[True,False]).ravel().tolist()==[m[k] for k in ("tp","fn","fp","tn")]
        assert np.isclose(sk.brier_score_loss(y,p),results[level]["calibration"]["brier"])
        print("Independent check passed",key,level)

# Paired intervals use identical component multiplicities for both scored models.
if not hasattr(np,"trapz"):
    np.trapz = np.trapezoid
from metrics import metrics
a,b=[videos(raw[name]) for name in ("CNN","EfficientNet-B0")]
assert [(v["video_id"],v["group_id"]) for v in a]==[(v["video_id"],v["group_id"]) for v in b]
groups,ix=np.unique([v["group_id"] for v in a],return_inverse=True)
cfg=json.loads((P/"protocol_lock.json").read_text())["evaluation"]
rng=np.random.default_rng(cfg["seed"])
diff=[]
keys=["accuracy","roc_auc","f1"]
for _ in range(cfg["bootstrap_replicates"]):
    w=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[ix]
    u,v=[metrics(rows,cfg["primary_threshold"],w) for rows in (a,b)]
    if u and v:
        diff.append([v[k]-u[k] for k in keys])
result=dict(zip(keys,np.percentile(diff,cfg["interval"],axis=0).T.tolist()))
(P/"paired_intervals.json").write_text(json.dumps(result,indent=2))
print(result)
