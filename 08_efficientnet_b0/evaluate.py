"""Validation-only inference, CSV export and plots without extra packages."""
import csv
from pathlib import Path
import cv2
import numpy as np
import torch
from metrics import aggregate, levels, roc, threshold

BASE = Path(__file__).resolve().parent


def predictions(batch: dict, logits: torch.Tensor) -> list:
    probs = logits.detach().float().softmax(dim=1)[:,0].cpu().tolist()
    return [dict(video_id=v,group_id=g,frame_index=i,label=y,score=p)
            for v,g,i,y,p in zip(batch["video_id"],batch["group_id"],batch["frame_index"].tolist(),
                                 batch["label"].tolist(),probs,strict=True)]


@torch.no_grad()
def evaluate(model, loader, device, amp: bool) -> list:
    model.eval()
    rows = []
    for b in loader:
        if set(b["partition"])!={"validation"}:
            raise ValueError("Only validation is allowed")
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(b["image"].to(device,non_blocking=True))
        rows.extend(predictions(b,logits))
    return rows


def csv_out(name: str, rows: list) -> None:
    path = BASE/name
    with path.with_suffix(".tmp").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def text(img, title, x, y, size=.55):
    cv2.putText(img,title,(x,y),0,size,(50,42,30),1,cv2.LINE_AA)


def plot(img,x,title,series,top=1.):
    text(img,title,x+50,74,.65)
    for i in range(5):
        y = 340-i*60
        cv2.line(img,(x+58,y),(x+358,y),(220,220,220))
        text(img,f"{top*i/4:.2f}",x,y+5,.44)
    for xs,ys,color,name,j in series:
        pts = np.column_stack((x+58+300*np.array(xs),340-240*np.array(ys)/top)).astype(np.int32)
        cv2.polylines(img,[pts],False,color,2,cv2.LINE_AA)
        if len(pts)<30:
            for p in pts:
                cv2.circle(img,tuple(p),4,color,-1)
        cv2.line(img,(x+55+j*160,403),(x+80+j*160,403),color,3)
        text(img,name,x+88+j*160,408,.46)


def export(rows: list, history: list, mode: str, cut: float) -> dict:
    videos = aggregate(rows)
    scores = {v["video_id"]:v["score"] for v in videos}
    csv_out("validation_predictions.csv",[dict(**r,video_score=scores[r["video_id"]],threshold=cut,
              predicted_video_label=int(scores[r["video_id"]]<cut),mode=mode) for r in rows])
    m = levels(rows,cut)
    colors = [(138,106,5),(42,89,210)]
    def canvas(w,title):
        img = np.full((430,w,3),252,np.uint8)
        text(img,mode.upper()+"  |  "+title,22,32,.65)
        return img
    def save(name,img):
        if not cv2.imwrite(str(BASE/name),img):
            raise OSError(name)
    img = canvas(1200,"Video metrics at baseline threshold   |   epochs 1 to "+str(len(history)))
    for n,key in enumerate(("loss","accuracy","roc_auc")):
        series = [(np.linspace(0,1,len(history)),[h[p+"_video_"+key] for h in history],colors[j],p,j)
                  for j,p in enumerate(("train","validation"))]
        plot(img,n*400,key,series,max(1.,max(max(a[1]) for a in series)) if n==0 else 1.)
        text(img,"1",n*400+55,364)
        if len(history)>1:
            text(img,str(len(history)),n*400+344,364)
    save("training_curves.png",img)
    img = canvas(800,"Validation ROC    |    y = TPR, x = FPR")
    cm = canvas(800,"Validation   |   rows actual, columns predicted")
    for j,(level,data) in enumerate((("frame",rows),("video",videos))):
        x = j*400
        f,t,_ = roc(data)
        cv2.line(img,(x+58,340),(x+358,100),(210,210,210))
        plot(img,x,level+" AUC %.3f"%m[level+"_roc_auc"],[(f,t,colors[j],level,j)])
        text(img,"0",x+53,365)
        text(img,"1",x+350,365)
        text(cm,level+"  threshold %.4f"%cut,x+45,76)
        for i,label in enumerate(("FAKE","REAL")):
            text(cm,label,x+125+130*i,120)
            text(cm,label,x+14,185+i*105)
        for i,k in enumerate(("tp","fn","fp","tn")):
            a,b=x+90+130*(i%2),135+105*(i//2)
            cv2.rectangle(cm,(a,b),(a+125,b+100),(209,235,213) if i in (0,3) else (217,224,250),-1)
            text(cm,str(m[level+"_"+k]),a+40,b+58,.75)
    save("validation_confusion_matrix.png",cm)
    save("validation_roc_curve.png",img)
    return dict(threshold=cut,metrics=m)


def latency(model, x: torch.Tensor, repetitions=30) -> float:
    """CUDA forward-only AMP mean milliseconds per image at fixed batch size."""
    model.eval()
    with torch.inference_mode(), torch.cuda.amp.autocast():
        for _ in range(5):
            model(x)
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repetitions):
            model(x)
        end.record()
        end.synchronize()
    return start.elapsed_time(end)/(repetitions*len(x))


def comparison(entries: list) -> None:
    csv_out("model_comparison.csv",entries)
    img = np.full((445,950,3),252,np.uint8)
    text(img,"Validation videos | class 0 positive | shared threshold %.6f"%entries[0]["threshold"],20,35,.65)
    keys = ("accuracy","balanced_accuracy","precision","recall","f1","roc_auc")
    for i,key in enumerate(keys):
        y = 80+i*55
        text(img,key,12,y+6)
        for j,row in enumerate(entries):
            if row.get("video_"+key) is None:
                continue
            v = row["video_"+key]
            x = int(v*580)
            cv2.rectangle(img,(205,y-12+j*21),(205+x,y+4+j*21),[(138,106,5),(42,89,210)][j],-1)
            text(img,f"{v:.2%}",215+x,y+2+j*21,.46)
    for j,row in enumerate(entries):
        cv2.rectangle(img,(20+350*j,400),(45+350*j,418),[(138,106,5),(42,89,210)][j],-1)
        text(img,row["model"]+" "+row["status"],55+350*j,416)
    if not cv2.imwrite(str(BASE/"model_comparison.png"),img):
        raise OSError("Comparison plot")
