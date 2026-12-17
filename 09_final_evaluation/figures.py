"""Render the locked results from saved scores only."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from metrics import metrics,videos

P=Path(__file__).parent
navy="#16324a"
colors=["#3565b4","#008276","#ba5528"]
names=["CNN","EfficientNet-B0","EfficientNet-B0 · secondaire"]
stats=json.loads((P/"test_statistics.json").read_text())["experiments"]
items=list(stats.values())
raw=json.loads((P/"scores.json").read_text())["rows"]


def text(x,y,title,size=19,color=navy,anchor="lm"):
    font=ImageFont.truetype("DejaVuSans.ttf",size)
    draw.text((x,y),title,fill=color,font=font,anchor=anchor)


def start(title,h):
    global canvas,draw
    canvas=Image.new("RGB",(1280,h),"#fbfcfe")
    draw=ImageDraw.Draw(canvas)
    text(36,38,title,28)
    draw.line((36,69,1244,69),fill="#ced8e1",width=2)


start("Test officiel   /   100 vidéos   •   FAKE positif",635)
for j,name in enumerate(names):
    text(275+j*330,106,name,19,colors[j])
for i,k in enumerate(("accuracy","balanced_accuracy","precision","recall","specificity","f1","roc_auc","average_precision")):
    y=158+i*60
    text(35,y,k.replace("_"," ").upper(),16)
    for j,item in enumerate(items):
        x=275+j*330
        value=item["video"]["metrics"][k]
        draw.rectangle((x,y-8,x+195,y+8),fill="#e0e7ee")
        draw.rectangle((x,y-8,x+195*value,y+8),fill=colors[j])
        text(x+208,y,f"{value:.1%}")
canvas.save(P/"model_comparison.png")

start("Matrices de confusion   /   lignes réelles, colonnes prédites",745)
for j,item in enumerate(items):
    x=110+j*416
    text(x-45,104,names[j],20,colors[j])
    for i,level in enumerate(("video","frame")):
        y=178+i*290
        text(x-87,y-33,level.upper(),16)
        for n,label in enumerate(("FAKE","REAL")):
            text(x+65+136*n,y-33,label,anchor="mm")
            text(x-79,y+52+108*n,label)
        for n,k in enumerate(("tp","fn","fp","tn")):
            a,b=x+136*(n%2),y+108*(n//2)
            draw.rectangle((a,b,a+130,b+102),fill="#b9e5da" if n in (0,3) else "#ffdfc8")
            text(a+65,b+51,str(item[level]["metrics"][k]),29,anchor="mm")
canvas.save(P/"confusion_matrices.png")

for kind,filename in [("roc","roc_curves"),("pr","precision_recall_curves"),("cal","calibration")]:
    start(dict(roc="Courbes ROC",pr="Précision et rappel",cal="Calibration   /   10 intervalles de score")[kind],670)
    for i,level in enumerate(("video","frame")):
        x=90+i*625
        text(x,102,("Vidéos" if not i else "Images")+"   /   "+dict(roc="Rappel",pr="Précision",cal="Fréquence FAKE")[kind])
        def pt(a,b):
            return (x+505*a,535-395*b)
        for n in range(6):
            a=n/5
            draw.line([pt(a,0),pt(a,1)],fill="#dae3ec")
            draw.line([pt(0,a),pt(1,a)],fill="#dae3ec")
            text(x-14,pt(0,a)[1],f"{a:.1f}",15,anchor="rm")
            text(pt(a,0)[0],555,f"{a:.1f}",15,anchor="mm")
        draw.line([pt(0,.62),pt(1,.62)] if kind=="pr" else [pt(0,0),pt(1,1)],fill="#899aaa",width=2)
        for j,(model,rows) in enumerate(raw.items()):
            f,r,p=metrics(videos(rows) if not i else rows,.5,curve=True)
            if kind=="cal":
                points=[pt(b["score"],b["fake_rate"]) for b in items[j][level]["calibration"]["bins"]]
                for a,b in points:
                    draw.ellipse((a-4,b-4,a+4,b+4),fill=colors[j])
            elif kind=="roc":
                points=list(map(pt,f,r))
            else:
                points=[pt(0,1)]
                for n in range(1,len(p)):
                    points.extend([pt(r[n-1],p[n]),pt(r[n],p[n])])
            draw.line(points,fill=colors[j],width=3)
            text(x+245*j,637,model,19,colors[j])
        text(x+250,593,dict(roc="Taux de faux positifs",pr="Rappel",cal="Score moyen")[kind],anchor="mm")
    canvas.save(P/(filename+".png"))

start("Erreurs vidéo   /   seuil commun   •   portrait médian par score",685)
for j,(model,rows) in enumerate(raw.items()):
    text(28,106+j*300,model,22,colors[j])
    wrong=[v for v in videos(rows) if int(v["score"]<items[j]["threshold"])!=v["label"]]
    chosen=[]
    for label in (1,0):
        chosen.extend(sorted([v for v in wrong if v["label"]==label],
                             key=lambda v:abs(v["score"]-items[j]["threshold"]),reverse=True)[:3])
    for i,v in enumerate(chosen):
        group=sorted([r for r in rows if r["video_id"]==v["video_id"]],key=lambda r:r["score"])
        face=Image.open(P.parent/group[len(group)//2]["face_path"]).resize((175,175))
        x,y=30+207*i,135+j*300
        canvas.paste(face,(x,y))
        text(x,y+196,Path(v["video_id"]).stem,15)
        text(x,y+220,("FP" if v["label"] else "FN")+f'   score {v["score"]:.3f}',16)
canvas.save(P/"error_examples.png")
