"""Frozen local-file scoring. Scores are not calibrated probabilities."""
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.models import efficientnet_b0
import yaml

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"06_dataset_dataloader"))
from dataset import CFG, records, FaceDataset
from transforms import build
from facenet_pytorch import MTCNN

A = import_module("05_face_extraction.align_faces")
indices = import_module("04_frame_extraction.extract_frames").indices
CNN = import_module("07_baseline_cnn.model").BaselineCNN
Transfer = import_module("08_efficientnet_b0.model").Transfer
MODELS = {"CNN":ROOT/"07_baseline_cnn","EfficientNet-B0":ROOT/"08_efficientnet_b0"}
E = yaml.safe_load((BASE/"evaluation_config.yaml").read_text())
D = yaml.safe_load((BASE/"deployment_config.yaml").read_text())
LOCK = BASE/"protocol_lock.json"


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_model(name: str,device: str):
    path = MODELS[name]/"best_model.pth"
    lock = json.loads(LOCK.read_text())
    if sha(path)!=lock["files"][str(path.relative_to(ROOT))]:
        raise ValueError("Checkpoint changed")
    state = torch.load(path,map_location="cpu",weights_only=True)
    model = CNN() if name=="CNN" else Transfer(efficientnet_b0(weights=None))
    model.load_state_dict(state["model"],strict=True)
    return model.eval().requires_grad_(False).to(device)


def decision(scores: list) -> dict:
    if len(scores)<D["min_usable_faces"] or not np.isfinite(scores).all():
        return dict(status="insufficient_evidence",score=None,label=None,usable=len(scores))
    score = float(np.mean(scores))
    return dict(status="ok",score=score,label=int(score<D["threshold"]),usable=len(scores))


class Predictor:
    """Use trusted local media only. Reuse one instance across calls."""
    def __init__(self,device="cpu"):
        lock = json.loads(LOCK.read_text())
        if D!=lock["deployment"]:
            raise ValueError("Deployment configuration changed")
        for filename,digest in lock["files"].items():
            if filename.endswith((".py",".yaml")) and sha(ROOT/filename)!=digest:
                raise ValueError(filename)
        self.device=device
        self.model=load_model(D["model"],device)
        self.detector=MTCNN(keep_all=True,min_face_size=D["min_face_size"],device=device).eval()
        self.transform=build(False,CFG)

    @torch.inference_mode()
    def predict(self,path) -> dict:
        path=Path(path)
        invalid=dict(status="invalid_video",label=None,score=None,usable=0)
        if not path.is_file() or not 0<path.stat().st_size<=D["max_bytes"]:
            return invalid
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        crops=[]
        try:
            n,fps,w,h=[cap.get(k) for k in (cv2.CAP_PROP_FRAME_COUNT,cv2.CAP_PROP_FPS,
                                             cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
            if not (cap.isOpened() and 0<n<=D["max_frames"] and n.is_integer()
                    and np.isfinite(fps) and fps>0 and 0<w*h<=D["max_pixels"]):
                return invalid
            targets=set(indices(int(n),D["samples"]))
            for i in range(int(n)):
                if not cap.grab():
                    return invalid
                if i not in targets:
                    continue
                ok,bgr=cap.retrieve()
                if not ok or bgr.shape[:2]!=(h,w):
                    return invalid
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                detection=self.detector.detect(rgb,landmarks=True)
                face,_=A.select(*detection,rgb.shape,D["confidence"])
                if face is None:
                    continue
                try:
                    matrix=A.similarity(face[2],D["margin"])
                except ValueError:
                    continue
                crops.append(self.transform(Image.fromarray(A.align(rgb,matrix))))
            if cap.grab():
                return invalid
        finally:
            cap.release()
        if not crops:
            return decision([])
        scores=self.model(torch.stack(crops).to(self.device)).float().softmax(1)[:,0].tolist()
        return decision(scores)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(E["cpu_threads"])
    print(json.dumps(Predictor(args.device).predict(args.path)))
