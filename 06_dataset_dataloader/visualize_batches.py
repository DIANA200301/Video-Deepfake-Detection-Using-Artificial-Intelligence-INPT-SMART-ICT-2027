"""Display training examples without writing a transformed dataset."""
from collections import Counter
import cv2
import numpy as np
import torch
from torchvision.transforms.functional import to_tensor
from torchvision.utils import make_grid
from PIL import Image

from dataset import BASE, CFG, PARTS, image, records
from dataloader import loaders


def rgb(x: torch.Tensor) -> torch.Tensor:
    if CFG["normalization"]=="imagenet":
        x = x*torch.tensor(CFG["std"])[:,None,None]+torch.tensor(CFG["mean"])[:,None,None]
    return x.clamp(0,1)


def save(images, captions, columns, name):
    """Mark each panel without drawing on faces."""
    panels = []
    for x,label in zip(images,captions,strict=True):
        arr = np.full((254,224,3),245,np.uint8)
        arr[:224] = x.mul(255).round().byte().permute(1,2,0).numpy()
        cv2.putText(arr,label,(8,245),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,36,52),1,cv2.LINE_AA)
        panels.append(torch.from_numpy(arr).permute(2,0,1))
    grid = make_grid(panels,nrow=columns,padding=4,pad_value=255)
    Image.fromarray(grid.permute(1,2,0).numpy()).save(BASE/name)


def main():
    data = records()
    loader = loaders(data=data)["train"]
    b = next(iter(loader))
    save(rgb(b["image"]),[("REAL" if y else "FAKE")+"  "+v.split("/")[-1]
                           for y,v in zip(b["label"],b["video_id"])], 6,"batch_samples.png")
    x = image(data["train"][0])
    save([to_tensor(x)]+[rgb(loader.dataset.transform(x)) for _ in range(5)],
         ["Original"]+[f"Training draw {i}" for i in range(1,6)],3,"augmentation_samples.png")
    canvas = np.full((365,950,3),250,np.uint8)
    def label(text,x,y):
        cv2.putText(canvas,text,(x,y),0,.6,(30,40,50),1,cv2.LINE_AA)
    label("Aligned faces by partition",22,35)
    for i,p in enumerate(PARTS):
        count = Counter(r["label"] for r in data[p])
        y = 82+i*98
        label(p,22,y+16)
        for k,color in enumerate([(200,80,48),(15,124,120)]):
            h = y+34*k
            n = count[k]
            w = round(590*n/11539)
            canvas[h-18:h+3,170:170+w] = color
            label(f"{'REAL' if k else 'FAKE'}  {n:,}",182+w,h)
    Image.fromarray(canvas).save(BASE/"class_distribution.png")


if __name__=="__main__":
    main()
