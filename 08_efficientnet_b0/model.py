"""Strict ImageNet weight loading and explicit feature group freezing."""
import hashlib
from pathlib import Path
import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

BASE = Path(__file__).resolve().parent
WEIGHTS = EfficientNet_B0_Weights.IMAGENET1K_V1
FILE = BASE/WEIGHTS.url.split("/")[-1]
PREFIX = FILE.stem.split("-")[-1]


def weight_file(download=False) -> Path:
    candidates = [FILE,Path(torch.hub.get_dir())/"checkpoints"/FILE.name]
    if download and not any(p.is_file() for p in candidates):
        torch.hub.download_url_to_file(WEIGHTS.url,str(FILE),hash_prefix=PREFIX)
    for path in candidates:
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest().startswith(PREFIX):
                return path
            raise ValueError(f"Invalid ImageNet digest: {path}")
    raise FileNotFoundError("Missing pretrained weights. Run python model.py --download")


class Transfer(nn.Module):
    """Wrap a populated torchvision network. No implicit random weight fallback."""
    def __init__(self, network: nn.Module):
        super().__init__()
        self.features = network.features
        self.classifier = network.classifier
        self.classifier[1] = nn.Linear(self.classifier[1].in_features,2)
        self.unfreeze(0)

    def unfreeze(self, count: int) -> None:
        if not 0 <= count <= len(self.features):
            raise ValueError(count)
        self.frozen = len(self.features)-count
        for i,block in enumerate(self.features):
            block.requires_grad_(i>=self.frozen)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for i in range(self.frozen):
            self.features[i].eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim!=4 or tuple(x.shape[1:])!=(3,224,224):
            raise ValueError("Expected RGB NCHW 224x224")
        return self.classifier(self.features(x).mean((2,3)))

    def counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        active = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return dict(total=total,frozen=total-active,trainable=active)


def pretrained() -> Transfer:
    path = weight_file()
    network = efficientnet_b0(weights=None)
    network.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return Transfer(network)


if __name__=="__main__":
    import sys
    print(weight_file("--download" in sys.argv))
    print(pretrained().counts())
