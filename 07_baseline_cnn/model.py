"""Four-block CNN initialized from scratch."""
import torch
from torch import nn


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for out in (32,64,128,256):
            layers.extend([nn.Conv2d(channels,out,3,padding=1,bias=False),
                           nn.BatchNorm2d(out),nn.ReLU(inplace=True),nn.MaxPool2d(2)])
            channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(256,2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
