"""Shared RGB scaling and mild online training perturbations."""
from torchvision import transforms as T


def build(training: bool, cfg: dict) -> T.Compose:
    ops = []
    if training:
        ops = [T.RandomHorizontalFlip(cfg["flip_probability"]),
               T.RandomApply([T.Pad(12, padding_mode="reflect"),
                              T.RandomRotation(cfg["rotation_degrees"], interpolation=T.InterpolationMode.BILINEAR),
                              T.CenterCrop(224)], p=.5),
               T.ColorJitter(brightness=cfg["brightness"], contrast=cfg["contrast"])]
    ops.append(T.ToTensor())
    if cfg["normalization"] == "imagenet":
        ops.append(T.Normalize(cfg["mean"], cfg["std"]))
    elif cfg["normalization"] != "none":
        raise ValueError("Use imagenet or none")
    return T.Compose(ops)
