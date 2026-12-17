"""Record versions, device access and detector initialization."""
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

BASE = Path(__file__).resolve().parent


def check() -> dict:
    info = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                packages={}, cuda=None, ready=False)
    for spec in (BASE/"requirements.txt").read_text().splitlines():
        name = spec.split("==")[0]
        try:
            info["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info["packages"][name] = None
    try:
        result = subprocess.run(["nvidia-smi"],capture_output=True,text=True,timeout=15)
        info["nvidia"] = result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["nvidia"] = str(exc)
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        info["device"] = torch.cuda.get_device_name(0) if info["cuda"] else "cpu"
        import torchvision
        from facenet_pytorch import MTCNN
        MTCNN(keep_all=True,device="cuda" if info["cuda"] else "cpu")
        info["ready"] = True
    except Exception as exc:
        info["error"] = repr(exc)
    return info


if __name__ == "__main__":
    info = check()
    (BASE/"environment.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))
    sys.exit(0 if info["ready"] else 1)
