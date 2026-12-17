"""Private worker. Only accepts a server-created path or a readiness probe."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LOCK_HASH = "ee14c720e6c598bf876ed89d2be0b04e5812eb7f34b4463d2aac4fd6e70354af"
THRESHOLD = 0.6591892287135124


def engine():
    phase = ROOT / "09_final_evaluation"
    lock = (phase / "protocol_lock.json").read_bytes()
    if hashlib.sha256(lock).hexdigest() != LOCK_HASH:
        raise ValueError("protocol")
    for name, digest in json.loads(lock)["files"].items():
        if name.endswith((".py", ".yaml")) or name == "08_efficientnet_b0/best_model.pth":
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError("integrity")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "input_format;mov|protocol_whitelist;file|enable_drefs;0|use_absolute_path;0"
    sys.path.insert(0, str(phase))
    from inference import Predictor, D, torch
    if D["threshold"] != THRESHOLD or D["model"] != "EfficientNet-B0":
        raise ValueError("config")
    device = os.getenv("DEVICE", "cpu")
    torch.set_num_threads(3)
    return Predictor(device)


if __name__ == "__main__":
    predictor = engine()
    if sys.argv[1] == "ready":
        print(json.dumps({"device": predictor.device, "threshold": THRESHOLD}))
    else:
        start = time.monotonic()
        result = predictor.predict(Path(sys.argv[1]))
        result["inference_seconds"] = time.monotonic() - start
        print(json.dumps(result, allow_nan=False))
