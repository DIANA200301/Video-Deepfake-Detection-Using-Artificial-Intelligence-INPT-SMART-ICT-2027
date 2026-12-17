"""Bounded subprocesses and strict media validation."""
import asyncio
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LIMIT = int(os.getenv("MAX_BYTES", "100000000"))
DURATION = float(os.getenv("MAX_SECONDS", "60"))
TIMEOUT = int(os.getenv("JOB_TIMEOUT", "180"))
PYTHON = os.getenv("MODEL_PYTHON", sys.executable)
if not (0 < LIMIT <= 536870912 and 0 < DURATION <= 600 and 1 <= TIMEOUT <= 600):
    raise ValueError("Invalid limits")


class InvalidMedia(Exception):
    pass


async def execute(*args, timeout):
    """No shell, request paths, filenames or URL arguments from clients."""
    proc = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={k: os.environ[k] for k in ("PATH","HOME","DEVICE","LD_LIBRARY_PATH",
             "CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","NVIDIA_DRIVER_CAPABILITIES")
             if k in os.environ})
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        raise RuntimeError("worker failed")
    return json.loads(out)


async def worker(path):
    return await execute(PYTHON, "-B", str(HERE/"worker.py"), str(path), timeout=TIMEOUT)


def metadata(info):
    streams = [s for s in info["streams"] if s["codec_type"] == "video"]
    if len(streams) != 1:
        raise InvalidMedia("video_stream")
    s = streams[0]
    if s["codec_name"] not in ("h264", "mpeg4"):
        raise InvalidMedia("codec")
    w,h = int(s["width"]),int(s["height"])
    frames = int(s["nb_frames"])
    duration = max(float(info["format"]["duration"]),float(s["duration"]))
    if not math.isfinite(duration) or not 0 < duration <= DURATION:
        raise InvalidMedia("duration")
    if not (0 < w <= 3840 and 0 < h <= 3840 and w*h <= 8294400
            and 0 < frames <= 7200 and frames*w*h <= 6_000_000_000):
        raise InvalidMedia("resolution_or_frames")
    return {"frames": min(frames,20), "duration":round(duration,3)}


async def inspect_media(path):
    with path.open("rb") as stream:
        if stream.read(8)[4:] != b"ftyp":
            raise InvalidMedia("format")
    try:
        data = await execute("ffprobe","-v","error","-protocol_whitelist","file",
            "-f","mov","-enable_drefs","0","-use_absolute_path","0","-show_entries",
            "stream=codec_type,codec_name,width,height,nb_frames,duration:format=duration",
            "-of","json",str(path), timeout=10)
        return metadata(data)
    except (KeyError,ValueError,RuntimeError,TypeError) as exc:
        raise InvalidMedia("unreadable") from exc
