"""Local single-process FastAPI analysis queue."""
import asyncio
from contextlib import asynccontextmanager
import secrets
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import service as s, telemetry as t

jobs = {}
tasks = set()
ready = None
capacity = 0


@asynccontextmanager
async def lifespan(app):
    global ready, slot
    slot = asyncio.Semaphore(1)
    ready = await s.worker("ready")
    sampler = asyncio.create_task(t.sample())
    reaper = asyncio.create_task(expire())
    t.event("ready", device=ready["device"])
    try:
        yield
    finally:
        ready = None
        sampler.cancel()
        reaper.cancel()
        await asyncio.gather(sampler,reaper,return_exceptions=True)
        if tasks:
            await asyncio.gather(*tuple(tasks),return_exceptions=True)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","backend","testserver"])


def error(code, status):
    return JSONResponse({"error":code}, status_code=status)


@app.middleware("http")
async def count(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        response = error("internal",500)
    response.headers["Cache-Control"]="no-store"
    response.headers["X-Content-Type-Options"]="nosniff"
    if request.url.path in ("/metrics","/ready","/health"):
        return response
    t.REQUESTS.labels(str(response.status_code)).inc()
    t.event("response",status=response.status_code)
    return response


@app.get("/health")
async def health():
    return {"status":"ok"}


@app.get("/ready")
async def readiness():
    return {**ready,"max_bytes":s.LIMIT,"max_seconds":s.DURATION} if ready else error("unavailable",503)


@app.get("/metrics")
async def metrics():
    t.update()
    return Response(generate_latest(),headers={"Content-Type":CONTENT_TYPE_LATEST})


def prune():
    now = time.monotonic()
    for token in list(jobs):
        if jobs[token].get("expires",now+1) <= now:
            del jobs[token]


async def expire():
    while True:
        await asyncio.sleep(30)
        prune()


@app.get("/api/jobs/{token}")
async def get_job(token:str):
    prune()
    if token not in jobs:
        return error("not_found",404)
    return {k:v for k,v in jobs[token].items() if k!="expires"}


async def analyze(token,path,folder):
    global capacity
    start = time.monotonic()
    job = jobs[token]
    t.QUEUE.inc()
    try:
        async with slot:
            t.QUEUE.dec()
            with t.ACTIVE.track_inprogress():
                job.update(status="validating",progress=20)
                info = await s.inspect_media(path)
                job.update(status="analyzing",progress=45)
                result = await s.worker(path)
                if result["status"]=="invalid_video":
                    raise s.InvalidMedia("unreadable")
                t.LATENCY.observe(result["inference_seconds"])
                job.update(result={**info,**result},status="done")
    except s.InvalidMedia as exc:
        job.update(status="failed",error=str(exc))
    except TimeoutError:
        job.update(status="failed",error="timeout")
    except Exception:
        job.update(status="failed",error="processing")
    finally:
        capacity -= 1
        try:
            folder.cleanup()
        except OSError:
            t.event("cleanup_failed")
        elapsed = round(time.monotonic()-start,3)
        job.update(progress=100,seconds=elapsed,expires=time.monotonic()+900)
        t.JOBS.labels(job["status"]).inc()
        t.DURATION.observe(elapsed)
        t.event("analysis",status=job["status"],seconds=elapsed)


@app.post("/api/jobs",status_code=202)
async def create(request: Request):
    global capacity
    prune()
    if ready is None:
        return error("unavailable",503)
    if request.headers.get("x-analysis")!="local" or request.headers.get("sec-fetch-site","same-origin")!="same-origin":
        return error("origin",403)
    if request.headers.get("content-type")!="video/mp4":
        return error("format",415)
    size = request.headers.get("content-length","")
    if not size.isdecimal() or len(size)>12 or not 0<int(size)<=s.LIMIT:
        return error("size",413)
    if capacity>=3 or len(jobs)>=256:
        return error("busy",429)
    folder = tempfile.TemporaryDirectory(prefix="analysis-")
    capacity += 1
    submitted = False
    try:
        path = Path(folder.name)/"input.mp4"
        received = 0
        async with asyncio.timeout(45):
            with path.open("xb") as file:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received>int(size):
                        return error("size",413)
                    file.write(chunk)
        if received!=int(size):
            return error("size",400)
        token = secrets.token_urlsafe(32)
        jobs[token]=dict(status="queued",progress=10)
        task = asyncio.create_task(analyze(token,path,folder))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        submitted = True
        return {"id":token}
    except TimeoutError:
        return error("timeout",408)
    finally:
        if not submitted:
            capacity -= 1
            folder.cleanup()


@app.get("/")
@app.get("/styles.css")
@app.get("/bundle.js")
async def ui(request: Request):
    """Serve only these exact assets for local non-container use."""
    import mimetypes
    name = {"/":"index.html","/styles.css":"styles.css","/bundle.js":"bundle.js"}[request.url.path]
    path = s.HERE.parent/"frontend"/name
    if not path.is_file():
        return error("not_found",404)
    return Response(path.read_bytes(),media_type=mimetypes.guess_type(name)[0],headers={
        "Content-Security-Policy":"default-src 'self'; media-src blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        "Referrer-Policy":"no-referrer"})
