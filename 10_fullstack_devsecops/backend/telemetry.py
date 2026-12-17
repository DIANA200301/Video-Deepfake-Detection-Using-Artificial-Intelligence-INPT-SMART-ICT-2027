"""Only fixed-cardinality technical events are exported."""
import json
import time
import psutil
from prometheus_client import Counter, Histogram, Gauge

REQUESTS = Counter("video_http_requests","Responses",["status"])
JOBS = Counter("video_jobs","Completed jobs",["status"])
ACTIVE = Gauge("video_active","Running analyses")
QUEUE = Gauge("video_queued","Analyses waiting")
LATENCY = Histogram("video_inference_seconds","Phase 9 pipeline",buckets=(.5,1,2,4,8,16,32,60,120,240))
DURATION = Histogram("video_analysis_seconds","Queue and execution",buckets=(1,2,5,10,20,30,60,120,240,480))
MEM = Gauge("video_rss_bytes","Approximate combined live RSS")
CPU = Gauge("video_cpu_seconds","Live process tree CPU seconds")
process = psutil.Process()


def update():
    mem = cpu = 0
    for p in [process,*process.children(recursive=True)]:
        try:
            mem += p.memory_info().rss
            t = p.cpu_times()
            cpu += t.user+t.system
        except psutil.Error:
            continue
    MEM.set(mem)
    CPU.set(cpu)


def event(kind, **fields):
    print(json.dumps(dict(time=int(time.time()),event=kind,**fields)),flush=True)


async def sample():
    import asyncio
    tracked = {}
    percent = PERCENT
    while True:
        current = {}
        usage = 0
        for p in [process, *process.children(recursive=True)]:
            try:
                item = tracked.get(p.pid, p)
                current[p.pid] = item
                usage += item.cpu_percent()
            except psutil.Error:
                continue
        tracked = current
        percent.set(usage)
        await asyncio.sleep(1)


PERCENT = Gauge("video_cpu_percent", "Live CPU percent, 100 per logical core")
