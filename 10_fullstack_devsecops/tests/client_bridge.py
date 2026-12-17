"""Connect the JS upload client to FastAPI over stdio. Run from the phase root."""
import asyncio
import base64
import json
from pathlib import Path
import tempfile

import httpx
from backend.main import app


async def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        clip=Path(tmp)/"black.mp4"
        generate=await asyncio.create_subprocess_exec("ffmpeg","-loglevel","error","-f","lavfi","-i",
            "color=c=black:s=128x128:d=1:r=10","-c:v","mpeg4",str(clip))
        if await generate.wait():
            raise RuntimeError("fixture")
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),base_url="http://testserver") as client:
            node=await asyncio.create_subprocess_exec("node","tests/client_bridge.cjs",str(clip),
                stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE)
            try:
                while line := await node.stdout.readline():
                    req=json.loads(line)
                    response=await client.request(req["method"],req["route"],headers=req["headers"],
                        content=base64.b64decode(req["body"]) if req["body"] else None)
                    node.stdin.write(json.dumps(dict(code=response.status_code,data=response.json())).encode()+b"\n")
                    await node.stdin.drain()
                if await node.wait():
                    raise RuntimeError("frontend client error")
            finally:
                if node.returncode is None:
                    node.kill()
                    await node.wait()
    print("Client JS -> ASGI -> ffprobe -> Phase 9 -> abstention OK")


if __name__=="__main__":
    asyncio.run(asyncio.wait_for(smoke(),90))
