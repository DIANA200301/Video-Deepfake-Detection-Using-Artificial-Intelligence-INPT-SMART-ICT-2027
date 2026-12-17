"""Tests run in-process over ASGI without access logs or live network sockets."""
import asyncio
import os
from pathlib import Path
import unittest
from unittest.mock import AsyncMock,patch

import httpx

from backend import main, service

HEAD = {"Content-Type":"video/mp4","X-Analysis":"local"}


def valid_info():
    return {"format":{"duration":2},"streams":[dict(codec_type="video",codec_name="h264",
            width=640,height=360,nb_frames="60",duration="2")]}


class Limits(unittest.TestCase):
    def test_headers(self):
        self.assertEqual(service.metadata(valid_info())["frames"],20)
        for key,value in [("codec_name","unknown"),("duration","61"),("width",9000),("nb_frames",8000)]:
            info=valid_info()
            info["streams"][0][key]=value
            with self.assertRaises(service.InvalidMedia):
                service.metadata(info)


class API(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        main.ready={"device":"cpu","threshold":0.6591892287135124}
        main.slot=asyncio.Semaphore(1)
        main.jobs.clear()
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),base_url="http://testserver")

    async def asyncTearDown(self):
        if main.tasks:
            await asyncio.gather(*tuple(main.tasks))
        await self.client.aclose()

    async def submit(self,content):
        response=await self.client.post("/api/jobs",content=content,headers=HEAD)
        self.assertEqual(response.status_code,202,response.text)
        url="/api/jobs/"+response.json()["id"]
        for _ in range(600):
            job=(await self.client.get(url)).json()
            if job["status"] in ("done","failed"):
                return job
            await asyncio.sleep(.1)
        self.fail("Job timed out")

    async def test_reject(self):
        for headers,code in [({},403),({"X-Analysis":"local"},415),
                ({**HEAD,"Content-Length":"9999999999"},413),({**HEAD,"Sec-Fetch-Site":"cross-site"},403)]:
            response=await self.client.post("/api/jobs",headers=headers,content=b"x")
            self.assertEqual(response.status_code,code)
        self.assertEqual((await self.client.get("/api/jobs/abc")).status_code,404)
        with patch.object(main,"capacity",3):
            self.assertEqual((await self.client.post("/api/jobs",content=b"x",headers=HEAD)).status_code,429)

    async def test_bad_file(self):
        for content in (b"html",b"xxxxftypnotvideo"):
            self.assertEqual((await self.submit(content))["status"],"failed")

    async def test_cleanup(self):
        response=dict(status="insufficient_evidence",label=None,score=None,usable=2,inference_seconds=.12)
        with patch.object(service,"inspect_media",AsyncMock(return_value={"frames":20})), \
                patch.object(service,"worker",AsyncMock(return_value=response)) as worker:
            job=await self.submit(b"x")
            self.assertIsNone(job["result"]["label"])
            self.assertFalse(worker.call_args.args[0].exists())
        for route in ("/health","/ready","/metrics"):
            self.assertEqual((await self.client.get(route)).status_code,200)

    @unittest.skipUnless(os.environ.get("LOCAL_SMOKE")=="1","requires private local validation video")
    async def test_local(self):
        main.ready=await service.worker("ready")
        path=Path(__file__).resolve().parents[2]/"data/raw/Celeb-DF/Celeb-real/id0_0004.mp4"
        job=await self.submit(path.read_bytes())
        self.assertEqual(job["status"],"done",job)
        self.assertEqual(job["result"]["usable"],20)
        self.assertEqual(job["result"]["label"],1)
        print("REAL smoke",job)
