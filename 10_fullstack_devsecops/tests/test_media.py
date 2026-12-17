"""Integration tests with a synthetic clip, never include production data."""
import asyncio
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import httpx

from backend import main, service
from tests.test_api import HEAD


class Synthetic(unittest.IsolatedAsyncioTestCase):
    async def test_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"test.mp4"
            subprocess.run(["ffmpeg","-loglevel","error","-f","lavfi","-i",
                            "color=c=black:s=128x128:d=1:r=10","-c:v","mpeg4",str(file)],check=True)
            data = file.read_bytes()
            self.assertEqual((await service.inspect_media(file))["frames"],10)
            with patch.object(service,"DURATION",.5):
                with self.assertRaises(service.InvalidMedia):
                    await service.inspect_media(file)
            import os
            if os.getenv("LOCAL_SMOKE")=="1":
                result=await service.worker(file)
                self.assertEqual(result["status"],"insufficient_evidence")
                self.assertIsNone(result["label"])
            main.slot=asyncio.Semaphore(1)
            main.ready={"device":"cpu"}
            async def timeout(path):
                raise TimeoutError
            with patch.object(service,"worker",timeout):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                             base_url="http://testserver") as client:
                    token=(await client.post("/api/jobs",content=data,headers=HEAD)).json()["id"]
                    if main.tasks:
                        await asyncio.gather(*tuple(main.tasks))
                    self.assertEqual(main.jobs[token]["error"],"timeout")
                    r=await client.get("/metrics")
                    self.assertNotIn(token,r.text)
                    self.assertIn("video_jobs_total",r.text)
                    self.assertEqual((await client.get("/")).status_code,200)
                    self.assertEqual((await client.get("/bundle.js")).status_code,200)
