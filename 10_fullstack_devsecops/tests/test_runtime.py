"""Check mounted model policy, monitoring and deployment context without a daemon."""
import asyncio
import json
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock,patch

from backend import main,service

BASE=Path(__file__).resolve().parents[1]


class Runtime(IsolatedAsyncioTestCase):
    async def test_startup(self):
        with patch.object(service,"worker",AsyncMock(return_value={"device":"cpu","threshold":.659189})):
            async with main.lifespan(main.app):
                await asyncio.sleep(.01)
                self.assertEqual((await main.readiness())["device"],"cpu")
                self.assertIn(b"video_cpu_percent",(await main.metrics()).body)
        self.assertIsNone(main.ready)

    async def test_context(self):
        policy=(BASE/"backend/Dockerfile.dockerignore").read_text().splitlines()
        self.assertEqual(policy[0],"**")
        lock=json.loads((BASE.parent/"09_final_evaluation/protocol_lock.json").read_text())
        for name in lock["files"]:
            if name.endswith((".py",".yaml")):
                self.assertIn("!"+name,policy)
        self.assertFalse(any(f.endswith((".pth",".mp4",".csv",".png",".env")) for f in policy))
        self.assertIn("!09_final_evaluation/protocol_lock.json",policy)
