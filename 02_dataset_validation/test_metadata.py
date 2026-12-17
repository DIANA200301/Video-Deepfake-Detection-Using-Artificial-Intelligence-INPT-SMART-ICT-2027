"""Protocol, checkpoint and decoder regression tests."""
import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import cv2

from analyze_dataset import inspect_video, inventory, scan

ROOT = Path("../data/raw/Celeb-DF")


class MetadataTests(unittest.TestCase):
    def test_protocol(self) -> None:
        rows = inventory(ROOT)
        actual = {(str(r["label"]), r["video_id"]) for r in rows if r["partition"] == "test"}
        expected = {tuple(line.split()) for line in (ROOT / "List_of_testing_videos.txt").read_text().splitlines() if line.strip()}
        self.assertEqual(actual, expected)
        self.assertEqual((len(rows), len(actual)), (1203, 100))

    def test_resume(self) -> None:
        checkpoint = Path("test_checkpoint.jsonl")
        with checkpoint.open("xb"):
            pass
        self.addCleanup(checkpoint.unlink)
        video = "Celeb-real/id11_0008.mp4"
        first = dict(video_id=video, partition="development", label=1, sha256="")
        scan(ROOT, [first], checkpoint)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["sha256"], hashlib.sha256((ROOT / video).read_bytes()).hexdigest())
        with checkpoint.open("ab") as stream:
            stream.write(b'{"partial"')
        second = dict(video_id=video, partition="test", label=1)
        with patch("analyze_dataset.inspect_video") as decode:
            scan(ROOT, [second], checkpoint)
            decode.assert_not_called()
        self.assertEqual(second["partition"], "test")
        self.assertEqual(second["decoded"], 371)
        checkpoint.write_text(checkpoint.read_text().replace(first["sha256"], "stale"))
        with patch("analyze_dataset.inspect_video") as decode:
            scan(ROOT, [second], checkpoint)
            decode.assert_called_once()

    def test_decode(self) -> None:
        row = {}
        inspect_video(Path("missing.avi"), row)
        self.assertEqual(row["status"], "unreadable")
        for fps, frames, expected in [(0, 1, "invalid_header"), (30, 2, "count_mismatch"),
                                      (30, 1, "ok"), (30, float("nan"), "invalid_header")]:
            cap = MagicMock()
            cap.get.side_effect = [float(fps), float(frames), 4, 3]
            cap.grab.side_effect = [True, False]
            cap.retrieve.return_value = True, np.zeros((3, 4, 3))
            row = {}
            with patch.object(cv2, "VideoCapture", return_value=cap):
                inspect_video(Path("mock"), row)
            self.assertEqual(row["status"], expected)

    def test_overlap(self) -> None:
        from overlap import relationships
        base = dict(status="ok", sha256="same", decoded=50, fps=30, height=500, width=900)
        real = dict(base, video_id="Celeb-real/id1_0010.mp4", source="Celeb-real", partition="test")
        fake = dict(base, video_id="Celeb-synthesis/id1_id2_0010.mp4",
                    source="Celeb-synthesis", partition="development", width=902)
        result = relationships([real, fake])
        self.assertEqual(result["shared_ids"], ["id1"])
        self.assertEqual(result["cross_partition_duplicates"], 1)
        self.assertEqual(result["direct_cross_partition_pairs"], 1)
        self.assertEqual(result["candidates"][0]["width_delta"], 2)
        fake["decoded"] = 49
        self.assertFalse(relationships([real, fake])["candidates"])

    def test_bad_list(self) -> None:
        with patch.object(Path, "glob", lambda p, _: [p / "a.mp4"]), \
                patch.object(Path, "is_file", return_value=True):
            entry = "1 Celeb-real/a.mp4\n"
            for invalid in (entry * 2, "0 Celeb-real/a.mp4", "1 ../a.mp4", ""):
                with patch.object(Path, "read_text", return_value=invalid):
                    with self.assertRaises(ValueError):
                        inventory(ROOT)
