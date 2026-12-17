"""Tests use development metadata, in-memory streams and mocked video I/O."""
import io
import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import extract_frames as ef


class SamplingTests(unittest.TestCase):
    def test_indices(self):
        for total in (105, 410, 740):
            values = ef.indices(total, 20)
            self.assertEqual(values, sorted(set(values)))
            self.assertEqual((values[0], values[-1], len(values)), (0,total-1,20))
            self.assertLessEqual(np.ptp(np.diff(values)), 1)
            self.assertEqual(values, ef.indices(total, 20))

    def test_short_and_invalid(self):
        self.assertEqual(ef.indices(3, 20), [0, 1, 2])
        self.assertEqual(ef.indices(10, 1), [5])
        for args in [(0, 5), (2, 0), (-1, 1)]:
            with self.assertRaises(ValueError):
                ef.indices(*args)

    def test_resume(self):
        row = dict(output_path="frame.png", png_sha256=ef.digest(b"good"))
        committed = json.dumps([row]).encode()+b"\n"
        stream = io.BytesIO(committed + b'[{"partial"')
        saved = ef.restore(stream)
        self.assertEqual(saved["frame.png"],row)
        self.assertEqual(stream.getvalue(), committed)
        path = MagicMock()
        path.read_bytes.side_effect = [b"good",b"truncated",FileNotFoundError()]
        self.assertTrue(ef.valid(path,row))
        self.assertFalse(ef.valid(path,row))
        self.assertFalse(ef.valid(path,row))

    def test_invalid_video(self):
        r = ef.manifests(True)[0]
        r["sha256"] = ef.digest(b"bad")
        cap = MagicMock()
        cap.grab.return_value = False
        with patch.object(ef.Path, "open", return_value=io.BytesIO(b"bad")), \
             patch.object(ef.Path, "mkdir"), patch.object(ef.cv2, "VideoCapture", return_value=cap):
            with self.assertRaisesRegex(ValueError, "Decode failure"):
                ef.extract(r, {})
        cap.release.assert_called_once()

    def test_exclusions(self):
        eligible = {r["video_id"] for r in ef.manifests()}
        excluded = ef.read(ef.SPLITS/"excluded_videos.csv")
        self.assertEqual(len(eligible), 1188)
        self.assertFalse(eligible.intersection(r["video_id"] for r in excluded))
        with self.assertRaises(ValueError):
            ef.extract(excluded[0], {})

    def test_completed_video_skips_decoder(self):
        r = ef.manifests(True)[0]
        data = ef.read(ef.BASE/"smoke.csv")
        records = [x for x in data if x["video_id"] == r["video_id"]]
        previous = {}
        for x in records:
            x.update(ef.describe(r,int(x["frame_index"])))
            previous[x["output_path"]] = x
        with patch.object(ef.cv2,"VideoCapture") as decoder:
            self.assertEqual(ef.extract(r,previous), records)
            decoder.assert_not_called()
