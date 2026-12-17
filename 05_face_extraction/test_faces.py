"""Offline unit tests. No pretrained inference is simulated in the reports."""
import io
import json
import unittest
from unittest.mock import patch
import numpy as np
import cv2
import detect_faces as d
from align_faces import TEMPLATE, align, select, similarity
from validate_faces import breakdown


class FaceTests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len(d.inventory(False)),23760)
        rows = d.inventory(True)
        self.assertEqual(len(rows),30)
        self.assertEqual({r["split"] for r in rows},{"train","validation"})
        self.assertEqual(len({r["source"] for r in rows}),3)
        self.assertEqual({r["label"] for r in rows},{"0","1"})

    def test_selection(self):
        pts = TEMPLATE*100
        shape = (110,110,3)
        self.assertEqual(select(None,None,None,shape,.95)[1],"no_face")
        self.assertEqual(select([[3,3,1,1]],[1],[pts],shape,.95)[1],"invalid_geometry")
        self.assertEqual(select([[0,0,100,100]],[.94],[pts],shape,.95)[1],"below_threshold")
        choice,_ = select([[0,0,80,80],[0,0,100,100]],[.99,.96],[pts,pts],shape,.95)
        self.assertEqual(choice[1],.96)

    def test_similarity(self):
        points = TEMPLATE @ np.array([[80.,60.],[-60.,80.]])+100
        m = similarity(points,.15)
        np.testing.assert_allclose(points@m[:,:2].T+m[:,2],223*(TEMPLATE+.15)/1.3)
        with self.assertRaises(ValueError):
            similarity(np.zeros((5,2)),.15)
        rgb = np.full((300,300,3),[215,100,5],np.uint8)
        crop = align(rgb,m)
        self.assertEqual(crop.shape,(224,224,3))
        self.assertEqual(crop[112,112].tolist(),[215,100,5])

    def test_checkpoint(self):
        r = dict(frame_path="data/frames/train/a.png",detection_status="no_face")
        stream = io.BytesIO(json.dumps(r).encode()+b"\n{")
        self.assertEqual(d.restore(stream)[r["frame_path"]],r)
        self.assertTrue(d.reusable(r,dict(frame_path=r["frame_path"])))
        self.assertFalse(d.reusable(r,dict(signature="changed")))
        self.assertTrue(stream.getvalue().endswith(b"\n"))

    def test_development_roundtrip(self):
        f = d.inventory(True)[0]
        rgb = d.load(f)
        expected_row = d.record(f,d.signature())
        r = expected_row.copy()
        data = []
        with patch.object(d.Path,"mkdir"),patch.object(d.Path,"replace"),patch.object(
                d.Path,"write_bytes",side_effect=lambda b:data.append(bytes(b))):
            d.save(r,rgb,([[20,20,220,220]],[.99],[TEMPLATE*200+20]))
        with patch.object(d.Path,"read_bytes",side_effect=[data[0],b"corrupt"]):
            self.assertTrue(d.reusable(r,expected_row))
            self.assertFalse(d.reusable(r,expected_row))
        expected = align(rgb,similarity(TEMPLATE*200+20,d.CFG["margin"]))
        decoded = cv2.imdecode(np.frombuffer(data[0],np.uint8),1)
        np.testing.assert_array_equal(decoded[:,:,::-1],expected)

    def test_rates(self):
        rows = [dict(label="1",detection_status=x) for x in ("ok","no_face")]
        self.assertEqual(breakdown(rows,("label",))["1"]["rate"],.5)
