"""Protocol and unit tests without opening official test images."""
import unittest
from inference import decision,E,D
from evaluate_test import check,inventory
from metrics import metrics,calibration,intervals,videos


class EvaluationTests(unittest.TestCase):
    def test_integrity(self):
        check()
        data=inventory()
        self.assertEqual(len(data["test"]),2000)
        for p in ("train","validation"):
            for k in ("group_id","face_sha256","video_id"):
                self.assertTrue({r[k] for r in data[p]}.isdisjoint(r[k] for r in data["test"]))

    def test_positive(self):
        m=metrics([dict(label=y,score=p) for y,p in [(0,.9),(1,.8),(0,.6),(1,.1)]],.7)
        self.assertEqual((m["tp"],m["fn"],m["fp"],m["tn"]),(1,1,1,1))
        self.assertEqual(m["roc_auc"],.75)
        self.assertAlmostEqual(m["average_precision"],5/6)

    def test_ties(self):
        rows=[dict(label=i,score=.5) for i in range(2)]
        m=metrics(rows,.5)
        self.assertEqual((m["roc_auc"],m["average_precision"],m["recall"]),(.5,.5,1.))
        self.assertEqual(calibration(rows)["brier"],.25)

    def test_aggregate(self):
        rows=[dict(video_id="a",group_id="x",source="s",label=0,score=p) for p in (.2,.9)]
        self.assertAlmostEqual(videos(rows)[0]["score"],.55)
        rows[1]["label"]=1
        with self.assertRaises(ValueError):
            videos(rows)

    def test_evidence(self):
        self.assertIsNone(decision([])["label"])
        self.assertIsNone(decision([1]*4)["label"])
        self.assertEqual(decision([D["threshold"]]*5)["label"],0)
        self.assertEqual(decision([0]*20)["label"],1)

    def test_bootstrap(self):
        rows=[dict(group_id=k,label=i,score=1-i) for k in range(3) for i in range(2)]
        r=intervals(rows,.5,dict(E,bootstrap_replicates=20))
        self.assertEqual(r["groups"],3)
        self.assertEqual(r["ci"]["roc_auc"],[1.,1.])
