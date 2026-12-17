"""Offline CNN, metric and recovery checks using synthetic and development inputs."""
import random
import unittest

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from train import (BASE, CONFIG, atomic, build, development, make_loaders,
                   restore, seed, snapshot)
from model import BaselineCNN
from metrics import aggregate, measure, threshold


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        seed(42)

    def test_forward_backward(self):
        model = BaselineCNN()
        self.assertEqual(sum(p.numel() for p in model.parameters()),389410)
        logits = model(torch.randn(2,3,224,224))
        self.assertEqual(logits.shape,(2,2))
        loss = cross_entropy(logits,torch.tensor([0,1]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for p in model.parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
        self.assertGreater(model.features[0].weight.grad.norm(),0)

    def test_positive_zero(self):
        rows = [dict(score=p,label=y) for p,y in [(0.9,0),(.8,0),(.7,1),(.1,1),(.5,1)]]
        m = measure(rows)
        self.assertEqual((m["tp"],m["fn"],m["fp"],m["tn"]),(2,0,2,1))
        self.assertEqual(m["precision"],.5)
        self.assertEqual(m["recall"],1)
        self.assertEqual(m["roc_auc"],1)
        self.assertEqual(threshold(rows),.8)
        self.assertEqual(measure([dict(score=.5,label=i) for i in (0,1)])["roc_auc"],.5)

    def test_video(self):
        rows = [dict(video_id=v,label=y,score=p) for v,y,p in [("a",0,.3),("b",1,.1),("a",0,.9)]]
        self.assertEqual(aggregate(rows)[0],dict(video_id="a",label=0,score=.6,frames=2))
        rows[2]["label"]=1
        with self.assertRaises(ValueError):
            aggregate(rows)

    def test_isolation(self):
        data = development(False)
        self.assertEqual(set(data),{"train","validation"})
        for key in ("group_id","video_id","face_path","face_sha256"):
            self.assertTrue({r[key] for r in data["train"]}.isdisjoint(r[key] for r in data["validation"]))
        self.assertEqual([len(data[p]) for p in ("train","validation")],[17390,4360])

    def test_recovery(self):
        path = BASE/"recovery_test.pth"
        self.addCleanup(path.unlink,missing_ok=True)
        cfg = dict(CONFIG,amp=False,num_workers=0)
        loaders = make_loaders(development(True),cfg)
        m,opt,sched,scaler = build(cfg,"cpu")
        x = torch.rand(2,3,224,224)
        m(x).sum().backward()
        opt.step()
        sched.step(.65)
        atomic(snapshot(m,opt,sched,scaler,loaders,epoch=1),path)
        def sample():
            return random.random(),np.random.random(),torch.rand(1).item(),next(iter(loaders["train"].sampler))
        expected = sample()
        parts = build(cfg,"cpu")
        state = torch.load(path,map_location="cpu",weights_only=False)
        restore(state,*parts,loaders)
        self.assertEqual(expected,sample())
        self.assertEqual(parts[2].best,.65)
        self.assertTrue(parts[1].state)
        torch.testing.assert_close(m.eval()(x),parts[0].eval()(x))
