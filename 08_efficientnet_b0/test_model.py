"""Offline structural tests only. Synthetic tensors never become experiment results."""
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torchvision.models import efficientnet_b0

import train as t
from model import Transfer, pretrained
from metrics import aggregate, levels


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_weights_required(self):
        with patch("model.weight_file",side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                pretrained()

    def test_layers(self):
        model = Transfer(efficientnet_b0(weights=None))
        self.assertEqual(model.counts(),dict(total=4010110,trainable=2562,frozen=4007548))
        x = torch.randn(2,3,224,224)
        for count in (0,2,3,4):
            model.unfreeze(count)
            model.train()
            bn = [m for block in list(model.features)[:9-count] for m in block.modules()
                  if isinstance(m,nn.BatchNorm2d)]
            self.assertTrue(all(not m.training for m in bn))
            means = [m.running_mean.clone() for m in bn]
            model.zero_grad(set_to_none=True)
            out = model(x)
            self.assertEqual(tuple(out.shape),(2,2))
            loss = nn.functional.cross_entropy(out,torch.tensor([0,1]))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in model.parameters():
                if p.requires_grad:
                    self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
                else:
                    self.assertIsNone(p.grad)
            self.assertTrue(all(torch.equal(a,b.running_mean) for a,b in zip(means,bn)))
        with self.assertRaises(ValueError):
            model(torch.randn(2,3,112,112))

    def test_schedule(self):
        model = Transfer(efficientnet_b0(weights=None))
        self.assertEqual([t.blocks("B",n) for n in (1,3,4,7,8,15)],[2,2,3,3,4,4])
        with patch.dict(t.CONFIG,amp=False):
            opt,_,_ = t.setup(model,"B")
            self.assertLess(opt.param_groups[1]["lr"],opt.param_groups[0]["lr"])

    def test_aggregation(self):
        rows = [dict(video_id=v,label=y,score=p) for v,y,p in [("a",0,.6),("a",0,.8),("b",1,.55)]]
        self.assertAlmostEqual(aggregate(rows)[0]["score"],.7)
        m = levels(rows,t.CUT)
        self.assertEqual((m["video_tp"],m["video_tn"],m["frame_fn"]),(1,1,1))

    def test_baseline(self):
        ref = t.reference()
        self.assertAlmostEqual(ref["video_roc_auc"],.95484,places=5)
        state = torch.load(t.P7/"best_model.pth",map_location="cpu",weights_only=True)
        self.assertEqual(state["threshold"],t.CUT)
        self.assertEqual((ref["video_fn"],ref["video_fp"]),(22,3))

    def test_isolation(self):
        data = t.development(False)
        self.assertEqual(set(data),{"train","validation"})
        for key in ("group_id","video_id","face_sha256"):
            self.assertTrue({r[key] for r in data["train"]}.isdisjoint(r[key] for r in data["validation"]))

    def test_recovery(self):
        m = nn.Linear(2,2)
        opt = torch.optim.AdamW(m.parameters())
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max")
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        m(torch.ones(1,2)).sum().backward()
        opt.step()
        sched.step(.8)
        path = t.BASE/"unit_checkpoint.pth"
        self.addCleanup(path.unlink,missing_ok=True)
        t.atomic(t.snapshot(m,opt,sched,scaler,{},stage="B",n=4),path)
        expected = torch.rand(2)
        target = nn.Linear(2,2)
        state = torch.load(path,map_location="cpu",weights_only=False)
        t.restore(state,target,opt,sched,scaler,{})
        self.assertTrue(torch.equal(expected,torch.rand(2)))
        self.assertTrue(torch.equal(m.weight,target.weight))
        self.assertEqual((state["stage"],state["n"],sched.best),("B",4,.8))

    def test_stage_transition_and_global_best(self):
        """Simulate validation history in memory to test orchestration without inference."""
        m = Transfer(efficientnet_b0(weights=None))
        seen = []
        scores = iter([.8,.7,.75,.72])
        def simulate(*args):
            seen.append(float(m.classifier[1].bias[0]))
            with torch.no_grad():
                m.classifier[1].bias[0] = len(seen)
            return [],{"video_roc_auc":.9}
        def validate(*args):
            return [{"video_roc_auc":next(scores)}]
        cfg = dict(t.CONFIG,epochs_a=2,epochs_b=2,amp=False)
        with patch.dict(t.CONFIG,cfg),patch.object(t,"epoch",simulate),patch.object(t,"evaluate",validate), \
                patch.object(t,"make_loaders",return_value={"train":None,"validation":None}), \
                patch.object(t,"levels",lambda r,c:r[0]),patch.object(t,"snapshot"), \
                patch.object(t,"atomic"),patch.object(t,"csv_out"),patch.object(torch.cuda,"reset_peak_memory_stats"):
            best,history,_ = t.fit(m,{},cfg,{},None,False)
        self.assertEqual(seen[2],1.)
        self.assertEqual(best["epoch"],1)
        self.assertEqual([r["stage"] for r in history],["A","A","B","B"])
        self.assertEqual(float(m.classifier[1].bias[0]),1.)
