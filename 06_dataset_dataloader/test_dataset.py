"""Exercise actual development data. Test-partition checks use metadata and transforms only."""
import unittest
from itertools import combinations
import torch
from torch.utils.data import SequentialSampler, WeightedRandomSampler
from torchvision.transforms.functional import to_tensor

from dataset import CFG, PARTS, image, records
from dataloader import loaders, weights, criterion


class DatasetChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = records()

    def test_coverage_and_isolation(self):
        for p,n,v in zip(PARTS,(17390,4360,2000),(870,218,100)):
            rows = self.data[p]
            self.assertEqual(len(rows),n)
            self.assertEqual(len({r["video_id"] for r in rows}),v)
            for r in rows:
                self.assertEqual(r["partition"],p)
                self.assertEqual(r["label"],int(r["source"]!="Celeb-synthesis"))
        for a,b in combinations(PARTS,2):
            for k in ("group_id","video_id","face_path","face_sha256"):
                self.assertTrue({r[k] for r in self.data[a]}.isdisjoint(r[k] for r in self.data[b]))

    def test_replay(self):
        def first():
            return next(iter(loaders(data=self.data)["train"]))
        x,y = first(),first()
        self.assertEqual(x["face_path"],y["face_path"])
        self.assertTrue(torch.equal(x["image"],y["image"]))
        self.assertEqual(tuple(x["image"].shape),(32,3,224,224))
        self.assertEqual(x["image"].dtype,torch.float32)
        self.assertEqual(x["label"].dtype,torch.int64)
        self.assertTrue(torch.isfinite(x["image"]).all())
        self.assertEqual(x["label"].tolist(),[int(s!="Celeb-synthesis") for s in x["source"]])

    def test_eval(self):
        batch = loaders(data=self.data)
        sample = image(self.data["validation"][0])
        raw = to_tensor(sample)
        expected = (raw-torch.tensor(CFG["mean"])[:,None,None])/torch.tensor(CFG["std"])[:,None,None]
        for p in PARTS[1:]:
            self.assertIsInstance(batch[p].sampler,SequentialSampler)
            for _ in range(3):
                torch.testing.assert_close(batch[p].dataset.transform(sample),expected)
        self.assertEqual([len(list(l.batch_sampler)[-1]) for l in batch.values()],[14,8,16])
        self.assertTrue(torch.equal(batch["validation"].dataset[0]["image"],expected))
        with self.assertRaises(ValueError):
            image(dict(self.data["validation"][0],face_sha256="bad"))

    def test_augmentation_and_normalization(self):
        sample = image(self.data["train"][0])
        a = loaders(data=self.data)["train"].dataset.transform(sample)
        b = loaders(dict(CFG,normalization="none"),self.data)["train"].dataset.transform(sample)
        torch.testing.assert_close(a,(b-torch.tensor(CFG["mean"])[:,None,None])/torch.tensor(CFG["std"])[:,None,None])
        transform = loaders(data=self.data)["train"].dataset.transform
        self.assertFalse(torch.equal(transform(sample),transform(sample)))

    def test_balancing(self):
        train = self.data["train"]
        w = weights(train)
        torch.testing.assert_close(w,torch.tensor([17390/23078,17390/11702]))
        with self.assertRaises(ValueError):
            weights(self.data["validation"])
        cfg = dict(CFG,weighted_sampler=True)
        batches = loaders(cfg,self.data)
        self.assertIsInstance(batches["train"].sampler,WeightedRandomSampler)
        self.assertIsNone(criterion(cfg,self.data).weight)
        self.assertTrue(torch.equal(criterion(dict(CFG,weighted_loss=True),self.data).weight,w))
        for p in PARTS[1:]:
            self.assertIsInstance(batches[p].sampler,SequentialSampler)
        with self.assertRaises(ValueError):
            loaders(dict(cfg,weighted_loss=True),self.data)

    def test_copied_workers(self):
        cfg = dict(CFG,num_workers=2,copy_batches=True,batch_size=8)
        def get():
            l = loaders(cfg,self.data)["train"]
            l.timeout = 25
            return next(iter(l))
        a,b = get(),get()
        self.assertTrue(torch.equal(a["image"],b["image"]))
        self.assertEqual(a["video_id"],b["video_id"])
        self.assertEqual(a["label"].dtype,torch.long)
        self.assertEqual(a["image"].shape,(8,3,224,224))
