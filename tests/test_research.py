"""Run from project root: python -m unittest discover -s tests -v"""
from pathlib import Path
import sys
import random
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.metric-work'))
from edge_quality import edge_scores
from Metric import MI_function, VIF_function, PSNR_function
from ssim import ssim, ms_ssim
from src.models.hybrid_fusion_net import HybridFusionNet
from src.engine.trainer import train_model


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4,4), nn.Dropout(.1))

    def forward(self,a,b):
        x=self.net(a+b)
        return x,x,None


class TinyLoss(nn.Module):
    def forward(self,a,b,x,y):
        v=(x-a).square().mean()
        return v,v,v,v


class TestResearch(unittest.TestCase):
    def test_resume_replays_rng_shuffle_adamw(self):
        def run(path, epochs, resume=None):
            random.seed(42)
            torch.manual_seed(42)
            np.random.seed(42)
            data=TensorDataset(torch.randn(9,4),torch.randn(9,4))
            train=DataLoader(data, batch_size=2, shuffle=True,generator=torch.Generator().manual_seed(44))
            val=DataLoader(data,batch_size=2)
            model=TinyModel()
            opt=torch.optim.AdamW(model.parameters())
            train_model(model,train,val,TinyLoss(),opt,'cpu',epochs,run_dir=path,config={'accum_steps':2},resume=resume)
            return torch.load(path/'checkpoints/last.pt',map_location='cpu',weights_only=True)
        with tempfile.TemporaryDirectory() as temp:
            full=run(Path(temp)/'full',2)
            one=run(Path(temp)/'split',1)
            two=run(Path(temp)/'split',2,one)
            self.assertEqual(two['steps'],6)
            self.assertEqual(full['best'],two['best'])
            for name,v in full['model'].items():
                self.assertTrue(torch.equal(v,two['model'][name]),name)

    def test_metric_properties(self):
        rng=np.random.default_rng(2)
        a=rng.integers(0,256,(192,192)).astype(float)
        b=np.roll(a,1,axis=0)
        q,n=edge_scores(a,a,a)
        self.assertGreater(q,.95)
        self.assertEqual(n,0)
        self.assertLess(edge_scores(a,a,b)[0],q)
        self.assertGreater(edge_scores(a,a,b)[1],0)
        self.assertTrue(np.allclose(edge_scores(a,b,a),edge_scores(b,a,a)))
        self.assertAlmostEqual(MI_function(a,b,a),MI_function(b,a,a))
        self.assertAlmostEqual(PSNR_function(a,a,a+1),20*np.log10(255))
        self.assertAlmostEqual(VIF_function(a,a,a),2.,places=4)
        for f in (ssim,ms_ssim):
            self.assertAlmostEqual(f(a,a).item(),1.,places=5)

    def test_frozen_deeplab_and_zero_init(self):
        path=Path(torch.hub.get_dir())/'checkpoints/deeplabv3_resnet50_coco-cd0a2569.pth'
        if not path.exists():
            self.skipTest("No cached segmentation checkpoint")
        weights=torch.load(path,map_location='cpu',weights_only=True)
        for custom in [None,str(path)]:
            model=HybridFusionNet(img_size=128,bottleneck_attn_mode='focus_competition',
                                  boundary_attn_mode='full',boundary_attn_stages='dec1',
                                  deeplab_ckpt_path=custom)
            for paired in [False,True]:
                if paired:
                    model.init_paired(42)
                seg=model.semantic_prior.seg
                self.assertTrue(all(not p.requires_grad for p in seg.parameters()))
                self.assertTrue(all(torch.equal(t,weights[k]) for k,t in seg.state_dict().items()))
                layer=model.cross_fuse.quality_scorer[-1]
                self.assertEqual(layer.weight.count_nonzero().item(),0)
                self.assertEqual(layer.bias.count_nonzero().item(),0)
            model.eval()
            x=torch.rand(1,3,128,128)
            with torch.no_grad():
                self.assertEqual(model(x,x)[0].shape,x.shape)
            del model

    def test_paired_init(self):
        reference={}
        for bottleneck in ('true_cross','focus_competition'):
            for bg in ('full','none'):
                model=HybridFusionNet(img_size=128,use_deeplab=False,
                                      bottleneck_attn_mode=bottleneck,boundary_attn_mode=bg)
                model.init_paired(42)
                for name,v in model.state_dict().items():
                    self.assertTrue(torch.equal(reference.setdefault(name,v),v),name)

