import unittest
import torch
from src.models.hybrid_fusion_net import FocusCompetitionCrossFuse, HybridFusionNet


class TestScreen(unittest.TestCase):
    def test_undefined_scd_preserves_other_metrics(self):
        import sys
        from pathlib import Path
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from paper_eval import metrics
        x, y = np.random.default_rng(2).integers(0, 256, (2,192,192,3), dtype=np.uint8)
        row = metrics(x, y, y, allow_undefined_scd=True)
        self.assertIsNone(row["SCD"])
        self.assertTrue(all(np.isfinite(v) for k,v in row.items() if k!="SCD"))
        with np.errstate(invalid="ignore"), self.assertRaises(ValueError):
            metrics(x, y, y)

    def test_formula_gradients_and_exchange(self):
        torch.manual_seed(42)
        a, b = torch.randn(2, 2, 16, 32)
        for gate in FocusCompetitionCrossFuse.GATES:
            m = FocusCompetitionCrossFuse(32, gate=gate)
            z = m(a, b)
            with torch.no_grad():
                x, y = m._gates(a,b)
                w, v = m._gates(b,a)
                torch.testing.assert_close(x,v)
                torch.testing.assert_close(y,w)
                if gate.startswith("fixed"):
                    self.assertTrue((x == .5).all() and (y == .5).all())
                    self.assertIsNone(m.quality_scorer)
                else:
                    s = m.quality_base(a) + m.quality_scorer(torch.cat([a,a-b],-1))
                    t = m.quality_base(b) + m.quality_scorer(torch.cat([b,b-a],-1))
                    if gate.startswith("softmax"):
                        torch.testing.assert_close(x, (s-t).sigmoid())
                        torch.testing.assert_close(x+y, torch.ones_like(x))
                    else:
                        torch.testing.assert_close(x, s.sigmoid())
                        torch.testing.assert_close(y, t.sigmoid())
                post = gate.endswith("residual")
                r = m.res_proj12(m.mha(a,b,b if post else y*b,need_weights=False)[0]-a)
                u = m.res_proj21(m.mha(b,a,a if post else x*a,need_weights=False)[0]-b)
                base = (a+b)/2 + (y*r + x*u if post else r+u)
                torch.testing.assert_close(z, m.ln(base+m.fusion(base)))
            z[...,0].mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
            if not gate.startswith("fixed"):
                self.assertGreater(m.quality_scorer[-1].weight.grad.abs().sum(),0)

    def test_model_level(self):
        ref = {}
        for gate in (None,*FocusCompetitionCrossFuse.GATES):
            net=HybridFusionNet(img_size=128,use_deeplab=False,boundary_attn_mode="full",
                bottleneck_attn_mode="true_cross" if gate is None else "focus_competition",
                focus_gate=gate or "sigmoid_value")
            net.init_paired(43)
            for n,v in net.state_dict().items():
                n=n.replace('cross_fuse.ffn.', 'cross_fuse.fusion.')
                self.assertTrue(torch.equal(ref.setdefault(n,v),v),n)
            with torch.no_grad():
                x,y=torch.rand(2,1,3,128,128)
                f,w,_=net.eval()(x,y)
                torch.testing.assert_close(f,w*x+(1-w)*y)
                self.assertTrue(f.isfinite().all())
